"""Deterministic synthetic world: latent task, commands, network, motion, traffic.

The world is generated once from a seed and is independent of every policy.  A
policy can change endogenous queue state but never trajectories, packet arrivals
or latent noise (T10).  Random streams are separated by role.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .config import rng
from .constants import NS_PER_MS, NS_PER_S
from .provenance import canonical_json, sha256_json


@dataclass
class World:
    seed: int
    duration_ns: int
    dt_ns: int
    speed_mps: np.ndarray           # sampled every dt_ns
    position_m: np.ndarray          # [n,3]
    events: list[dict[str, Any]]    # physical labels
    commands: list[dict[str, Any]]
    packets: list[dict[str, Any]]
    opportunities: np.ndarray       # bool per slot, True = busy/unavailable
    slot_duration_ns: int
    cue_mode: str
    geometry: dict[str, Any]
    rng_seeds: dict[str, int]
    simulation_mode: str = "CONTROLLED_CUE"
    evidence_class: str = "SYNTHETIC"
    # Offline provenance for evaluation. Never passed to a policy and not part of
    # `exogenous_hash`, so adding it leaves every historical hash unchanged.
    packet_meta: list = field(default_factory=list)
    event_meta: list = field(default_factory=list)

    def exogenous_hash(self) -> str:
        return sha256_json({
            "seed": self.seed, "duration_ns": self.duration_ns, "dt_ns": self.dt_ns,
            "speed": np.round(self.speed_mps, 9).tolist(),
            "position": np.round(self.position_m, 9).tolist(),
            "events": self.events, "commands": self.commands, "packets": self.packets,
            "busy": self.opportunities.tolist(), "cue_mode": self.cue_mode,
            "geometry": self.geometry,
        })

    def physical_hash(self) -> str:
        """Everything except the packet stream: motion, events, commands, busy opportunities
        and the keyed radio/channel seeds. Two interventions on the communication side must
        leave this unchanged."""
        return sha256_json({
            "seed": self.seed, "duration_ns": self.duration_ns, "dt_ns": self.dt_ns,
            "speed": np.round(self.speed_mps, 9).tolist(),
            "position": np.round(self.position_m, 9).tolist(),
            "events": self.events, "commands": self.commands,
            "busy": self.opportunities.tolist(), "geometry": self.geometry,
            "rng_seeds": self.rng_seeds,
        })

    def position_at_ns(self, t_ns: int) -> np.ndarray:
        i = int(round(t_ns / self.dt_ns))
        i = min(max(i, 0), len(self.position_m) - 1)
        return self.position_m[i]

    def speed_at_ns(self, t_ns: int) -> float:
        i = int(round(t_ns / self.dt_ns))
        i = min(max(i, 0), len(self.speed_mps) - 1)
        return float(self.speed_mps[i])


def detect_events(speed: np.ndarray, dt_ns: int, onset_speed: float = 0.10,
                  onset_sustain_s: float = 0.100, quiet_speed: float = 0.03,
                  quiet_pre_s: float = 0.500, end_quiet_s: float = 0.300) -> list[dict[str, Any]]:
    """R07 pilot definitions, implemented literally on the sampled speed trace."""
    n_on = max(1, int(round(onset_sustain_s * NS_PER_S / dt_ns)))
    n_pre = max(1, int(round(quiet_pre_s * NS_PER_S / dt_ns)))
    n_end = max(1, int(round(end_quiet_s * NS_PER_S / dt_ns)))
    above = speed > onset_speed
    quiet = speed < quiet_speed
    events = []
    i = 0
    n = len(speed)
    while i < n:
        if not above[i]:
            i += 1
            continue
        # sustained crossing
        j = i + n_on
        if j > n or not np.all(above[i:j]):
            i += 1
            continue
        # quiet prehistory: a >=500 ms quiet run somewhere before the ramp.
        # Acceleration means the 500 ms need not be adjacent to the crossing;
        # find the last non-quiet sample before the crossing and require the
        # preceding 500 ms window to be quiet.
        r = i
        while r > 0 and not quiet[r - 1]:
            r -= 1
        lo = max(0, r - n_pre)
        if r - lo < n_pre or not np.all(quiet[lo:r]):
            i += 1
            continue
        onset = i
        # find end: first run of n_end quiet samples
        k = onset + n_on
        end = None
        while k + n_end <= n:
            if np.all(quiet[k:k + n_end]):
                end = k
                break
            k += 1
        if end is None:
            end = n
        events.append({
            "onset_index": int(onset),
            "end_index": int(end),
            "onset_ns": int(onset) * dt_ns,
            "end_ns": int(end) * dt_ns,
            "uncertainty_ns": int(dt_ns),
            "valid_interval": [int(onset) * dt_ns, int(end) * dt_ns],
            "annotation_method": "speed_threshold_v1",
            "target_key": "robot-0",
        })
        # continue after the event ends (plus quiet gap)
        i = max(end, i + n_on)
    return events


def _smooth_ramp(n_rise: int, n_flat: int, n_fall: int, peak: float) -> np.ndarray:
    rise = 0.5 * peak * (1 - np.cos(np.linspace(0, np.pi, max(2, n_rise))))
    flat = np.full(max(0, n_flat), peak)
    fall = 0.5 * peak * (1 + np.cos(np.linspace(0, np.pi, max(2, n_fall))))
    return np.concatenate([rise, flat, fall])


def _packets_v2(seed, tr, truth, nbin, bin_ns, idle_rate, active_rate, loss, jitter_ns, n_dev,
                bg_rate, duration_ns, packets, pmeta) -> None:
    """Intervention-ready traffic (`traffic.stream_version: 2`, CONTROLLED_CUE only).

    Every process has its own keyed random stream, so changing one factor cannot change
    another:

    * idle traffic: a Poisson process at the idle rate, independent of every cue setting;
    * event cue burst: a keyed, time-shifted copy of one burst shape per event. The lead
      (`traffic.lead_ms`) moves the burst without changing its duration, packet count or
      content; its nominal duration is the event duration plus the nominal lead and jitter
      (`traffic.nominal_lead_ms`, default 150), which equals the legacy window at the
      nominal lead. Delivery is `u < traffic.cue_reliability` with one shared uniform per
      burst, so thinning is nested across reliabilities;
    * false bursts: a uniform per 10 ms bin compared with `false_cue_rate_hz *
      traffic.false_cue_multiplier`, so the set is nested across multipliers and does not
      depend on lead or reliability;
    * background devices: their own stream.
    """
    from .config import rng as _rng
    bin_s = bin_ns / NS_PER_S
    delay_ns = int(tr["delay_ms"] * NS_PER_MS)
    lead_ns = int(float(tr["lead_ms"]) * NS_PER_MS)
    nominal_lead_ns = int(float(tr.get("nominal_lead_ms", 150.0)) * NS_PER_MS)
    reliability = float(tr.get("cue_reliability", 1.0))
    fc_mult = float(tr.get("false_cue_multiplier", 1.0))
    fc_rate = float(tr["false_cue_rate_hz"])

    def add(obs, avail, direction, length, proto, device, meta):
        if not (0 <= obs < duration_ns):
            return
        packets.append({"issue_ns": int(obs), "observed_ns": int(obs),
                        "available_ns": int(max(obs, avail)),
                        "feature_ready_ns": int(max(obs, avail)),
                        "direction": direction, "length_bytes": int(length), "protocol": proto,
                        "capture_point": "application_proxy", "device_key": device,
                        "payload_stripped": True})
        pmeta.append(meta)

    g = _rng(seed, "traffic_idle")
    for b in range(nbin):
        for _ in range(int(g.poisson(idle_rate * bin_s))):
            obs = int(b * bin_ns + g.integers(0, bin_ns))
            avail = obs + delay_ns + int(g.exponential(jitter_ns / 2))
            if g.random() < loss:
                continue
            add(obs, avail, "ul" if g.random() < 0.55 else "dl",
                g.integers(tr["packet_bytes_idle"][0], tr["packet_bytes_idle"][1] + 1),
                "udp" if g.random() < 0.8 else "tcp", "dev-robot-0", {"kind": "idle"})

    extra_rate = max(0.0, active_rate - idle_rate)
    for j, e in enumerate(truth):
        u = float(_rng(seed, "cue_reliability", int(e["onset_ns"])).random())
        if not u < reliability:
            continue
        start = int(e["onset_ns"]) - lead_ns - jitter_ns
        dur = (int(e["end_ns"]) - int(e["onset_ns"])) + nominal_lead_ns + jitter_ns
        gb = _rng(seed, "cue_burst", int(e["onset_ns"]))
        for rb in range(int(-(-dur // bin_ns))):
            for _ in range(int(gb.poisson(extra_rate * bin_s))):
                off = int(gb.integers(0, bin_ns))
                obs = start + rb * bin_ns + off
                avail = obs + delay_ns + int(gb.exponential(jitter_ns / 2))
                if gb.random() < loss:
                    continue
                add(obs, avail, "ul" if gb.random() < 0.55 else "dl",
                    gb.integers(tr["packet_bytes_active"][0], tr["packet_bytes_active"][1] + 1),
                    "udp" if gb.random() < 0.8 else "tcp", "dev-robot-0",
                    {"kind": "cue_burst", "event": int(j)})

    windows = [(int(e["onset_ns"]) - nominal_lead_ns - jitter_ns, int(e["end_ns"])) for e in truth]
    u_bins = _rng(seed, "false_cue_u").random(nbin)
    for b in range(nbin):
        tb = b * bin_ns
        if any(lo <= tb <= hi for lo, hi in windows):
            continue
        if u_bins[b] < min(1.0, fc_rate * fc_mult * bin_s):
            gf = _rng(seed, "false_cue_content", b)
            base = int(tb + gf.integers(0, bin_ns))
            for _ in range(int(gf.integers(3, 10))):
                observed = int(base + gf.integers(0, 20 * NS_PER_MS))
                available = observed + delay_ns + int(gf.exponential(jitter_ns / 2))
                add(observed, available, "ul", gf.integers(80, 900), "udp", "dev-robot-0",
                    {"kind": "false_cue", "burst": int(b)})

    gbg = _rng(seed, "traffic_background")
    for di in range(1, n_dev):
        for b in range(nbin):
            for _ in range(int(gbg.poisson(bg_rate * bin_s))):
                obs = int(b * bin_ns + gbg.integers(0, bin_ns))
                avail = obs + delay_ns + int(gbg.exponential(jitter_ns / 2))
                add(obs, avail, "ul" if gbg.random() < 0.5 else "dl",
                    gbg.integers(40, 1200), "udp", f"dev-bg-{di}", {"kind": "background"})


def generate_world(seed: int, cfg: Mapping[str, Any], cue_mode: str | None = None) -> World:
    r = cfg["robot"]
    rf = cfg["radio"]
    tr = cfg["traffic"]
    tm = cfg["time"]
    cue_mode = cue_mode or tr["cue_mode"]
    duration_ns = int(cfg["study"]["duration_s"] * NS_PER_S)
    dt_ns = int(r["sample_dt_s"] * NS_PER_S)
    n = duration_ns // dt_ns
    t_ns = np.arange(n, dtype=np.int64) * dt_ns

    task_rng = rng(seed, "task")
    cmd_rng = rng(seed, "commands")
    net_rng = rng(seed, "network")
    pkt_rng = rng(seed, "traffic")
    opp_rng = rng(seed, "opportunities")
    noise_rng = rng(seed, "motion_noise")

    speed = np.abs(noise_rng.normal(0.0, 0.004, size=n))  # stationary jitter below thresholds
    # Latent task: Poisson starts, minimum spacing enforced.
    rate = 0.30
    starts_idx: list[int] = []
    warm = int(cfg["study"]["warmup_s"] * NS_PER_S / dt_ns)
    tcur = warm + int(0.8 * NS_PER_S / dt_ns)
    # Optional diagnostic (default 0 = historical stream, bit-identical): shift the task-start lattice
    # by a fixed or per-world random offset in [0, 100) ms; physical durations and order are untouched.
    shift_ms = r.get("task_lattice_shift_ms", 0.0)
    if shift_ms == "random":
        shift_ms = float(rng(seed, "task_lattice").uniform(0.0, 100.0))
    tcur += int(float(shift_ms) * NS_PER_MS / dt_ns)
    # Task process (versioned; the default reproduces the historical stream bit for bit):
    #   legacy           attempts on a 100 ms lattice with Bernoulli probability rate*dt*2 (about 0.006 per second, not the
    #                    nominal 0.30), skips ahead by a duration that is redrawn when the motion is built, and inserts a
    #                    fixed start at 3.0 s when no task was drawn;
    #   no_forced_start  identical draws, but a world with no drawn task stays empty;
    #   continuous_time  exponential waiting time on eligible time (intensity `task_rate_hz` per eligible second), then
    #                    the busy interval and the same refractory gap; every duration is drawn once and reused, and
    #                    each start is quantised once to the physical sample grid.
    process = str(r.get("task_process", "legacy"))
    if process not in ("legacy", "no_forced_start", "continuous_time"):
        raise ValueError(f"robot.task_process {process!r} is not defined")
    pre_dur: dict[int, int] = {}
    end_lim = n - int(1.5 * NS_PER_S / dt_ns)
    if process == "continuous_time":
        lam = float(r["task_rate_hz"])
        while True:
            st = tcur + int(round(task_rng.exponential(1.0 / lam) * NS_PER_S / dt_ns))
            if st >= end_lim:
                break
            dur_idx = int(task_rng.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns)
            starts_idx.append(int(st))
            pre_dur[int(st)] = dur_idx
            tcur = st + dur_idx + int((1.2 + task_rng.exponential(1.2)) * NS_PER_S / dt_ns)
    else:
        while tcur < end_lim:
            if task_rng.random() < rate * dt_ns / NS_PER_S * 2.0:
                starts_idx.append(int(tcur))
                dur_idx = int(task_rng.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns)
                tcur += dur_idx + int((1.2 + task_rng.exponential(1.2)) * NS_PER_S / dt_ns)
            else:
                tcur += int(0.1 * NS_PER_S / dt_ns)
    if bool(r.get("stationary", False)):
        # Null-motion control: no task starts, no events, only stationary jitter.
        starts_idx = []
    elif not starts_idx and process == "legacy":
        starts_idx = [int(3.0 * NS_PER_S / dt_ns)]
    # Optional diagnostics (defaults 0: the historical stream is bit-identical). The task-start sequence is drawn exactly
    # as before and then translated in time: `task_lattice_shift_ms` moves the phase of the 100 ms task lattice,
    # `task_clock_origin_s` moves the whole task clock (including the fixed fallback start). Durations, gaps, order and every
    # other draw are untouched; a start beyond the episode end is dropped.
    shift_ms = r.get("task_lattice_shift_ms", 0.0)
    if shift_ms == "random":
        shift_ms = float(rng(seed, "task_lattice").uniform(0.0, 100.0))
    origin_s = r.get("task_clock_origin_s", 0.0)
    if origin_s == "random":
        origin_s = float(rng(seed, "task_clock_origin").uniform(0.0, 20.0))
    shift_idx = int((float(shift_ms) * NS_PER_MS + float(origin_s) * NS_PER_S) / dt_ns)
    if shift_idx:
        pre_dur = {s + shift_idx: d for s, d in pre_dur.items()}
        starts_idx = [s + shift_idx for s in starts_idx if s + shift_idx < n - int(1.5 * NS_PER_S / dt_ns)]
    starts_idx = sorted(set(starts_idx))

    events: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    pos = np.tile(np.asarray(rf["target_start_m"], dtype=float), (n, 1))
    direction = 1.0
    for ev_i, st in enumerate(starts_idx):
        if st in pre_dur:
            dur_idx = pre_dur[st]                  # continuous_time: the duration drawn once is the duration used
        else:
            dur_idx = int(task_rng.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns)
        dur_idx = min(dur_idx, n - st - 10)
        if dur_idx < int(0.3 * NS_PER_S / dt_ns):
            continue
        peak = float(task_rng.uniform(0.25, r["speed_max_mps"]))
        external = task_rng.random() < r["p_external_motion"]
        cmd_without_motion = (not external) and task_rng.random() < r["p_command_without_motion"]
        cancel = (not external) and task_rng.random() < 0.10
        # command precedes motion when not external
        issue_ns = int(st * dt_ns - cmd_rng.uniform(100, 260) * NS_PER_MS)
        issue_ns = max(warm * dt_ns, issue_ns)
        net_delay = int(net_rng.gamma(2.0, r["network_delay_ms"] / 2.0) * NS_PER_MS)
        arrival = issue_ns + net_delay
        if not external:
            commands.append({
                "issue_ns": int(issue_ns),
                "observed_ns": int(arrival),
                "arrival_ns": int(arrival),
                "available_ns": int(arrival),
                "feature_ready_ns": int(arrival),
                "command_type": "velocity_cmd" if not cancel else "cancel_cmd",
                "units": "m/s",
                "permission_scope": "authorized_application",
                "robot_key": "robot-0",
                "cancelled": bool(cancel),
            })
        if cmd_without_motion or cancel:
            continue
        n_rise = int(task_rng.uniform(0.15, 0.35) * NS_PER_S / dt_ns)
        n_fall = int(task_rng.uniform(0.15, 0.35) * NS_PER_S / dt_ns)
        n_flat = max(0, dur_idx - n_rise - n_fall)
        prof = _smooth_ramp(n_rise, n_flat, n_fall, peak)
        # actuation / motion lag shifts the profile start
        lag = int((r["actuation_delay_ms"] + r["motion_lag_ms"]) * NS_PER_MS / dt_ns)
        start = min(n - 1, st + lag)
        end = min(n, start + len(prof))
        if end <= start:
            continue
        speed[start:end] = np.maximum(speed[start:end], prof[:end - start])
        events.append({
            "target_key": "robot-0", "onset_hint_ns": int(st * dt_ns),
            "end_hint_ns": int(end * dt_ns), "external": bool(external),
            "command_ref": None if external else len(commands) - 1,
            "peak_speed_mps": peak,
            "annotation_method": "latent_task; physical label derived from speed",
        })

    # integrate position during motion
    p = np.asarray(rf["target_start_m"], dtype=float).copy()
    for i in range(n):
        v = float(speed[i])
        # move along y between two endpoints
        if p[1] > rf["target_end_m"][1] - 0.05:
            direction = -1.0
        elif p[1] < rf["target_start_m"][1] + 0.05:
            direction = 1.0
        p = p + np.array([0.0, direction * v * dt_ns / NS_PER_S, 0.0])
        pos[i] = p

    labels = detect_events(speed, dt_ns, r["onset_speed_mps"], r["onset_sustain_s"],
                           r["quiet_speed_mps"], r["quiet_pre_s"], r["end_quiet_s"])
    # truth fields required by the contract
    truth = []
    for j, lab in enumerate(labels):
        lead_ms = None
        for c in commands:
            if (c.get("command_type") == "velocity_cmd" and not c.get("cancelled") and
                    c["available_ns"] <= lab["onset_ns"]):
                lead_ms = (lab["onset_ns"] - c["available_ns"]) / NS_PER_MS
        truth.append({
            "cue_lead_ms": lead_ms,
            "event_key": f"ev-{j:03d}",
            "target_key": lab["target_key"],
            "onset_ns": lab["onset_ns"],
            "end_ns": lab["end_ns"],
            "uncertainty_ns": lab["uncertainty_ns"],
            "annotation_method": lab["annotation_method"],
            "valid_interval": lab["valid_interval"],
        })

    # Traffic packets.  cue_mode controls whether communication precedes motion.
    idle_rate = tr["idle_rate_hz"] * float(tr.get("load_multiplier", 1.0))
    active_rate = tr["active_rate_hz"] * float(tr.get("load_multiplier", 1.0))
    loss = float(tr.get("loss_fraction", 0.0))
    lead_ns = int(tr["lead_ms"] * NS_PER_MS)
    jitter_ns = int(tr["cue_jitter_ms"] * NS_PER_MS)
    bin_ns = 10 * NS_PER_MS
    packets: list[dict[str, Any]] = []
    pmeta: list[dict[str, Any]] = []     # offline provenance, parallel to `packets`
    nbin = duration_ns // bin_ns
    event_windows = [(e["onset_ns"], e["end_ns"]) for e in truth]
    simulation_mode = str(cfg["study"].get("simulation_mode", "CONTROLLED_CUE")).upper()
    stream_version = int(tr.get("stream_version", 1))
    added_delay_ns = int(float(tr.get("added_delay_ms", 0.0)) * NS_PER_MS)
    if stream_version >= 2 and (simulation_mode != "CONTROLLED_CUE" or cue_mode != "useful"):
        raise ValueError("traffic.stream_version 2 is defined for CONTROLLED_CUE with cue_mode useful")
    for b in range(nbin):
        if stream_version >= 2:
            break
        tb = b * bin_ns
        src: dict[str, Any] = {"kind": "idle"}
        if simulation_mode == "TASK_DRIVEN":
            # Traffic follows observed command/transport windows, never future
            # motion labels.  Cancelled commands still produce traffic.
            hit = [i for i, c in enumerate(commands)
                   if c["issue_ns"] <= tb <= c["available_ns"] + int(tr["lead_ms"] * NS_PER_MS)]
            cue = bool(hit)
            if cue:
                src = {"kind": "command_window", "command": int(hit[0])}
        elif cue_mode == "useful":
            hit = [j for j, (on, en) in enumerate(event_windows)
                   if (on - lead_ns - jitter_ns) <= tb <= en]
            cue = bool(hit)
            if cue:
                src = {"kind": "cue_burst", "event": int(hit[0])}
        elif cue_mode == "delayed":
            cue = any((on + 50 * NS_PER_MS) <= tb <= en for on, en in event_windows)
            if cue:
                src = {"kind": "cue_burst", "event": None}
        else:
            cue = False
        lam = (active_rate if cue else idle_rate) * bin_ns / NS_PER_S
        count = pkt_rng.poisson(lam)
        for _ in range(int(count)):
            obs = int(tb + pkt_rng.integers(0, bin_ns))
            avail = obs + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
            if pkt_rng.random() < loss:
                continue
            pmeta.append(src)
            packets.append({
                "issue_ns": int(obs), "observed_ns": int(obs),
                "available_ns": int(max(obs, avail)),
                "feature_ready_ns": int(max(obs, avail)),
                "direction": "ul" if pkt_rng.random() < 0.55 else "dl",
                "length_bytes": int(pkt_rng.integers(
                    tr["packet_bytes_active"][0] if cue else tr["packet_bytes_idle"][0],
                    tr["packet_bytes_active"][1] if cue else tr["packet_bytes_idle"][1] + 1)),
                "protocol": "udp" if pkt_rng.random() < 0.8 else "tcp",
                "capture_point": "application_proxy",
                "device_key": "dev-robot-0",
                "payload_stripped": True,
            })
    # independent false cues during idle periods
    fc_rate = tr["false_cue_rate_hz"]
    for b in range(nbin):
        if stream_version >= 2:
            break
        tb = b * bin_ns
        if any(on - lead_ns <= tb <= en for on, en in event_windows):
            continue
        if pkt_rng.random() < fc_rate * bin_ns / NS_PER_S:
            base = int(tb + pkt_rng.integers(0, bin_ns))
            for _ in range(int(pkt_rng.integers(3, 10))):
                observed = int(base + pkt_rng.integers(0, 20 * NS_PER_MS))
                available = observed + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
                pmeta.append({"kind": "false_cue", "burst": int(b)})
                packets.append({
                    "issue_ns": observed, "observed_ns": observed,
                    "available_ns": int(available), "feature_ready_ns": int(available),
                    "direction": "ul", "length_bytes": int(pkt_rng.integers(80, 900)),
                    "protocol": "udp", "capture_point": "application_proxy",
                    "device_key": "dev-robot-0", "payload_stripped": True,
                })
    # additional unrelated devices raise load without carrying motion truth
    n_dev = max(1, int(tr.get("n_devices", 1)))
    bg_rate = float(tr.get("background_hz", 2.0)) * float(tr.get("load_multiplier", 1.0))
    for di in range(1, n_dev):
        if stream_version >= 2:
            break
        for b in range(nbin):
            lam_bg = bg_rate * bin_ns / NS_PER_S
            for _ in range(int(pkt_rng.poisson(lam_bg))):
                obs = int(b * bin_ns + pkt_rng.integers(0, bin_ns))
                avail = obs + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
                pmeta.append({"kind": "background"})
                packets.append({
                    "issue_ns": obs, "observed_ns": obs,
                    "available_ns": int(max(obs, avail)),
                    "feature_ready_ns": int(max(obs, avail)),
                    "direction": "ul" if pkt_rng.random() < 0.5 else "dl",
                    "length_bytes": int(pkt_rng.integers(40, 1200)),
                    "protocol": "udp", "capture_point": "application_proxy",
                    "device_key": f"dev-bg-{di}", "payload_stripped": True,
                })
    if stream_version >= 2:
        _packets_v2(seed, tr, truth, nbin, bin_ns, idle_rate, active_rate, loss, jitter_ns,
                    n_dev, bg_rate, duration_ns, packets, pmeta)
    if added_delay_ns:
        # A pure delay of availability and feature readiness. Content, observation time and
        # causal order are untouched; the earlier-than-available case is never produced.
        for p in packets:
            p["available_ns"] += added_delay_ns
            p["feature_ready_ns"] += added_delay_ns
    for p in packets:
        if not (0 <= p["issue_ns"] <= p["observed_ns"] <= p["available_ns"] <=
                p["feature_ready_ns"]):
            raise ValueError(f"packet time contract violated: {p}")
    order = sorted(range(len(packets)),
                   key=lambda i: (packets[i]["observed_ns"], packets[i]["available_ns"]))
    packets = [packets[i] for i in order]
    pmeta = [pmeta[i] for i in order]

    # Offline provenance of each detected event: which latent task, command and cue burst it
    # belongs to. Used only by the evaluation audit, never by a policy.
    ev_meta: list[dict[str, Any]] = []
    for j, lab in enumerate(truth):
        cand = [(lab["onset_ns"] - le["onset_hint_ns"], k) for k, le in enumerate(events)
                if 0 <= lab["onset_ns"] - le["onset_hint_ns"] <= int(1.0 * NS_PER_S)]
        k = min(cand)[1] if cand else None
        ev_meta.append({"latent_index": k,
                        "external": bool(events[k]["external"]) if k is not None else None,
                        "command_ref": events[k]["command_ref"] if k is not None else None})

    slot_ns = int(tm["slot_duration_s"] * NS_PER_S)
    n_slots = duration_ns // slot_ns
    opportunities = opp_rng.random(n_slots) < rf["opportunity_busy_prob"]

    seeds = {name: int.from_bytes(bytes.fromhex(str(
        __import__("hashlib").sha256(f"{seed}:{name}".encode()).hexdigest()[:16])), "little")
        for name in ("radio_noise", "channel", "policy", "receiver")}

    return World(
        seed=seed, duration_ns=duration_ns, dt_ns=dt_ns, speed_mps=speed,
        position_m=pos, events=truth, commands=commands, packets=packets,
        opportunities=opportunities, slot_duration_ns=slot_ns, cue_mode=cue_mode,
        simulation_mode=simulation_mode, packet_meta=pmeta, event_meta=ev_meta,
        geometry={
            "tx_position_m": rf["tx_position_m"], "rx_position_m": rf["rx_position_m"],
            "fc_hz": rf["fc_hz"], "association": "robot-0 -> dev-robot-0 known",
            "scenario": "one connected mobile robot on a bounded path",
        },
        rng_seeds=seeds,
    )


def world_summary(w: World) -> dict[str, Any]:
    idle_ns = w.duration_ns - sum(e["end_ns"] - e["onset_ns"] for e in w.events)
    return {
        "seed": w.seed, "duration_s": w.duration_ns / NS_PER_S,
        "n_events": len(w.events), "cue_mode": w.cue_mode,
        "simulation_mode": w.simulation_mode,
        "n_packets": len(w.packets), "n_commands": len(w.commands),
        "busy_fraction": float(np.mean(w.opportunities)) if len(w.opportunities) else 0.0,
        "idle_s": idle_ns / NS_PER_S,
        "exogenous_hash": w.exogenous_hash(),
    }
