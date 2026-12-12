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

    def exogenous_hash(self) -> str:
        return sha256_json({
            "seed": self.seed, "duration_ns": self.duration_ns, "dt_ns": self.dt_ns,
            "speed": np.round(self.speed_mps, 9).tolist(),
            "position": np.round(self.position_m, 9).tolist(),
            "events": self.events, "commands": self.commands, "packets": self.packets,
            "busy": self.opportunities.tolist(), "cue_mode": self.cue_mode,
            "geometry": self.geometry,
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
    while tcur < n - int(1.5 * NS_PER_S / dt_ns):
        if task_rng.random() < rate * dt_ns / NS_PER_S * 2.0:
            starts_idx.append(int(tcur))
            dur_idx = int(task_rng.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns)
            tcur += dur_idx + int((1.2 + task_rng.exponential(1.2)) * NS_PER_S / dt_ns)
        else:
            tcur += int(0.1 * NS_PER_S / dt_ns)
    if bool(r.get("stationary", False)):
        # Null-motion control: no task starts, no events, only stationary jitter.
        starts_idx = []
    elif not starts_idx:
        starts_idx = [int(3.0 * NS_PER_S / dt_ns)]
    starts_idx = sorted(set(starts_idx))

    events: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    pos = np.tile(np.asarray(rf["target_start_m"], dtype=float), (n, 1))
    direction = 1.0
    for ev_i, st in enumerate(starts_idx):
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
    nbin = duration_ns // bin_ns
    event_windows = [(e["onset_ns"], e["end_ns"]) for e in truth]
    simulation_mode = str(cfg["study"].get("simulation_mode", "CONTROLLED_CUE")).upper()
    for b in range(nbin):
        tb = b * bin_ns
        if simulation_mode == "TASK_DRIVEN":
            # Traffic follows observed command/transport windows, never future
            # motion labels.  Cancelled commands still produce traffic.
            cue = any(c["issue_ns"] <= tb <= c["available_ns"] + int(tr["lead_ms"] * NS_PER_MS)
                      for c in commands)
        elif cue_mode == "useful":
            cue = any((on - lead_ns - jitter_ns) <= tb <= en for on, en in event_windows)
        elif cue_mode == "delayed":
            cue = any((on + 50 * NS_PER_MS) <= tb <= en for on, en in event_windows)
        else:
            cue = False
        lam = (active_rate if cue else idle_rate) * bin_ns / NS_PER_S
        count = pkt_rng.poisson(lam)
        for _ in range(int(count)):
            obs = int(tb + pkt_rng.integers(0, bin_ns))
            avail = obs + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
            if pkt_rng.random() < loss:
                continue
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
        tb = b * bin_ns
        if any(on - lead_ns <= tb <= en for on, en in event_windows):
            continue
        if pkt_rng.random() < fc_rate * bin_ns / NS_PER_S:
            base = int(tb + pkt_rng.integers(0, bin_ns))
            for _ in range(int(pkt_rng.integers(3, 10))):
                observed = int(base + pkt_rng.integers(0, 20 * NS_PER_MS))
                available = observed + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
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
        for b in range(nbin):
            lam_bg = bg_rate * bin_ns / NS_PER_S
            for _ in range(int(pkt_rng.poisson(lam_bg))):
                obs = int(b * bin_ns + pkt_rng.integers(0, bin_ns))
                avail = obs + int(tr["delay_ms"] * NS_PER_MS) + int(pkt_rng.exponential(jitter_ns / 2))
                packets.append({
                    "issue_ns": obs, "observed_ns": obs,
                    "available_ns": int(max(obs, avail)),
                    "feature_ready_ns": int(max(obs, avail)),
                    "direction": "ul" if pkt_rng.random() < 0.5 else "dl",
                    "length_bytes": int(pkt_rng.integers(40, 1200)),
                    "protocol": "udp", "capture_point": "application_proxy",
                    "device_key": f"dev-bg-{di}", "payload_stripped": True,
                })
    for p in packets:
        if not (0 <= p["issue_ns"] <= p["observed_ns"] <= p["available_ns"] <=
                p["feature_ready_ns"]):
            raise ValueError(f"packet time contract violated: {p}")
    packets.sort(key=lambda x: (x["observed_ns"], x["available_ns"]))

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
        simulation_mode=simulation_mode,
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
