"""Independent Oracle feasibility audit.

Runs only against this worktree's committed package. It does not modify
src/isaclab, and it does not read confirmatory holdout seeds.

Development seeds: 4000-4119.
Excluded: train 1000-1029, validation 2000-2009, pilot 3000-3009,
historical test 5000-5029, sensitivity 7000-7002, stress 9000-9002,
and the reserved future confirmatory range 10000-11499.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from isaclab.config import load_config
from isaclab.constants import NS_PER_MS, NS_PER_S
from isaclab.events import generate_world
from isaclab.experiment import collect_density_scores, run_episode
from isaclab.metrics import poisson_upper_rate, score_episode
from isaclab.policies import POLICIES, BasePolicy, DetectorState
from isaclab.radio import (
    RadioConfig,
    RadioLink,
    fit_score_densities,
    log_likelihood_ratio,
    motion_score,
)
from isaclab.scheduler import CommonScheduler, SlotRequest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit" / "independent-oracle"
SEEDS = list(range(4000, 4120))
FORBIDDEN = (
    set(range(1000, 1030))
    | set(range(2000, 2010))
    | set(range(3000, 3010))
    | set(range(5000, 5030))
    | set(range(7000, 7003))
    | set(range(9000, 9003))
    | set(range(10000, 11500))
)
# Fixed 6 ms symbol spacing (12 slots of 0.5 ms). The target duration is the
# requested aperture; actual_span_ms is what that symbol count produces.
# (target_ms, n_symbols, spacing_slots). symbol_count keeps the repository's
# 6 ms symbol step and changes how many symbols are averaged. aperture keeps
# 12 symbols and spreads them across the requested duration.
SYMBOL_COUNT_PLAN = (
    (10, 3, 12),
    (20, 4, 12),
    (33, 7, 12),
    (50, 9, 12),
    (66, 12, 12),
    (100, 17, 12),
    (150, 26, 12),
)
APERTURE_PLAN = (
    (10, 12, 2),
    (20, 12, 4),
    (33, 12, 6),
    (50, 12, 9),
    (66, 12, 12),
    (100, 12, 18),
    (150, 12, 27),
)
DURATION_PLAN = SYMBOL_COUNT_PLAN
SPACING_SLOTS = 12
BUDGETS = (0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50, 1.0)
DEADLINES_MS = (50, 100, 200, 300, 500)
DELAYS_MS = (0, 40, 80, 140, 200, 280)
FROZEN_A = 8.0
HORIZON_MS = 500.0
WORKERS = 24


class AdvanceDelayPolicy(BasePolicy):
    """Onset-informed open-loop scheduler.

    The first look is placed so its first sample falls at onset + delay.
    Further looks are issued only until the detector alarms or the horizon
    ends. Idle time is not sensed. This is not claimed to be optimal.
    """

    name = "advance_delay"
    uses_onsets = True

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        if self.cfg.get("audit_respect_cooldown") and not self.can_start(t_ns):
            return []
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        ctrl = int(self.cfg["time"]["ctrl_delay_slots"])
        lead = int(self.cfg["time"]["lead_slots"])
        ticks = int(self.cfg["time"]["tick_slots"])
        delay_ns = int(round(float(self.cfg.get("audit_delay_ms", 0.0)) * NS_PER_MS))
        horizon_ns = int(round(float(self.cfg.get("audit_horizon_ms", HORIZON_MS)) * NS_PER_MS))
        if not hasattr(self, "placed"):
            self.placed = {}
        onsets = [int(e) for e in ctx.get("oracle_onsets", [])]
        earliest = slot + ctrl + lead
        due = []
        for onset in onsets:
            if onset in self.placed or t_ns > onset + horizon_ns:
                continue
            target = onset + delay_ns
            ideal = int(math.ceil(target / slot_ns))
            need = ideal - ctrl - lead
            if need >= slot + ticks:
                continue
            due.append((target, ideal, onset))
        if due:
            _target, ideal, onset = min(due)
            start = ideal if earliest <= ideal else earliest
            look = self.make_look(start, ctx["n_slots"], "advance")
            if look:
                self.placed[onset] = int(self.det.alarms)
            return [look] if look else []
        active = [o for o, n_alarm in self.placed.items()
                  if o <= t_ns <= o + horizon_ns and self.det.alarms <= n_alarm]
        if not active:
            return []
        onset = min(active)
        if earliest * slot_ns > onset + horizon_ns:
            return []
        look = self.make_look(earliest, ctx["n_slots"], "advance")
        return [look] if look else []


class ContinuousLookPolicy(BasePolicy):
    """Back-to-back looks of the configured aperture. No onset knowledge."""

    name = "continuous_look"

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        ctrl = int(self.cfg["time"]["ctrl_delay_slots"])
        lead = int(self.cfg["time"]["lead_slots"])
        look = self.make_look(slot + ctrl + lead, ctx["n_slots"], "continuous")
        return [look] if look else []


POLICIES["advance_delay"] = AdvanceDelayPolicy
POLICIES["continuous_look"] = ContinuousLookPolicy


def actual_span_ms(n_symbols: int, spacing_slots: int = SPACING_SLOTS) -> float:
    return (n_symbols - 1) * spacing_slots * 0.5


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def isolated_look_grants(n_symbols: int, budget: float, spacing_slots: int = SPACING_SLOTS,
                         capacity: float = 1.5) -> dict:
    """Exact admission of one look when the bucket starts full and nothing else is pending."""
    start = 1000
    sched = CommonScheduler(budget, 200_000, capacity, True)
    reqs = [SlotRequest(start + i * spacing_slots, "look", 1) for i in range(n_symbols)]
    adm = sched.admit(reqs, start - 1)
    granted = [a for a in adm if a.granted and not a.shared]
    reasons = {}
    for a in adm:
        if not a.granted:
            reasons[a.reason] = reasons.get(a.reason, 0) + 1
    min_samples = max(2, n_symbols // 3)
    return {
        "n_symbols": n_symbols,
        "spacing_slots": spacing_slots,
        "budget_fraction": budget,
        "granted": len(granted),
        "min_samples": min_samples,
        "score_possible": len(granted) >= min_samples,
        "denial_reasons": reasons,
    }


def llr_curve(dens: dict, A: float) -> dict:
    """The fitted alternative is wider than the null, so both tails raise the LLR."""
    zs = np.linspace(-2.0, 3.0, 10001)
    llrs = np.array([log_likelihood_ratio(float(z), dens) for z in zs])
    above = llrs >= A - 1e-9
    regions = []
    if above.any():
        breaks = np.where(np.diff(above.astype(int)) != 0)[0]
        idx = [0, *([int(b) + 1 for b in breaks]), len(zs)]
        for a, b in zip(idx, idx[1:]):
            if above[a]:
                regions.append([float(zs[a]), float(zs[min(b, len(zs) - 1)])])
    positive = next((lo for lo, hi in regions if hi > 0 and lo >= -0.05), None)
    negative = next((hi for lo, hi in regions if lo < 0), None)
    h = 2.0
    max_llr = float(np.max(np.abs(llrs)))  # clip makes the extreme value 8
    return {
        "regions_where_llr_ge_A": regions,
        "positive_z_for_llr_ge_A": positive,
        "negative_tail_reaches_llr_A": negative is not None and negative < 0,
        "llr_at_z0": float(log_likelihood_ratio(0.0, dens)),
        "llr_at_z_neg_0_5": float(log_likelihood_ratio(-0.5, dens)),
        "llr_clip": 8.0,
        "max_abs_llr_on_grid": max_llr,
        "one_update_from_floor_can_alarm": bool(8.0 - h >= A - 1e-12),
        "one_update_from_zero_can_alarm_if_saturated": bool(8.0 >= A - 1e-12),
        "floor_h": h,
        "A": A,
    }


def _geometry(cfg: dict, n_symbols: int, A: float, capacity: float,
              proc_slots: int, snr_db: float, spacing_slots: int = SPACING_SLOTS) -> dict:
    cfg["scheduler"]["burst_length"] = int(n_symbols)
    cfg["scheduler"]["burst_spacing_slots"] = int(spacing_slots)
    cfg["scheduler"]["decusum_A"] = float(A)
    cfg["scheduler"]["bucket_capacity_probes"] = float(capacity)
    cfg["radio"]["symbols_per_look"] = int(n_symbols)
    cfg["radio"]["symbol_spacing_slots"] = int(spacing_slots)
    cfg["radio"]["snr_db"] = float(snr_db)
    cfg["time"]["proc_delay_slots"] = int(proc_slots)
    cfg["audit_horizon_ms"] = HORIZON_MS
    return cfg


def _used_times(world, result) -> list[int]:
    if result.ledger is None or result.ledger.empty:
        return []
    out = []
    for rec in result.ledger.itertuples(index=False):
        if not bool(rec.granted) or bool(rec.shared):
            continue
        slot = int(rec.x_slot)
        if 0 <= slot < len(world.opportunities) and bool(world.opportunities[slot]):
            continue
        out.append(int(rec.apply_ns))
    return out


def _score_rows(world, result, spec: dict) -> tuple[list[dict], list[dict]]:
    used = _used_times(world, result)
    warmup_ns = int(spec["warmup_s"] * NS_PER_S)
    events = [e for e in world.events if e["onset_ns"] >= warmup_ns]
    rows = []
    diags = []
    for deadline in DEADLINES_MS:
        sc = score_episode(world, result.alarms_ns, deadline, spec["warmup_s"])
        deadline_ns = int(deadline * NS_PER_MS)
        covered = 0
        for e in events:
            if any(e["onset_ns"] <= t < e["onset_ns"] + deadline_ns for t in used):
                covered += 1
        rows.append({
            "seed": spec["seed"],
            "policy": spec["policy"],
            "target_duration_ms": spec["target_duration_ms"],
            "actual_span_ms": spec["actual_span_ms"],
            "geometry": spec["geometry"],
            "n_symbols": spec["n_symbols"],
            "spacing_slots": spec["spacing_slots"],
            "budget_fraction": spec["budget"],
            "delay_ms": spec["delay_ms"],
            "deadline_ms": deadline,
            "threshold_A": spec["A"],
            "snr_db": spec["snr_db"],
            "bucket_capacity": spec["capacity"],
            "proc_delay_slots": spec["proc_slots"],
            "busy_disabled": spec["busy_disabled"],
            "n_eligible": sc.n_eligible,
            "timely": sc.timely,
            "late": sc.late,
            "missed": sc.missed,
            "early": sc.early,
            "duplicate": sc.duplicate,
            "false_alarms": sc.false_alarms,
            "idle_s": sc.idle_s,
            "latency_sum_ms": float(sum(sc.latency_ms)),
            "latency_n": len(sc.latency_ms),
            "sample_coverage": covered,
            "used": int(result.scheduler["used"]),
            "granted": int(result.scheduler["granted"]),
            "requested": int(result.scheduler["requested"]),
            "denied_budget": int(result.scheduler["denied_budget"]),
            "reserved_unused": int(result.scheduler["reserved_unused"]),
            "n_slots": int(result.scheduler["n_slots"]),
            "detector_updates": int(result.detector["updates"]),
            "W_final": float(result.detector["W_final"]),
        })
    if spec["policy"] in ("advance", "current_oracle", "oracle_v2") and spec["delay_ms"] in (0, None):
        updates = result.detector_updates or []
        for e in events:
            window = [u for u in updates
                      if e["onset_ns"] <= int(u["time_ns"]) <= e["onset_ns"] + int(HORIZON_MS * NS_PER_MS)]
            post = [u for u in window if u.get("z") is not None]
            diags.append({
                "seed": spec["seed"],
                "policy": spec["policy"],
                "target_duration_ms": spec["target_duration_ms"],
                "budget_fraction": spec["budget"],
                "threshold_A": spec["A"],
                "snr_db": spec["snr_db"],
                "onset_ns": int(e["onset_ns"]),
                "end_ns": int(e["end_ns"]),
                "speed_onset_mps": world.speed_at_ns(int(e["onset_ns"])),
                "speed_100ms_mps": world.speed_at_ns(int(e["onset_ns"] + 100 * NS_PER_MS)),
                "speed_200ms_mps": world.speed_at_ns(int(e["onset_ns"] + 200 * NS_PER_MS)),
                "n_updates_in_horizon": len(post),
                "first_z": None if not post else post[0]["z"],
                "first_W_before": None if not post else post[0]["W_before"],
                "first_W_after": None if not post else post[0]["W_after"],
                "first_complete_ms": None if not post else (post[0]["time_ns"] - e["onset_ns"]) / NS_PER_MS,
                "max_W_in_horizon": None if not post else max(u["W_after"] for u in post),
                "alarm_in_horizon": any(bool(u["alarm"]) for u in post),
            })
    return rows, diags


def _run(world, cfg, policy: str, densities, budget: float, spec: dict):
    w = world
    if spec["busy_disabled"]:
        w = deepcopy(world)
        w.opportunities = np.zeros_like(world.opportunities)
    result = run_episode(w, cfg, policy, densities=densities, model=None,
                         budget_fraction=budget, seed=spec["seed"])
    return _score_rows(w, result, spec)


def _look_score(link, world, t0, n_symbols, spacing, slot_ns, sigma2, min_samples):
    times, samples = [], []
    for i in range(n_symbols):
        tt = int(t0 + i * spacing * slot_ns)
        samples.append(link.sample(tt, world))
        times.append(tt)
    return motion_score(samples, times, sigma2=sigma2, min_samples=min_samples)


def _detector_crosses(scores: list[tuple[float | None, int]], dens, A: float) -> bool:
    det = DetectorState({"scheduler": {"decusum_A": A, "decusum_h": 2.0,
                                        "decusum_mu": 0.1, "refractory_s": 1.0}}, dens)
    for z, t in scores:
        if z is not None and det.update(z, t):
            return True
    return False


def _exhaustive_for_world(world, dens, A: float) -> list[dict]:
    """Offline placement bound. Full samples, no token bucket.

    Genie counts use the realized scores to choose the window. They bound
    schedulers that cannot see the radio before they choose a start time.
    """
    warmup_ns = int(2.0 * NS_PER_S)
    events = [e for e in world.events if e["onset_ns"] >= warmup_ns]
    if not events:
        return []
    radio = RadioConfig.from_cfg(load_config(ROOT / "configs" / "confirmatory.yaml"))
    link = RadioLink(radio, world.rng_seeds["channel"], "tx0-rx0")
    sigma2 = radio.noise_floor ** 2
    slot_ns = world.slot_duration_ns
    proc_ns = 3 * slot_ns
    starts_ms = list(range(0, 401, 20))
    rows = []
    plans = [("symbol_count",) + item for item in SYMBOL_COUNT_PLAN]
    plans += [("aperture",) + item for item in APERTURE_PLAN]
    for geometry, target_ms, n_symbols, spacing in plans:
        span_ns = int(round(actual_span_ms(n_symbols, spacing) * NS_PER_MS))
        min_samples = max(2, n_symbols // 3)
        cache: dict[tuple, tuple] = {}
        for e in events:
            for delay in starts_ms:
                t0 = int(math.ceil((e["onset_ns"] + delay * NS_PER_MS) / slot_ns) * slot_ns)
                z = _look_score(link, world, t0, n_symbols, spacing, slot_ns, sigma2, min_samples)
                cache[(e["onset_ns"], delay)] = (z, t0, t0 + span_ns + proc_ns)
        for deadline in DEADLINES_MS:
            deadline_ns = int(deadline * NS_PER_MS)
            genie_single = genie_upto2 = chain0 = 0
            open_loop = {d: 0 for d in DELAYS_MS}
            for e in events:
                parsed = [(d, *cache[(e["onset_ns"], d)]) for d in starts_ms
                          if cache[(e["onset_ns"], d)][2] <= e["onset_ns"] + deadline_ns]
                if any(z is not None and log_likelihood_ratio(z, dens) >= A
                       for _d, z, _t0, _c in parsed):
                    genie_single += 1
                hit = False
                for i, (_d1, z1, _t1, c1) in enumerate(parsed):
                    if _detector_crosses([(z1, c1)], dens, A):
                        hit = True
                        break
                    for _d2, z2, t2, c2 in parsed[i + 1:]:
                        if t2 < c1:
                            continue
                        if _detector_crosses([(z1, c1), (z2, c2)], dens, A):
                            hit = True
                            break
                    if hit:
                        break
                genie_upto2 += int(hit)
                z0, _t0, c0 = cache[(e["onset_ns"], 0)]
                if c0 <= e["onset_ns"] + deadline_ns:
                    second = next((item for item in parsed if item[2] >= c0), None)
                    seq = [(z0, c0)]
                    if second is not None:
                        seq.append((second[1], second[3]))
                    chain0 += int(_detector_crosses(seq, dens, A))
                for d in DELAYS_MS:
                    if d not in starts_ms:
                        continue
                    z, _t0, complete = cache[(e["onset_ns"], d)]
                    if (z is not None and complete <= e["onset_ns"] + deadline_ns
                            and log_likelihood_ratio(z, dens) >= A):
                        open_loop[d] += 1
            row = {
                "seed": int(world.seed),
                "geometry": geometry,
                "target_duration_ms": target_ms,
                "actual_span_ms": actual_span_ms(n_symbols, spacing),
                "n_symbols": n_symbols,
                "spacing_slots": spacing,
                "deadline_ms": deadline,
                "n_eligible": len(events),
                "genie_single": genie_single,
                "genie_upto2": genie_upto2,
                "chain_from_onset": chain0,
            }
            for d, n in open_loop.items():
                row[f"openloop_delay_{d}"] = n
            rows.append(row)
    return rows


def run_seed(seed: int) -> dict:
    if seed in FORBIDDEN:
        raise RuntimeError(f"refusing holdout seed {seed}")
    t0 = time.perf_counter()
    base = load_config(ROOT / "configs" / "confirmatory.yaml")
    base["scheduler"]["decusum_A"] = FROZEN_A
    dens = json.loads((ROOT / "deliverables/study-0ba4f0ea665f4eb300d1/frozen_study/assets/densities.json").read_text())
    world = generate_world(seed, base, "useful")
    rows: list[dict] = []
    diags: list[dict] = []

    refit = {}
    refit_path = OUT / "refit_densities.json"
    if refit_path.exists():
        refit = json.loads(refit_path.read_text())

    def go(policy_name: str, label: str, target: int, n_symbols: int, budget: float,
           delay: float, spacing: int = SPACING_SLOTS, geometry: str = "symbol_count",
           A: float = FROZEN_A, capacity: float = 1.5, proc: int = 3,
           snr: float = 10.0, busy_off: bool = False, cooldown: bool = False,
           densities: dict | None = None):
        cfg = deepcopy(base)
        _geometry(cfg, n_symbols, A, capacity, proc, snr, spacing)
        cfg["audit_delay_ms"] = float(delay)
        cfg["audit_respect_cooldown"] = bool(cooldown)
        spec = {
            "seed": seed, "policy": label, "target_duration_ms": target,
            "actual_span_ms": actual_span_ms(n_symbols, spacing),
            "geometry": geometry, "n_symbols": n_symbols, "spacing_slots": int(spacing),
            "budget": float(budget), "delay_ms": float(delay), "A": float(A),
            "snr_db": float(snr), "capacity": float(capacity), "proc_slots": int(proc),
            "busy_disabled": bool(busy_off), "warmup_s": float(base["study"]["warmup_s"]),
        }
        got, diag = _run(world, cfg, policy_name, densities or dens, budget, spec)
        rows.extend(got)
        diags.extend(diag)

    for target, n_symbols, spacing in SYMBOL_COUNT_PLAN:
        for budget in BUDGETS:
            for delay in DELAYS_MS:
                go("advance_delay", "advance", target, n_symbols, budget, delay,
                   spacing=spacing)
            go("oracle", "current_oracle", target, n_symbols, budget, 0.0, spacing=spacing)
        go("continuous_look", "continuous", target, n_symbols, 1.0, 0.0, spacing=spacing)
        go("continuous_look", "continuous", target, n_symbols, 0.05, 0.0, spacing=spacing)
        go("advance_delay", "advance_unlimited_capacity", target, n_symbols, 1.0, 0.0,
           spacing=spacing, capacity=1.0e6)
        fitted = refit.get(f"symbol_count:{n_symbols}")
        if fitted:
            for budget in (0.05, 1.0):
                go("advance_delay", "advance_refit", target, n_symbols, budget, 0.0,
                   spacing=spacing, densities=fitted)
    for target, n_symbols, spacing in APERTURE_PLAN:
        for budget in BUDGETS:
            for delay in (0, 80, 140):
                go("advance_delay", "advance_aperture", target, n_symbols, budget, delay,
                   spacing=spacing, geometry="aperture")
    for budget in BUDGETS:
        go("oracle_v2", "oracle_v2", 66, 12, budget, 0.0)
        go("advance_delay", "advance_A4", 66, 12, budget, 0.0, A=4.0)
    go("advance_delay", "advance_cooldown", 66, 12, 0.05, 0.0, cooldown=True)
    go("advance_delay", "advance_cooldown", 66, 12, 1.0, 0.0, cooldown=True)
    go("advance_delay", "advance_zero_proc", 66, 12, 0.05, 0.0, proc=0)
    go("advance_delay", "advance_zero_proc", 66, 12, 1.0, 0.0, proc=0)
    go("advance_delay", "advance_no_busy", 66, 12, 0.05, 0.0, busy_off=True)
    go("advance_delay", "advance_no_busy", 66, 12, 1.0, 0.0, busy_off=True)
    for snr in (-10.0, 0.0, 10.0, 20.0, 30.0):
        go("advance_delay", "advance_snr", 66, 12, 1.0, 0.0, snr=snr)
        go("advance_delay", "advance_snr", 66, 12, 0.05, 0.0, snr=snr)

    gaps = []
    ev = sorted(e["onset_ns"] for e in world.events if e["onset_ns"] >= 2 * NS_PER_S)
    for a, b in zip(ev, ev[1:]):
        gaps.append((b - a) / NS_PER_MS)
    exhaustive = _exhaustive_for_world(world, dens, FROZEN_A)
    return {
        "seed": seed,
        "rows": rows,
        "diags": diags,
        "exhaustive": exhaustive,
        "gaps_ms": gaps,
        "seconds": time.perf_counter() - t0,
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["policy", "target_duration_ms", "actual_span_ms", "geometry", "n_symbols",
            "spacing_slots", "budget_fraction", "delay_ms", "deadline_ms", "threshold_A",
            "snr_db", "bucket_capacity", "proc_delay_slots", "busy_disabled"]
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        n = int(g["n_eligible"].sum())
        k = int(g["timely"].sum())
        p, lo, hi = wilson(k, n)
        fa = int(g["false_alarms"].sum())
        idle = float(g["idle_s"].sum())
        idle_min = idle / 60.0
        rate = fa / idle_min if idle_min > 0 else float("nan")
        upper = poisson_upper_rate(fa, idle_min) if idle_min > 0 else float("nan")
        lat_n = int(g["latency_n"].sum())
        rec.update({
            "n_worlds": int(g["seed"].nunique()),
            "n_events": n,
            "timely": k,
            "late": int(g["late"].sum()),
            "missed": int(g["missed"].sum()),
            "false_alarms": fa,
            "idle_s": idle,
            "p_timely": p,
            "p_timely_wilson_low": lo,
            "p_timely_wilson_high": hi,
            "fa_per_min": rate,
            "fa_upper95_per_min": upper,
            "fa_point_feasible": bool(rate <= 1.0) if math.isfinite(rate) else False,
            "fa_upper_feasible": bool(upper <= 1.0) if math.isfinite(upper) else False,
            "sample_coverage": int(g["sample_coverage"].sum()),
            "p_sample_coverage": (int(g["sample_coverage"].sum()) / n) if n else float("nan"),
            "mean_realized_fraction": float((g["used"] / g["n_slots"]).mean()),
            "mean_granted_fraction": float((g["granted"] / g["n_slots"]).mean()),
            "mean_used": float(g["used"].mean()),
            "latency_mean_ms": float(g["latency_sum_ms"].sum() / lat_n) if lat_n else float("nan"),
            "bound_class": "empirical",
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def minimum_cost_table(agg: pd.DataFrame) -> list[dict]:
    """In-sample minima. delay 0 is prespecified; other delays are a search."""
    out = []
    targets = (0.50, 0.80, 0.90, 0.95, 0.99)
    families = [
        ("advance_delay0_prespecified",
         (agg.policy == "advance") & np.isclose(agg.delay_ms, 0)
         & np.isclose(agg.threshold_A, 8) & np.isclose(agg.snr_db, 10)
         & np.isclose(agg.bucket_capacity, 1.5) & (agg.proc_delay_slots == 3)
         & (~agg.busy_disabled.astype(bool))),
        ("advance_best_examined_delay_insample",
         (agg.policy == "advance") & np.isclose(agg.threshold_A, 8)
         & np.isclose(agg.snr_db, 10) & np.isclose(agg.bucket_capacity, 1.5)
         & (agg.proc_delay_slots == 3) & (~agg.busy_disabled.astype(bool))),
        ("advance_aperture_delay0",
         (agg.policy == "advance_aperture") & np.isclose(agg.delay_ms, 0)
         & np.isclose(agg.threshold_A, 8) & np.isclose(agg.snr_db, 10)
         & np.isclose(agg.bucket_capacity, 1.5) & (agg.proc_delay_slots == 3)),
        ("current_oracle",
         (agg.policy == "current_oracle") & np.isclose(agg.threshold_A, 8)
         & np.isclose(agg.snr_db, 10)),
    ]
    for name, mask in families:
        sub = agg[mask & np.isclose(agg.deadline_ms, 200)]
        for target in targets:
            hit = sub[(sub.p_timely >= target) & (sub.fa_point_feasible)]
            if hit.empty:
                out.append({"family": name, "deadline_ms": 200, "reliability_target": target,
                            "achieved": False})
                continue
            hit = hit.sort_values(["budget_fraction", "mean_realized_fraction", "target_duration_ms"])
            best = hit.iloc[0]
            # Among minimum budgets, prefer the higher reliability then lower realized cost.
            same_budget = hit[np.isclose(hit.budget_fraction, best.budget_fraction)]
            same_budget = same_budget.sort_values(["p_timely", "mean_realized_fraction"],
                                                   ascending=[False, True])
            best = same_budget.iloc[0]
            out.append({
                "family": name,
                "deadline_ms": 200,
                "reliability_target": target,
                "achieved": True,
                "budget_fraction": float(best.budget_fraction),
                "target_duration_ms": int(best.target_duration_ms),
                "actual_span_ms": float(best.actual_span_ms),
                "delay_ms": float(best.delay_ms),
                "p_timely": float(best.p_timely),
                "wilson_low": float(best.p_timely_wilson_low),
                "wilson_high": float(best.p_timely_wilson_high),
                "n_events": int(best.n_events),
                "timely": int(best.timely),
                "fa_per_min": float(best.fa_per_min),
                "fa_upper95_per_min": float(best.fa_upper95_per_min),
                "mean_realized_fraction": float(best.mean_realized_fraction),
                "wilson_meets_target": bool(best.p_timely_wilson_low >= target),
            })
    return out


def plot_heatmap(agg: pd.DataFrame, policy: str, title: str):
    sub = agg[(agg.policy == policy) & np.isclose(agg.delay_ms, 0)
              & np.isclose(agg.threshold_A, 8) & np.isclose(agg.snr_db, 10)
              & np.isclose(agg.bucket_capacity, 1.5) & (agg.proc_delay_slots == 3)
              & (~agg.busy_disabled.astype(bool))].copy()
    plan = SYMBOL_COUNT_PLAN if policy == "advance" else APERTURE_PLAN
    durations = [d for d, _n, _s in plan]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 6.4), layout="constrained",
                             sharex=True, sharey=True)
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#bdbdbd")
    image = None
    n_events = int(sub["n_events"].max()) if len(sub) else 0
    any_fa = False
    for ax, target in zip(axes.ravel(), durations):
        panel = sub[sub.target_duration_ms == target]
        span = float(panel.actual_span_ms.iloc[0]) if len(panel) else float("nan")
        grid = np.full((len(DEADLINES_MS), len(BUDGETS)), np.nan)
        fa_fail = []
        annot = [["" for _ in BUDGETS] for _ in DEADLINES_MS]
        for i, deadline in enumerate(DEADLINES_MS):
            for j, budget in enumerate(BUDGETS):
                hit = panel[np.isclose(panel.deadline_ms, deadline)
                            & np.isclose(panel.budget_fraction, budget)]
                if hit.empty or not math.isfinite(hit.iloc[0].p_timely):
                    continue
                val = float(hit.iloc[0].p_timely)
                grid[i, j] = val
                annot[i][j] = f"{100 * val:.0f}"
                if not bool(hit.iloc[0].fa_point_feasible):
                    fa_fail.append((i, j))
                    any_fa = True
        image = ax.imshow(grid, vmin=0, vmax=1, cmap=cmap, aspect="auto",
                          interpolation="nearest", origin="upper")
        for i in range(len(DEADLINES_MS)):
            for j in range(len(BUDGETS)):
                if not annot[i][j]:
                    continue
                shade = grid[i, j]
                color = "black" if shade >= 0.72 else "white"
                ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=7, color=color)
        for i, j in fa_fail:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   hatch="///", edgecolor="black", linewidth=0.6))
        fa_flag = ""
        if policy == "advance":
            cont = agg[(agg.policy == "continuous") & (agg.target_duration_ms == target)
                       & np.isclose(agg.budget_fraction, 1.0)
                       & np.isclose(agg.deadline_ms, 200)]
            if len(cont) and float(cont.iloc[0].fa_per_min) > 1.0:
                fa_flag = "\ncontinuous sensing exceeds 1/min"
        ax.set_title(f"{target:g} ms target, {span:g} ms aperture{fa_flag}", fontsize=8)
        ax.set_xticks(range(len(BUDGETS)))
        ax.set_xticklabels(["0.5", "1", "2.5", "5", "10", "20", "50", "100"],
                           fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(len(DEADLINES_MS)))
        ax.set_yticklabels([str(d) for d in DEADLINES_MS], fontsize=8)
    axes.ravel()[-1].axis("off")
    for ax in axes[1, :3]:
        ax.set_xlabel("Sensing budget (%)")
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_ylabel("Deadline (ms)")
    if image is not None:
        fig.colorbar(image, ax=axes, fraction=0.03, pad=0.01,
                     label="Timely detection (proportion of events)")
    fa_note = ("Hatched cells exceed 1 false alarm per idle minute."
               if any_fa else
               "No cell exceeded 1 false alarm per idle minute on the point estimate.")
    fig.suptitle(title + "\n" + fa_note, fontsize=9)
    return fig


def fit_symbol_densities() -> dict:
    """Refit the frozen fitting procedure at each symbol count, train seeds only."""
    base = load_config(ROOT / "configs" / "confirmatory.yaml")
    out = {}
    for _target, n_symbols, spacing in SYMBOL_COUNT_PLAN:
        cfg = deepcopy(base)
        _geometry(cfg, n_symbols, FROZEN_A, 1.5, 3, 10.0, spacing)
        pos, neg = [], []
        for seed in range(1000, 1008):
            world = generate_world(seed, cfg, "useful")
            p, n = collect_density_scores(world, cfg)
            pos.extend(p)
            neg.extend(n)
        out[f"symbol_count:{n_symbols}"] = fit_score_densities(np.asarray(pos), np.asarray(neg))
        print(f"refit L={n_symbols} n1={len(pos)} n0={len(neg)} mu1={out[f'symbol_count:{n_symbols}']['mu1']:.4f}",
              flush=True)
    return out


def fit_snr_densities() -> dict:
    """Refit the score densities at other SNRs on train seeds only."""
    base = load_config(ROOT / "configs" / "confirmatory.yaml")
    out = {}
    for snr in (-10.0, 0.0, 10.0, 20.0, 30.0):
        cfg = deepcopy(base)
        cfg["radio"]["snr_db"] = float(snr)
        pos, neg = [], []
        for seed in range(1000, 1008):
            world = generate_world(seed, cfg, "useful")
            p, n = collect_density_scores(world, cfg)
            pos.extend(p)
            neg.extend(n)
        dens = fit_score_densities(np.asarray(pos), np.asarray(neg))
        out[str(snr)] = dens
    return out


def main():
    overlap = sorted(set(SEEDS) & FORBIDDEN)
    if overlap:
        raise SystemExit(f"development seeds overlap holdouts: {overlap}")
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_config(ROOT / "configs" / "confirmatory.yaml")
    dens = json.loads((ROOT / "deliverables/study-0ba4f0ea665f4eb300d1/frozen_study/assets/densities.json").read_text())
    analytical = {
        "commit": "f51a1e57e8e99f0ac2d6bef77e94e54662295081",
        "seeds": [SEEDS[0], SEEDS[-1]],
        "n_seeds": len(SEEDS),
        "frozen_densities": dens,
        "llr_bound": llr_curve(dens, FROZEN_A),
        "llr_bound_A4": llr_curve(dens, 4.0),
        "isolated_look_admission": [
            {**{k: v for k, v in isolated_look_grants(n, b, spacing).items()
                if k != "denial_reasons"},
             "denial_reasons": isolated_look_grants(n, b, spacing)["denial_reasons"],
             "target_duration_ms": target,
             "geometry": geometry,
             "actual_span_ms": actual_span_ms(n, spacing)}
            for geometry, plan in (("symbol_count", SYMBOL_COUNT_PLAN),
                                   ("aperture", APERTURE_PLAN))
            for target, n, spacing in plan for b in BUDGETS
        ],
        "latency_identity": {
            "slot_ms": 0.5,
            "processing_ms": 1.5,
            "control_plus_lead_ms": 1.0,
            "decision_tick_ms": 2.0,
            "statement": (
                "A look that emits only when it completes cannot alarm earlier than "
                "its aperture span plus the 1.5 ms processing delay."
            ),
        },
    }
    (OUT / "analytical.json").write_text(json.dumps(analytical, indent=2))
    if not (OUT / "refit_densities.json").exists():
        refit = fit_symbol_densities()
        (OUT / "refit_densities.json").write_text(json.dumps(refit, indent=2))

    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_seed, seed): seed for seed in SEEDS}
        done = 0
        for fut in as_completed(futures):
            seed = futures[fut]
            got = fut.result()
            results.append(got)
            done += 1
            print(f"seed {seed} done {done}/{len(SEEDS)} in {got['seconds']:.1f}s",
                  flush=True)
    print(f"pool {time.perf_counter() - t0:.1f}s", flush=True)

    df = pd.DataFrame([row for got in results for row in got["rows"]])
    df.to_csv(OUT / "feasibility_results_by_seed.csv", index=False)
    diag = pd.DataFrame([row for got in results for row in got["diags"]])
    diag.to_csv(OUT / "event_diagnostics.csv", index=False)
    exh = pd.DataFrame([row for got in results for row in got["exhaustive"]])
    exh.to_csv(OUT / "exhaustive_by_seed.csv", index=False)
    gaps = [g for got in results for g in got["gaps_ms"]]
    agg = aggregate(df)
    grants = pd.DataFrame(analytical["isolated_look_admission"]).rename(
        columns={"granted": "isolated_look_granted"})
    agg = agg.merge(
        grants[["geometry", "n_symbols", "spacing_slots", "budget_fraction",
                "isolated_look_granted", "min_samples", "score_possible"]],
        on=["geometry", "n_symbols", "spacing_slots", "budget_fraction"], how="left")
    agg.to_csv(ROOT / "feasibility_results.csv", index=False)
    agg.to_csv(OUT / "feasibility_results.csv", index=False)
    costs = minimum_cost_table(agg)
    summary = {
        "analytical": analytical,
        "minimum_cost": costs,
        "event_gaps_ms": {
            "n_pairs": len(gaps),
            "n_closer_than_refractory_1s": int(sum(g < 1000 for g in gaps)),
            "median_gap_ms": float(np.median(gaps)) if gaps else None,
        },
        "runtime_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    def _write_heatmap(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(path) as pdf:
            fig = plot_heatmap(
                agg, "advance",
                "Onset-gated, 6 ms symbol step, delay 0, A = 8. Cell text is percent of 105 events.")
            pdf.savefig(fig)
            plt.close(fig)
            fig = plot_heatmap(
                agg, "advance_aperture",
                "Twelve symbols across the aperture, onset-gated, delay 0, A = 8. Percent of 105 events.")
            pdf.savefig(fig)
            plt.close(fig)

    _write_heatmap(ROOT / "feasibility_heatmap.pdf")
    _write_heatmap(OUT / "feasibility_heatmap.pdf")
    print(json.dumps(costs, indent=2))


if __name__ == "__main__":
    main()
