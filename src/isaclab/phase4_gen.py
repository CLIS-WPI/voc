"""Phase 4 generator audit: legacy arrival process, versioned modes and the outcome-blind intensity choice.

Generator-only: no detector, scheduler or policy is run here. Everything is computed on `gen_pilot` worlds.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase4 as P4
from .config import rng
from .constants import NS_PER_S
from .events import generate_world

GEN = "generator"
MODES = {"legacy": {}, "no_forced_start": {"robot": {"task_process": "no_forced_start"}}}
LAMBDA_GRID = (0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.050, 0.060, 0.080, 0.100, 0.150, 0.300)
_G: dict[str, Any] = {}


def _cfg(root: Path, extra: dict) -> dict:
    base = {"traffic": {"added_delay_ms": 0.0}}
    merged = {**base, **{k: {**base.get(k, {}), **v} for k, v in extra.items()}}
    return S.arm_config(root, S.Arm("A", "glrt_uniform", False), "TASK_DRIVEN", None, 0.05, merged)


def _init(root: str) -> None:
    _G["root"] = Path(root)
    _G["cfgs"] = {}


def _cfg_cached(key: str, extra: dict) -> dict:
    if key not in _G["cfgs"]:
        _G["cfgs"][key] = _cfg(_G["root"], extra)
    return _G["cfgs"][key]


def _summ(w, warm_ns: int) -> dict[str, Any]:
    ev = sorted(w.events, key=lambda e: e["onset_ns"])
    elig = [e for e in ev if warm_ns <= e["onset_ns"] and e["end_ns"] <= w.duration_ns]
    ext = [m.get("external") for m in w.event_meta]
    gaps = [b["onset_ns"] - a["end_ns"] for a, b in zip(ev, ev[1:])]
    leads = [e["cue_lead_ms"] for e in ev if e.get("cue_lead_ms") is not None]
    return {"seed": int(w.seed), "n_events": len(ev), "n_eligible": len(elig),
            "n_commands": len(w.commands), "n_packets": len(w.packets),
            "n_external": int(sum(1 for x in ext if x)),
            "onset_ms": [e["onset_ns"] / 1e6 for e in elig],
            "min_gap_ms": (min(gaps) / 1e6 if gaps else None),
            "lead_ms": [float(x) for x in leads],
            "censored_pre_warmup": int(sum(1 for e in ev if e["onset_ns"] < warm_ns)),
            "censored_at_end": int(sum(1 for e in ev if e["end_ns"] > w.duration_ns)),
            "exogenous_hash": w.exogenous_hash()}


def _one(task: tuple[int, str, dict]) -> dict[str, Any]:
    seed, key, extra = task
    cfg = _cfg_cached(key, extra)
    w = generate_world(seed, cfg, "useful")
    out = _summ(w, int(cfg["study"]["warmup_s"] * NS_PER_S))
    out["mode"] = key
    return out


def _map(root: Path, tasks: list, workers: int) -> list[dict]:
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=max(1, workers), initializer=_init, initargs=(str(root),)) as pool:
        return pool.map(_one, tasks, chunksize=4)


def _legacy_arrival_trace(root: Path, seed: int) -> dict[str, Any]:
    """Re-run the legacy arrival loop (same stream, same arithmetic) to expose its attempted starts and the duration it
    used to skip ahead, then compare with the duration the motion builder draws afterwards."""
    cfg = _cfg(root, {})
    r = cfg["robot"]
    n = int(cfg["study"]["duration_s"] * NS_PER_S) // int(r["sample_dt_s"] * NS_PER_S)
    dt_ns = int(r["sample_dt_s"] * NS_PER_S)
    g = rng(seed, "task")
    warm = int(cfg["study"]["warmup_s"] * NS_PER_S / dt_ns)
    tcur = warm + int(0.8 * NS_PER_S / dt_ns)
    starts, skip, attempts, eligible_s = [], [], 0, 0.0
    p = 0.30 * dt_ns / NS_PER_S * 2.0
    while tcur < n - int(1.5 * NS_PER_S / dt_ns):
        attempts += 1
        if g.random() < p:
            starts.append(tcur)
            d = int(g.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns)
            skip.append(d)
            tcur += d + int((1.2 + g.exponential(1.2)) * NS_PER_S / dt_ns)
        else:
            tcur += int(0.1 * NS_PER_S / dt_ns)
    # the motion builder's first draw is the next value of the same stream: the duration it will really use for task 0
    d2 = int(g.uniform(r["event_min_s"], r["event_max_s"]) * NS_PER_S / dt_ns) * dt_ns / 1e6
    return {"p_attempt": p, "attempts": attempts, "starts": starts, "skip_dur_ms": [d * dt_ns / 1e6 for d in skip],
            "built_first_dur_ms": d2}


def stage_gen_audit(root: Path, workers: int = 56) -> dict[str, Any]:
    """Legacy event process: actual timestep, attempted and realised start rates, refractory spacing, duration redraw."""
    P4.assert_fresh(root)
    cfg = _cfg(root, {})
    r = cfg["robot"]
    dt_s = float(r["sample_dt_s"])
    seeds = P4.seeds("gen_pilot")
    traces = [_legacy_arrival_trace(root, s) for s in seeds]
    attempts = sum(t["attempts"] for t in traces)
    drawn = sum(len(t["starts"]) for t in traces)
    p = traces[0]["p_attempt"]
    # eligible seconds: observation window start (warm-up + 0.8 s) to 1.5 s before the end, minus busy+refractory time
    window_s = float(cfg["study"]["duration_s"]) - (float(cfg["study"]["warmup_s"]) + 0.8) - 1.5
    legacy = _map(root, [(s, "legacy", {}) for s in seeds], workers)
    # does the skip-ahead duration equal the duration of the motion that is built? (first drawn task per world)
    pairs = [(tr["skip_dur_ms"][0], tr["built_first_dur_ms"]) for tr in traces if tr["starts"]]
    redrawn = float(np.mean([abs(a - b) > 1.0 for a, b in pairs])) if pairs else None
    out = {
        "skip_duration_redrawn_fraction": redrawn, "skip_vs_built_pairs": len(pairs),
        "skip_vs_built_mean_abs_diff_ms": float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None,
        "protocol": P4.PROTOCOL_VERSION, "worlds": len(seeds),
        "sample_dt_s": dt_s, "task_nominal_rate_hz": 0.30,
        "attempt_interval_s": 0.1, "attempt_probability": p,
        "attempted_start_rate_per_eligible_second": p / 0.1,
        "attempts": attempts, "tasks_drawn_by_the_loop": drawn,
        "drawn_per_world": drawn / len(seeds), "worlds_with_a_drawn_task": sum(1 for t in traces if t["starts"]),
        "observation_window_s": window_s,
        "realised_drawn_rate_per_window_second": drawn / (len(seeds) * window_s),
        "forced_start_worlds": sum(1 for t in traces if not t["starts"]),
        "legacy_events_per_world": float(np.mean([x["n_events"] for x in legacy])),
        "legacy_eligible_per_world": float(np.mean([x["n_eligible"] for x in legacy])),
        "legacy_empty_world_fraction": float(np.mean([x["n_events"] == 0 for x in legacy])),
        "legacy_onset_in_3.0_3.5s_fraction": float(np.mean([3000 <= o < 3500 for x in legacy for o in x["onset_ms"]])),
        "refractory_gap_s": "1.2 + Exponential(1.2) after the busy interval",
        "skip_vs_built_duration": "the skip-ahead duration d1 is drawn inside the arrival loop; the motion builder draws a new "
                                  "duration d2 from the same stream after the loop, so d1 != d2 (the redrawn value, not d1, sets the motion).",
        "note": ("The nominal 0.30 s^-1 appears in the code but the Bernoulli probability is rate*dt*2 per 100 ms attempt with "
                 "dt = 1 ms, i.e. 6e-4 per attempt, 0.006 s^-1; the 0.30 is not the realised intensity."),
    }
    P4.csv_out(root / P4.EVID / GEN / "legacy_audit_worlds.csv",
               [{"seed": x["seed"], "n_events": x["n_events"], "n_eligible": x["n_eligible"], "min_gap_ms": x["min_gap_ms"],
                 "n_commands": x["n_commands"], "onset_ms": json.dumps([round(o, 3) for o in x["onset_ms"]])} for x in legacy])
    S._write(root / P4.EVID / GEN / "legacy_audit.json", out)
    return out


def stage_gen_intensity(root: Path, workers: int = 56) -> dict[str, Any]:
    """Outcome-blind choice of the continuous-time intensity: match the legacy aggregate workload (eligible events per
    world), generator-only, on `gen_pilot`. No detector or policy is evaluated."""
    P4.assert_fresh(root)
    out_path = root / P4.EVID / GEN / "intensity_choice.json"
    if out_path.exists():
        raise SystemExit("the intensity is already chosen and locked")
    seeds = P4.seeds("gen_pilot")
    tasks = [(s, "legacy", {}) for s in seeds] + [(s, "no_forced_start", MODES["no_forced_start"]) for s in seeds]
    for lam in LAMBDA_GRID:
        ex = {"robot": {"task_process": "continuous_time", "task_rate_hz": lam}}
        tasks += [(s, f"cont_{lam}", ex) for s in seeds]
    rows = _map(root, tasks, workers)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["mode"], []).append(r)
    summ = []
    for k, v in by.items():
        summ.append({"mode": k, "worlds": len(v), "events_per_world": float(np.mean([x["n_events"] for x in v])),
                     "eligible_per_world": float(np.mean([x["n_eligible"] for x in v])),
                     "empty_world_fraction": float(np.mean([x["n_eligible"] == 0 for x in v])),
                     "commands_per_world": float(np.mean([x["n_commands"] for x in v])),
                     "external_per_world": float(np.mean([x["n_external"] for x in v])),
                     "onset_3.0_3.5s_fraction": float(np.mean([3000 <= o < 3500 for x in v for o in x["onset_ms"]]))
                     if any(x["onset_ms"] for x in v) else None,
                     "min_gap_ms_min": min([x["min_gap_ms"] for x in v if x["min_gap_ms"] is not None], default=None)})
    P4.csv_out(root / P4.EVID / GEN / "intensity_scan.csv", summ)
    target = next(s for s in summ if s["mode"] == "legacy")["eligible_per_world"]
    cont = [s for s in summ if s["mode"].startswith("cont_") and s["mode"] != "cont_0.3"]
    best = min(cont, key=lambda s: (round(abs(s["eligible_per_world"] - target), 6), float(s["mode"][5:])))
    lam = float(best["mode"][5:])
    out = {"protocol": P4.PROTOCOL_VERSION, "rule": ("choose the continuous-time intensity (per eligible second) from the declared grid that "
                                                    "minimises |eligible events per world - legacy eligible events per world| on the "
                                                    "generator-only pilot; ties to the smaller intensity; no detector or policy outcome is used"),
           "grid": list(LAMBDA_GRID), "legacy_eligible_per_world": target, "chosen_task_rate_hz": lam,
           "chosen_eligible_per_world": best["eligible_per_world"], "chosen_empty_world_fraction": best["empty_world_fraction"],
           "documented_design_target_hz": 0.30,
           "design_target_note": ("0.30 s^-1 is the rate written in the legacy code but never realised (0.006 s^-1 attempted). "
                                  "Adopting it would multiply the workload several fold and change cue spacing and cooldown contention; "
                                  "it is reported as a generator-only reference row (cont_0.3) and not used as the primary."),
           "worlds": len(seeds), "scan": summ}
    S._write(out_path, out)
    return {k: out[k] for k in ("legacy_eligible_per_world", "chosen_task_rate_hz", "chosen_eligible_per_world", "chosen_empty_world_fraction")}


def chosen_rate(root: Path) -> float:
    return float(json.loads((root / P4.EVID / GEN / "intensity_choice.json").read_text())["chosen_task_rate_hz"])


def continuous_extra(root: Path) -> dict:
    return {"robot": {"task_process": "continuous_time", "task_rate_hz": chosen_rate(root)}}


def stage_gen_modes(root: Path, workers: int = 56) -> dict[str, Any]:
    """Legacy, no-forced-start and chosen continuous-time worlds on the same `gen_pilot` seeds: counts, onset timing,
    phases, spacing and lead. Source tables for the generator-timing figure."""
    seeds = P4.seeds("gen_pilot")
    modes = {"legacy": {}, "no_forced_start": MODES["no_forced_start"], "continuous_time": continuous_extra(root)}
    rows = _map(root, [(s, k, ex) for k, ex in modes.items() for s in seeds], workers)
    out, onsets, sumr = {}, [], []
    for k in modes:
        v = [r for r in rows if r["mode"] == k]
        on = np.array([o for x in v for o in x["onset_ms"]])
        leads = np.array([l for x in v for l in x["lead_ms"]])
        sumr.append({"mode": k, "worlds": len(v), "eligible_events": int(on.size),
                     "eligible_per_world": float(on.size / len(v)), "empty_world_fraction": float(np.mean([x["n_eligible"] == 0 for x in v])),
                     "events_with_command": int(leads.size), "lead_ms_median": float(np.median(leads)) if leads.size else None,
                     "lead_ms_q05": float(np.quantile(leads, 0.05)) if leads.size else None,
                     "lead_ms_q95": float(np.quantile(leads, 0.95)) if leads.size else None,
                     "onset_ms_median": float(np.median(on)) if on.size else None,
                     "onset_3.0_3.5s_fraction": float(np.mean((on >= 3000) & (on < 3500))) if on.size else None,
                     "onset_phase_100ms_chi2_p": _phase_p(on, 100.0), "onset_phase_10ms_chi2_p": _phase_p(on, 10.0),
                     "min_gap_ms": min([x["min_gap_ms"] for x in v if x["min_gap_ms"] is not None], default=None),
                     "censored_pre_warmup": int(sum(x["censored_pre_warmup"] for x in v)),
                     "censored_at_end": int(sum(x["censored_at_end"] for x in v))})
        h, edges = np.histogram(on, bins=np.arange(0, 40001, 500))
        onsets += [{"mode": k, "bin_start_ms": int(a), "events": int(c), "per_world": float(c / len(v))} for a, c in zip(edges[:-1], h)]
        out[k] = {"eligible_per_world": sumr[-1]["eligible_per_world"]}
    P4.csv_out(root / P4.EVID / GEN / "mode_summary.csv", sumr)
    P4.csv_out(root / P4.EVID / GEN / "onset_histogram.csv", onsets)
    return out


def _phase_p(onset_ms: np.ndarray, period_ms: float) -> float | None:
    """Chi-square p-value that onset phase modulo `period_ms` is uniform (10 equal phase bins)."""
    if onset_ms.size < 30:
        return None
    from scipy import stats
    # onsets are integer milliseconds: bin the phase with integer arithmetic (no floating-point bin edges)
    per = int(period_ms)
    b = (np.mod(np.rint(onset_ms).astype(np.int64), per) * 10) // per
    c = np.bincount(b, minlength=10)
    return float(stats.chisquare(c).pvalue)
