"""Bounded development comparison: sensing-only versus communication-assisted GLRT.

Everything here is development evidence. The detector kernel is `isaclab.glrt`,
the engine and scheduler are the production ones, and the only thing a cue may
change is *when* a look is placed. Stages, in order, each frozen before the next:

1. calibration worlds: fit one threshold per calibration group (geometry, usable
   count, maximum gap) so the Garwood 95 % upper bound on false alarms per idle
   minute is at most 1;
2. cue-validation worlds: choose the cue placement (reserve to the horizon, or
   start at once) and nothing else, with the thresholds from stage 1;
3. freeze: write the calibration map and the placement choice to disk;
4. evaluation worlds: run every arm on identical worlds, never touching a threshold.

Raw per-world records go to a run directory keyed by the source-tree hash under
`artifacts/`; reduced tables, figures and the frozen map go to `evidence/`.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import load_config
from .engine import forecast_series, run_episode
from .events import generate_world
from .experiment import fit_assets
from .metrics import poisson_upper_rate, score_episode
from .radio import path_length

EVIDENCE_REL = Path("evidence/integration-20261212")
RAW_REL = Path("artifacts/integration-20261212")
FA_TARGET_PER_MIN = 1.0
CONFIG_REL = Path("configs/confirmatory.yaml")

SEED_PLAN: dict[str, Any] = {
    "excluded": {
        "historical_train": [1000, 1029],
        "historical_validation": [2000, 2009],
        "historical_pilot": [3000, 3009],
        "prior_audit": [4000, 4119],
        "detector_audit_calibration": [4200, 4239],
        "detector_audit_evaluation": [4300, 4419],
        "historical_test": [5000, 5029],
        "sensitivity": [7000, 7002],
        "stress": [9000, 9002],
        "reserved_confirmatory": [10000, 11499],
        "recovery_development": [20000, 20149],
        "integration_wip_calibration": [21000, 21029],
        "integration_wip_evaluation": [22000, 22139],
        # Run 1 of the rewritten study was stopped during evaluation after the validation
        # cohort showed fixed-phase aliasing. No evaluation output was read; the range is
        # retired anyway so the final evaluation cohort is unambiguously unseen.
        "integration_run1_evaluation_unread": [24000, 24199],
    },
    "forecast_train": [21200, 21219],
    "forecast_validation": [21220, 21229],
    "smoke": [21980, 21982],
    "pilot_calibration": [21900, 21929],
    "pilot_validation": [21930, 21939],
    "pilot_evaluation": [21940, 21959],
    "pilot_controls": [21960, 21969],
    "detector_calibration": [23000, 23059],
    "cue_validation": [23100, 23239],
    "stationary_control": [23300, 23339],
    "robustness": [23400, 23439],
    "development_evaluation": [24200, 24399],
}
FRESH = ("forecast_train", "forecast_validation", "smoke", "pilot_calibration",
         "pilot_validation", "pilot_evaluation", "pilot_controls", "detector_calibration",
         "cue_validation", "stationary_control", "robustness", "development_evaluation")


def seeds_of(name: str) -> list[int]:
    a, b = SEED_PLAN[name]
    return list(range(int(a), int(b) + 1))


def assert_disjoint(root: Path | None = None) -> None:
    """Fresh ranges must be disjoint from each other, the excluded ranges and
    every seed list written in any committed config."""
    owner: dict[int, str] = {}
    for name, (a, b) in SEED_PLAN["excluded"].items():
        for s in range(int(a), int(b) + 1):
            owner[s] = "excluded:" + name
    for name in FRESH:
        for s in seeds_of(name):
            if s in owner and not (owner[s].startswith("fresh:forecast") and name.startswith("forecast")):
                raise RuntimeError(f"seed {s} in {name} collides with {owner[s]}")
            owner[s] = "fresh:" + name
    if root is not None:
        import yaml
        for path in sorted((Path(root) / "configs").glob("*.yaml")):
            text = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            plan = text.get("plan", {}) if isinstance(text, dict) else {}
            for key, val in plan.items():
                if key.endswith("seeds") and isinstance(val, list):
                    for s in val:
                        if isinstance(s, int) and owner.get(s, "").startswith("fresh:"):
                            raise RuntimeError(f"seed {s} in {path.name}:{key} collides with {owner[s]}")


# --------------------------------------------------------------------------- arms

@dataclass(frozen=True)
class Arm:
    id: str
    policy: str                 # glrt_uniform | glrt_endpoint | glrt_oracle_diagnostic
    comms: bool
    sham: bool = False
    n: int = 6
    gap_ms: float = 180.0
    placement: str = "horizon"
    cooldown_ms: float = 250.0
    role: str = "core"
    horizon_ms: float | None = None      # cue-placement horizon override (None: traffic forecast horizon)
    offset_ms: float | None = None       # true-lead diagnostic only: look start = true onset + offset
    age_correction: str | None = None    # Phase 4: None | "queue" | "shuffled" (see policies.GlrtGeometryPolicy)
    age_stream_ms: tuple | None = None   # Phase 4: pre-generated tuning ages for the shuffled control

    @property
    def geometry(self) -> str:
        return "endpoint" if self.policy == "glrt_endpoint" else "uniform"

    @property
    def group(self) -> str:
        return f"{self.geometry}_n{self.n}_g{int(self.gap_ms)}"


CURVE_GAPS = (0, 60, 100, 140, 250, 360)


PLACEMENTS = ("horizon", "immediate")
COOLDOWNS_MS = (0.0, 100.0, 250.0)


def cue_variants() -> list[Arm]:
    """Assisted candidates compared on the validation cohort (placement x cue cooldown)."""
    return [Arm(f"B_{p[0]}{int(c)}", "glrt_uniform", True, placement=p, cooldown_ms=c,
                role="variant") for p in PLACEMENTS for c in COOLDOWNS_MS]


def sensing_candidates() -> list[Arm]:
    """Sensing-only candidates: A is the 180 ms rule; P<g> sweep the maximum gap."""
    out = [Arm("A", "glrt_uniform", False)]
    out += [Arm(f"P{g}", "glrt_uniform", False, gap_ms=float(g), role="curve") for g in CURVE_GAPS]
    return out


def make_arms(placement: str, cooldown_ms: float, full: bool = True,
              sensing_id: str | None = None) -> list[Arm]:
    kw = {"placement": placement, "cooldown_ms": cooldown_ms}
    core = [
        Arm("A", "glrt_uniform", False),
        Arm("B", "glrt_uniform", True, **kw),
        Arm("C", "glrt_endpoint", False),
        Arm("D", "glrt_endpoint", True, **kw),
        Arm("S", "glrt_endpoint", True, sham=True, role="sham", **kw),
    ]
    if not full:
        extra = [a for a in sensing_candidates() if a.id == sensing_id and a.id != "A"]
        return core + extra
    lower = [
        Arm("A4", "glrt_uniform", False, n=4, role="lower_n"),
        Arm("B4", "glrt_uniform", True, n=4, role="lower_n", **kw),
        Arm("C4", "glrt_endpoint", False, n=4, role="lower_n"),
        Arm("D4", "glrt_endpoint", True, n=4, role="lower_n", **kw),
    ]
    curve: list[Arm] = []
    for g in CURVE_GAPS:
        curve.append(Arm(f"P{g}", "glrt_uniform", False, gap_ms=float(g), role="curve"))
        curve.append(Arm(f"Q{g}", "glrt_uniform", True, gap_ms=float(g), role="curve", **kw))
    diag = [Arm("O", "glrt_oracle_diagnostic", False, role="diagnostic")]
    return core + lower + curve + diag


def arm_config(root: Path, arm: Arm, mode: str, threshold: float | None, budget: float,
               extra: dict | None = None) -> dict[str, Any]:
    over: dict[str, Any] = {
        "study": {"mode": "development", "simulation_mode": mode},
        "detector": {
            "kind": "glrt", "statistic": "nlp", "threshold": threshold, "samples": arm.n,
            "aperture_slots": 132, "min_samples": 4, "sham": arm.sham,
            "cue_placement": arm.placement, "cue_cooldown_ms": float(arm.cooldown_ms),
            "fmax_hz": 40.0, "bank_cap": 16,
        },
        "scheduler": {"max_gap_ms": float(arm.gap_ms), "strict_order": True,
                      "budget_fraction": float(budget)},
    }
    if arm.horizon_ms is not None:
        over["detector"]["cue_horizon_ms"] = float(arm.horizon_ms)
    if arm.offset_ms is not None:
        over["detector"]["true_lead_offset_ms"] = float(arm.offset_ms)
    if arm.age_correction is not None:
        over["detector"]["age_correction"] = str(arm.age_correction)
    if arm.age_stream_ms is not None:
        over["detector"]["age_stream_ms"] = [float(x) for x in arm.age_stream_ms]
    for key, val in (extra or {}).items():
        over.setdefault(key, {}).update(val)
    return load_config(Path(root) / CONFIG_REL, overrides=over)


# ------------------------------------------------------------------- one world

_STATE: dict[str, Any] = {}


def _init_worker(state: dict[str, Any]) -> None:
    _STATE.update(state)


def _event_rows(world, cfg) -> list[dict[str, Any]]:
    rf = cfg["radio"]
    tx, rx = np.asarray(rf["tx_position_m"], float), np.asarray(rf["rx_position_m"], float)
    rows = []
    warm = int(cfg["study"]["warmup_s"] * 1e9)
    # Same eligibility filter as score_episode, so indices line up with its classes.
    for e in (e for e in world.events
              if warm <= e["onset_ns"] and e["end_ns"] <= world.duration_ns):
        on = int(e["onset_ns"])
        t1 = on + 66_000_000
        p0 = path_length(world.position_at_ns(on), tx, rx)
        p1 = path_length(world.position_at_ns(t1), tx, rx)
        lam = 299_792_458.0 / float(rf["fc_hz"])
        rows.append({"onset_ns": on, "end_ns": int(e["end_ns"]),
                     "doppler_hz_66ms": float(-(p1 - p0) / 0.066 / lam)})
    return rows


def _execute(task: dict[str, Any]) -> dict[str, Any]:
    st = _STATE
    root, mode, budget = Path(st["root"]), st["mode"], float(task["budget"])
    extra = task.get("extra")
    arms: list[Arm] = task["arms"]
    probe = arm_config(root, arms[0], mode, None, budget, extra)
    world = generate_world(int(task["seed"]), probe, "useful")
    packed: dict[str, Any] = {}
    # The forecast depends only on the world's packets and the model, so it is computed once
    # per world and shared by every arm (identical to computing it per arm, five times faster).
    forecast = (forecast_series(world, st["model"], probe)
                if st["model"] is not None else None)
    for arm in arms:
        th = task["thresholds"].get(arm.id, task["thresholds"].get(arm.group))
        cfg = arm_config(root, arm, mode, th, budget, extra)
        res = run_episode(world, cfg, arm.policy, densities=None, model=st["model"],
                          comms_enabled=arm.comms, seed=int(task["seed"]),
                          budget_fraction=budget, forecast=forecast)
        sc = score_episode(world, res.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"], matched_exposure=True)
        d = res.diagnostics
        packed[arm.id] = {
            "classifications": sc.classifications,
            "score": sc.to_dict(), "latency_ms": [float(x) for x in sc.latency_ms],
            "alarms_ns": [int(a) for a in res.alarms_ns],
            "looks": [[int(r["time_ns"]), None if r["z"] is None else round(float(r["z"]), 6),
                       int(r["n_samples"]), str(r.get("score_reason", ""))]
                      for r in res.detector_updates],
            "scheduler": res.scheduler,
            "placements": d.get("placement_log", []),
            "cue_log": d.get("cue_log", []),
            "queue_stats": d.get("queue_stats"), "policy_counters": d.get("policy_counters", {}),
            "look_ledger": d.get("look_ledger", []),
            "counters": {k: d.get(k) for k in (
                "n_look_requests", "n_detector_attempted", "n_detector_invalid",
                "n_detector_scored", "n_detector_threshold_tested",
                "n_refractory_suppressed", "n_infeasible_proposals", "n_unfinished_looks")},
        }
    from . import lead_audit as LA
    warm_ns = int(probe["study"]["warmup_s"] * 1e9)
    return {"seed": int(task["seed"]), "events": _event_rows(world, probe),
            "cue_rows": LA.world_cue_rows(world, warm_ns),
            "false_bursts": LA.false_burst_ready(world), "bursts": LA.world_bursts(world),
            "duration_ns": int(world.duration_ns),
            "warmup_ns": int(probe["study"]["warmup_s"] * 1e9),
            "deadline_ns": int(probe["scheduler"]["deadline_ms"] * 1e6),
            "n_world_events": len(world.events),
            "exogenous_hash": world.exogenous_hash(), "physical_hash": world.physical_hash(), "arms": packed,
            "excluded_events": next(iter(packed.values()))["score"]["excluded_events"]}


def _atomic_gz(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, default=str)
    tmp.replace(path)


def _read_gz(path: Path) -> dict[str, Any] | None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, EOFError, ValueError):
        return None  # an interrupted write is recomputed, never trusted


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def run_cohort(seeds: list[int], arms: list[Arm], thresholds: dict[str, float | None],
               out_dir: Path, workers: int, budget: float, state: dict[str, Any],
               extra: dict | None = None) -> list[dict[str, Any]]:
    """Run `arms` on `seeds`; resume from complete per-world files only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    have: dict[int, dict] = {}
    want = {a.id for a in arms}
    for s in seeds:
        row = _read_gz(out_dir / f"seed_{s}.json.gz")
        if row is not None and want <= set(row["arms"]) and row.get("thresholds") == thresholds:
            have[s] = row
    pending = [s for s in seeds if s not in have]
    tasks = [{"seed": s, "arms": arms, "thresholds": thresholds, "budget": budget,
              "extra": extra} for s in pending]

    def finish(row: dict[str, Any]) -> None:
        row["thresholds"] = thresholds
        _atomic_gz(out_dir / f"seed_{row['seed']}.json.gz", row)
        have[row["seed"]] = row

    if tasks:
        if workers <= 1:
            _init_worker(state)
            for t in tasks:
                finish(_execute(t))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(state,)) as pool:
                for row in pool.map(_execute, tasks, chunksize=1):
                    finish(row)
    return [have[s] for s in seeds]


# ----------------------------------------------------------------- calibration

def _alarm_times(looks: list, threshold: float, refractory_ns: int = 1_000_000_000) -> list[int]:
    out: list[int] = []
    reset = 0
    for t_ns, z, *_ in looks:
        if z is None or t_ns < reset:
            continue
        if float(z) >= threshold:
            out.append(int(t_ns))
            reset = t_ns + refractory_ns
    return out


def fit_threshold(rows: list[dict], arm_id: str, worlds: dict[int, Any], deadline_ms: float,
                  warmup_s: float, target: float = FA_TARGET_PER_MIN) -> dict[str, Any]:
    """Smallest threshold whose calibration 95 % upper bound is <= 1 per idle minute."""
    looks_by_seed = {int(r["seed"]): r["arms"][arm_id]["looks"] for r in rows}
    z_all = np.asarray([z for looks in looks_by_seed.values() for _, z, *_ in looks
                        if z is not None], dtype=float)
    if z_all.size == 0:
        return {"threshold": None, "reason": "no_scored_looks"}
    cand = np.unique(np.quantile(z_all, np.linspace(0.90, 1.0, 600)))
    last = None
    for th in cand:
        fa = 0
        idle = 0.0
        for seed, looks in looks_by_seed.items():
            sc = score_episode(worlds[seed], _alarm_times(looks, float(th)), deadline_ms,
                               warmup_s, matched_exposure=True)
            fa += sc.false_alarms
            idle += sc.idle_s
        ub = poisson_upper_rate(fa, idle / 60.0) if idle > 0 else float("inf")
        last = {"threshold": float(th), "false_alarms": int(fa), "idle_s": float(idle),
                "fa_per_min": fa / (idle / 60.0), "fa_upper95_per_min": float(ub)}
        if ub <= target:
            last["reason"] = "calibration_upper95_at_most_1_per_min"
            return last
    return {"threshold": None, "reason": "no_candidate_meets_the_bound", "highest": last}


def coverage(rows: list[dict], arm_id: str) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    by_n: dict[int, int] = {}
    for r in rows:
        for _, z, n, why in r["arms"][arm_id]["looks"]:
            reasons[why] = reasons.get(why, 0) + 1
            if z is not None:
                by_n[int(n)] = by_n.get(int(n), 0) + 1
    total = sum(reasons.values())
    scored = reasons.get("ok", 0)
    return {"looks": total, "scored": scored, "abstained": total - scored,
            "scored_fraction": scored / total if total else None,
            "abstain_reasons": {k: v for k, v in reasons.items() if k != "ok"},
            "scored_by_usable_samples": {str(k): by_n[k] for k in sorted(by_n)}}


def fa_by_stratum(rows: list[dict], arm_id: str, worlds: dict[int, Any], threshold: float,
                  deadline_ms: float, warmup_s: float) -> dict[str, Any]:
    """Alarms credited to the usable-sample count of the look that fired."""
    counts: dict[int, int] = {}
    tested: dict[int, int] = {}
    for r in rows:
        seed = int(r["seed"])
        looks = r["arms"][arm_id]["looks"]
        for _, z, n, _w in looks:
            if z is not None:
                tested[int(n)] = tested.get(int(n), 0) + 1
        alarm_ns = _alarm_times(looks, threshold)
        sc = score_episode(worlds[seed], alarm_ns, deadline_ms, warmup_s, matched_exposure=True)
        false_ns = {c["alarm_ns"] for c in sc.classifications if c["class"] in ("false", "early")}
        by_t = {int(t): int(n) for t, z, n, _w in looks if z is not None}
        for a in false_ns:
            n = by_t.get(int(a))
            if n is not None:
                counts[n] = counts.get(n, 0) + 1
    return {"false_alarms_by_usable_samples": {str(k): counts[k] for k in sorted(counts)},
            "scored_looks_by_usable_samples": {str(k): tested[k] for k in sorted(tested)}}


def calibrate(rows: list[dict], arms: list[Arm], probe_cfg: dict, seeds: list[int],
              root: Path, mode: str) -> dict[str, Any]:
    worlds = {s: generate_world(s, probe_cfg, "useful") for s in seeds}
    dl, wu = probe_cfg["scheduler"]["deadline_ms"], probe_cfg["study"]["warmup_s"]
    per_arm = {a.id: fit_threshold(rows, a.id, worlds, dl, wu) for a in arms}
    groups: dict[str, list[str]] = {}
    for a in arms:
        groups.setdefault(a.group, []).append(a.id)
    out_groups = {}
    for g, ids in groups.items():
        vals = [per_arm[i]["threshold"] for i in ids if per_arm[i].get("threshold") is not None]
        shared = float(max(vals)) if len(vals) == len(ids) else None
        out_groups[g] = {"arms": ids, "threshold": shared}
    cov = {a.id: coverage(rows, a.id) for a in arms}
    strata = {}
    for a in arms:
        th = out_groups[a.group]["threshold"]
        if th is not None:
            strata[a.id] = fa_by_stratum(rows, a.id, worlds, th, dl, wu)
    return {"per_arm": per_arm, "groups": out_groups, "coverage": cov, "strata": strata,
            "thresholds": {g: v["threshold"] for g, v in out_groups.items()}}


def aliasing_diagnostic(rows: list[dict], arm_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Is event-onset phase concentrated relative to a periodic look cadence?

    For each arm, the phase of every eligible onset relative to that world's first look
    decision, modulo the world's median look spacing. A uniform phase has resultant length
    near 1/sqrt(n); a large value means the cadence is aliased with the event process and
    the arm's timely fraction reflects alignment rather than sampling effort.
    """
    out = []
    for a in arm_ids:
        rel: list[float] = []
        periods: list[float] = []
        covered = n_ev = 0
        for r in rows:
            led = r["arms"][a]["look_ledger"]
            d = [L["decision_ns"] for L in led]
            if len(d) < 3:
                continue
            period = float(np.median(np.diff(d)))
            if period <= 0:
                continue
            periods.append(period)
            for e in r["events"]:
                rel.append(((e["onset_ns"] - d[0]) % period) / period)
        n = len(rel)
        if n == 0:
            continue
        resultant = float(abs(np.mean(np.exp(2j * np.pi * np.asarray(rel)))))
        out.append({"arm": a, "median_period_ms": float(np.median(periods) / 1e6), "events": n,
                    "onset_phase_resultant": resultant,
                    "resultant_if_uniform": 1.0 / math.sqrt(n),
                    "rayleigh_p_approx": float(math.exp(-n * resultant ** 2)),
                    "phase_histogram_5bins": np.histogram(rel, bins=5, range=(0, 1))[0].tolist()})
    return out


def choose_design(rows: list[dict], thresholds: dict[str, float | None],
                  cost_tolerance_pp: float = 0.1) -> dict[str, Any]:
    """Pick the cue design and the sensing-only baseline on the validation cohort.

    Assisted: among the placement x cooldown variants whose realized slot cost exceeds
    sensing-only A by at most `cost_tolerance_pp`, the largest timely count wins; ties go
    to the cheaper variant, then to list order. Sensing-only: the P/A candidate with the
    largest timely count; ties go to the cheaper one. Both use a calibrated threshold.
    """
    ids = [k for k in rows[0]["arms"]]

    def tot(a: str, key: str) -> float:
        return float(sum(r["arms"][a]["score"][key] for r in rows))

    def cost(a: str) -> float:
        return float(np.mean([r["arms"][a]["scheduler"]["realized_fraction"] for r in rows]))

    stats: dict[str, Any] = {}
    for a in ids:
        fa, idle = int(tot(a, "false_alarms")), tot(a, "idle_s")
        stats[a] = {"timely": int(tot(a, "timely")), "eligible": int(tot(a, "n_eligible")),
                    "false_alarms": fa, "idle_s": idle,
                    "fa_upper95_per_min": poisson_upper_rate(fa, idle / 60.0),
                    "used_slot_pct": 100 * cost(a), "threshold": thresholds.get(a)}
    base_cost = stats["A"]["used_slot_pct"]
    assisted = [a for a in ids if a.startswith("B_") and thresholds.get(a) is not None]
    within = [a for a in assisted if stats[a]["used_slot_pct"] - base_cost <= cost_tolerance_pp + 1e-12]
    order = {a: i for i, a in enumerate(ids)}
    note = ""
    if within:
        best = max(within, key=lambda a: (stats[a]["timely"], -stats[a]["used_slot_pct"], -order[a]))
    else:
        best = "B_h250" if "B_h250" in ids else assisted[0]
        note = "no variant within the cost tolerance; the historical default is kept"
    sens = [a for a in ids if (a == "A" or a.startswith("P")) and thresholds.get(a) is not None]
    best_s = max(sens, key=lambda a: (stats[a]["timely"], -stats[a]["used_slot_pct"], -order[a]))
    arm = next(v for v in cue_variants() if v.id == best)
    return {"assisted_variant": best, "placement": arm.placement, "cooldown_ms": arm.cooldown_ms,
            "sensing_only_selected": best_s, "stats": stats, "cost_tolerance_pp": cost_tolerance_pp,
            "note": note,
            "rule": ("assisted: most timely events among variants within the cost tolerance of A; "
                     "sensing-only: most timely events among calibrated candidates; ties to the cheaper")}


# ------------------------------------------------------------------- reduction

def _bootstrap_idx(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def fail_matrix(worlds: list[dict], arm: str) -> tuple[np.ndarray, np.ndarray]:
    elig = np.asarray([w[f"{arm}_eligible"] for w in worlds], dtype=float)
    tim = np.asarray([w[f"{arm}_timely"] for w in worlds], dtype=float)
    return elig, tim


def contrast(worlds: list[dict], left: str, right: str, idx: np.ndarray) -> dict[str, Any]:
    el, tl = fail_matrix(worlds, left)
    er, tr = fail_matrix(worlds, right)
    def diff(ix):
        dl = el[ix].sum(axis=-1)
        dr = er[ix].sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_l = 1.0 - tl[ix].sum(axis=-1) / dl
            f_r = 1.0 - tr[ix].sum(axis=-1) / dr
        return 100.0 * (f_l - f_r)
    point = float(diff(np.arange(len(worlds))))
    boots = diff(idx)
    ok = np.isfinite(boots)
    b = boots[ok]
    return {"contrast": f"{left}-{right}", "difference_pp": point,
            "bootstrap_mean_pp": float(b.mean()) if b.size else None,
            "ci95_pp": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))] if b.size else None,
            "n_boot": int(b.size), "empty_resamples": int((~ok).sum())}


def interaction(worlds: list[dict], idx: np.ndarray, pairs=(("B", "A"), ("D", "C"))) -> dict[str, Any]:
    def one(ix):
        vals = []
        for l, r in pairs:
            el, tl = fail_matrix(worlds, l)
            er, tr = fail_matrix(worlds, r)
            with np.errstate(divide="ignore", invalid="ignore"):
                vals.append((1 - tl[ix].sum(-1) / el[ix].sum(-1)) - (1 - tr[ix].sum(-1) / er[ix].sum(-1)))
        return 100.0 * (vals[1] - vals[0])
    point = float(one(np.arange(len(worlds))))
    boots = one(idx)
    b = boots[np.isfinite(boots)]
    return {"contrast": "(D-C)-(B-A)", "difference_pp": point,
            "ci95_pp": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))] if b.size else None,
            "n_boot": int(b.size)}


def world_table(rows: list[dict], arm_ids: Iterable[str]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        rec: dict[str, Any] = {"seed": r["seed"], "n_events": len(r["events"])}
        for a in arm_ids:
            if a not in r["arms"]:
                continue
            p = r["arms"][a]
            sc = p["score"]
            rec.update({
                f"{a}_eligible": sc["n_eligible"], f"{a}_timely": sc["timely"],
                f"{a}_late": sc["late"], f"{a}_missed": sc["missed"],
                f"{a}_early": sc["early"], f"{a}_false_alarms": sc["false_alarms"],
                f"{a}_idle_s": sc["idle_s"],
                f"{a}_used_slot_fraction": p["scheduler"]["realized_fraction"],
                f"{a}_granted_slot_fraction": p["scheduler"]["granted_fraction"],
                f"{a}_reserved_unused": p["scheduler"]["reserved_unused"],
            })
        out.append(rec)
    return out


def arm_summary(rows: list[dict], arms: list[Arm]) -> list[dict[str, Any]]:
    out = []
    for arm in arms:
        a = arm.id
        sc = [r["arms"][a]["score"] for r in rows]
        sch = [r["arms"][a]["scheduler"] for r in rows]
        cnt = [r["arms"][a]["counters"] for r in rows]
        elig = sum(s["n_eligible"] for s in sc)
        tim = sum(s["timely"] for s in sc)
        fa = sum(s["false_alarms"] for s in sc)
        idle = sum(s["idle_s"] for s in sc)
        lat = [x for r in rows for x in r["arms"][a]["latency_ms"]]
        n_att = sum(int(c["n_detector_attempted"] or 0) for c in cnt)
        n_sco = sum(int(c["n_detector_scored"] or 0) for c in cnt)
        out.append({
            "arm": a, "role": arm.role, "policy": arm.policy, "comms": arm.comms,
            "sham": arm.sham, "samples_requested": arm.n, "max_gap_ms": arm.gap_ms,
            "placement": arm.placement if arm.comms else "",
            "worlds": len(rows), "eligible": elig, "timely": tim,
            "late": sum(s["late"] for s in sc), "missed": sum(s["missed"] for s in sc),
            "failure": (1 - tim / elig) if elig else None,
            "early_alarms": sum(s["early"] for s in sc),
            "duplicate_alarms": sum(s["duplicate"] for s in sc),
            "false_alarms": fa, "idle_s": idle,
            "fa_per_idle_min": fa / (idle / 60) if idle else None,
            "fa_upper95_per_idle_min": poisson_upper_rate(fa, idle / 60) if idle else None,
            "latency_ms_median": float(np.median(lat)) if lat else None,
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
            "used_slot_fraction_mean": float(np.mean([s["realized_fraction"] for s in sch])),
            "granted_slot_fraction_mean": float(np.mean([s["granted_fraction"] for s in sch])),
            "reserved_unused_slots": sum(s["reserved_unused"] for s in sch),
            "looks_attempted": n_att, "looks_scored": n_sco,
            "looks_abstained": n_att - n_sco,
            "alarms": sum(len(r["arms"][a]["alarms_ns"]) for r in rows),
            "refractory_suppressed": sum(int(c["n_refractory_suppressed"] or 0) for c in cnt),
            "infeasible_proposals": sum(int(c["n_infeasible_proposals"] or 0) for c in cnt),
            "unfinished_looks": sum(int(c["n_unfinished_looks"] or 0) for c in cnt),
            "excluded_events": sum(s["excluded_events"] for s in sc),
        })
    return out


def world_cluster_fa_upper(rows: list[dict], arm: str, b: int = 4000, seed: int = 1) -> dict[str, Any]:
    fa = np.asarray([r["arms"][arm]["score"]["false_alarms"] for r in rows], dtype=float)
    idle = np.asarray([r["arms"][arm]["score"]["idle_s"] for r in rows], dtype=float)
    idx = _bootstrap_idx(len(rows), b, seed)
    rate = fa[idx].sum(1) / (idle[idx].sum(1) / 60.0)
    return {"cluster_bootstrap_upper95_per_min": float(np.quantile(rate, 0.95)),
            "poisson_upper95_per_min": poisson_upper_rate(int(fa.sum()), idle.sum() / 60.0)}


def event_table(rows: list[dict], arm_ids: Iterable[str]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        for a in arm_ids:
            if a not in r["arms"]:
                continue
            status = {i: "missed" for i in range(len(r["events"]))}
            alarm_at: dict[int, int] = {}
            for c in r["arms"][a]["classifications"]:
                if c.get("class") in ("timely", "late") and "event" in c:
                    status[int(c["event"])] = c["class"]
                    alarm_at[int(c["event"])] = int(c["alarm_ns"])
            for i, ev in enumerate(r["events"]):
                out.append({"seed": r["seed"], "arm": a, "event_index": i,
                            "onset_ns": ev["onset_ns"], "end_ns": ev["end_ns"],
                            "doppler_hz_66ms": round(ev["doppler_hz_66ms"], 4),
                            "class": status[i], "alarm_ns": alarm_at.get(i),
                            "latency_ms": (alarm_at[i] - ev["onset_ns"]) / 1e6 if i in alarm_at else None})
    return out


def paired_event_wins(events: list[dict], left: str, right: str) -> dict[str, Any]:
    idx = {(e["seed"], e["event_index"], e["arm"]): e["class"] for e in events}
    keys = {(s, i) for s, i, a in idx if a == left}
    both = only_l = only_r = neither = 0
    for s, i in keys:
        tl, tr = idx[(s, i, left)] == "timely", idx.get((s, i, right)) == "timely"
        both += tl and tr
        only_l += tl and not tr
        only_r += tr and not tl
        neither += (not tl) and (not tr)
    return {"pair": f"{left}|{right}", "both_timely": int(both), f"only_{left}_timely": int(only_l),
            f"only_{right}_timely": int(only_r), "neither_timely": int(neither),
            "events": len(keys)}


def cue_effect(rows: list[dict], assisted: str, disabled: str, deadline_ns: int = 200_000_000,
               slot_ns: int = 500_000, proc_ns: int = 1_500_000) -> dict[str, Any]:
    """How often the cue changed whether a scored look completes inside the deadline window.

    An event is *covered* by an arm when a look that the detector actually scored
    completed in [onset, onset + deadline]. `gained` = covered only when assisted,
    `lost` = covered only without the cue. `effective_lead_ms` is onset minus the
    decision time of the cue-triggered placement whose last slot completes in that
    window (None when no trigger produced a covering look).
    """
    eligible = cov_a = cov_d = gained = lost = triggered = 0
    leads: list[float] = []

    def covered(ledger, on):
        return any(L["outcome"] == "scored" and L["complete_ns"] is not None
                   and on <= L["complete_ns"] <= on + deadline_ns for L in ledger)

    for r in rows:
        if assisted not in r["arms"] or disabled not in r["arms"]:
            continue
        pl = r["arms"][assisted]["placements"]
        triggered += sum(1 for p in pl if p.get("trigger") and p.get("start_slot") is not None)
        for ev in r["events"]:
            eligible += 1
            on = int(ev["onset_ns"])
            ca = covered(r["arms"][assisted]["look_ledger"], on)
            cd = covered(r["arms"][disabled]["look_ledger"], on)
            cov_a += ca
            cov_d += cd
            gained += ca and not cd
            lost += cd and not ca
            if ca:
                for p in pl:
                    if p.get("trigger") and p.get("end_slot") is not None:
                        done = int(p["end_slot"]) * slot_ns + proc_ns
                        if on <= done <= on + deadline_ns:
                            leads.append((on - int(p["time_ns"])) / 1e6)
                            break
    return {"pair": f"{assisted}|{disabled}", "eligible_events": eligible,
            "covered_assisted": int(cov_a), "covered_disabled": int(cov_d),
            "gained_by_cue": int(gained), "lost_with_cue": int(lost),
            "fraction_gained": gained / eligible if eligible else None,
            "triggered_placements": triggered, "effective_lead_n": len(leads),
            "effective_lead_ms_median": float(np.median(leads)) if leads else None,
            "effective_lead_ms_p10_p90": [float(np.percentile(leads, 10)),
                                          float(np.percentile(leads, 90))] if leads else None}


def ledger_summary(rows: list[dict], arm_ids: Iterable[str]) -> list[dict[str, Any]]:
    out = []
    for a in arm_ids:
        tot: dict[str, int] = {}
        denied: dict[str, int] = {}
        for r in rows:
            if a not in r["arms"]:
                continue
            for L in r["arms"][a]["look_ledger"]:
                key = L["outcome"].split(":")[0] + (":" + L["outcome"].split(":", 1)[1]
                                                     if ":" in L["outcome"] else "")
                tot[key] = tot.get(key, 0) + 1
                tot["requests"] = tot.get("requests", 0) + 1
                tot["slots_requested"] = tot.get("slots_requested", 0) + L["requested"]
                tot["slots_granted"] = tot.get("slots_granted", 0) + L["granted"]
                tot["slots_busy_wasted"] = tot.get("slots_busy_wasted", 0) + int(L["busy_wasted"] or 0)
                tot["samples_used"] = tot.get("samples_used", 0) + L["samples_used"]
                for k, v in L["denied"].items():
                    denied[k] = denied.get(k, 0) + v
        out.append({"arm": a, **{k: tot[k] for k in sorted(tot)},
                    **{f"denied_{k}": v for k, v in sorted(denied.items())}})
    return out


def cost_curve(rows: list[dict], worlds: list[dict], arms: list[Arm], b: int, seed: int) -> list[dict]:
    idx = _bootstrap_idx(len(worlds), b, seed)
    out = []
    for arm in arms:
        a = arm.id
        el, tl = fail_matrix(worlds, a)
        used = np.asarray([w[f"{a}_used_slot_fraction"] for w in worlds])
        with np.errstate(divide="ignore", invalid="ignore"):
            fail = 100.0 * (1.0 - tl[idx].sum(1) / el[idx].sum(1))
        ok = np.isfinite(fail)
        point = 100.0 * (1.0 - tl.sum() / el.sum()) if el.sum() else float("nan")
        out.append({"arm": a, "family": "assisted" if arm.comms else "sensing_only",
                    "max_gap_ms": arm.gap_ms, "used_slot_pct": 100.0 * float(used.mean()),
                    "used_slot_pct_ci95": [100.0 * float(np.quantile(used[idx].mean(1), 0.025)),
                                           100.0 * float(np.quantile(used[idx].mean(1), 0.975))],
                    "failure_pct": float(point),
                    "failure_pct_ci95": [float(np.quantile(fail[ok], 0.025)),
                                         float(np.quantile(fail[ok], 0.975))]})
    return out


def interpolated_gap(worlds: list[dict], assisted: list[str], sensing: list[str], b: int,
                     seed: int) -> list[dict]:
    """Assisted failure minus the sensing-only failure interpolated at equal realized cost.

    Defined only inside the overlap of the two prespecified curves.
    """
    idx = _bootstrap_idx(len(worlds), b, seed)
    def stats(ids, ix):
        cost, fail = [], []
        for a in ids:
            el, tl = fail_matrix(worlds, a)
            used = np.asarray([w[f"{a}_used_slot_fraction"] for w in worlds])
            with np.errstate(divide="ignore", invalid="ignore"):
                fail.append(100.0 * (1.0 - tl[ix].sum(-1) / el[ix].sum(-1)))
            cost.append(100.0 * used[ix].mean(-1))
        return np.asarray(cost), np.asarray(fail)
    full = np.arange(len(worlds))
    pc, pf = stats(sensing, full)
    qc, qf = stats(assisted, full)
    order = np.argsort(pc)
    results = []
    boot_pc, boot_pf = stats(sensing, idx)
    boot_qc, boot_qf = stats(assisted, idx)
    for k, a in enumerate(assisted):
        lo, hi = pc.min(), pc.max()
        if not (lo <= qc[k] <= hi):
            results.append({"assisted": a, "status": "outside_overlap",
                            "realized_cost_pct": float(qc[k])})
            continue
        point = float(qf[k] - np.interp(qc[k], pc[order], pf[order]))
        diffs = []
        for j in range(idx.shape[0]):
            o = np.argsort(boot_pc[:, j])
            c = boot_qc[k, j]
            if boot_pc[o, j][0] <= c <= boot_pc[o, j][-1]:
                diffs.append(boot_qf[k, j] - np.interp(c, boot_pc[o, j], boot_pf[o, j]))
        d = np.asarray([x for x in diffs if np.isfinite(x)])
        results.append({"assisted": a, "status": "inside_overlap",
                        "realized_cost_pct": float(qc[k]), "difference_pp": point,
                        "ci95_pp": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
                        if d.size else None, "n_boot": int(d.size)})
    return results


def reduce_evaluation(rows: list[dict], arms: list[Arm], b: int = 10_000,
                      sensing_selected: str | None = None) -> dict[str, Any]:
    ids = [a.id for a in arms]
    worlds = world_table(rows, ids)
    idx = _bootstrap_idx(len(worlds), b, 12345)
    have = set(ids)
    pairs = [("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("D", "S"), ("D", "A"),
             ("B4", "A4"), ("D4", "C4"), ("C4", "A4")]
    if sensing_selected and sensing_selected != "A":
        pairs += [("B", sensing_selected), ("D", sensing_selected), ("C", sensing_selected)]
    out: dict[str, Any] = {"arms": arm_summary(rows, arms), "paired": [], "wins_losses": []}
    events = event_table(rows, ids)
    for left, right in pairs:
        if left in have and right in have:
            c = contrast(worlds, left, right, idx)
            la = next(x for x in out["arms"] if x["arm"] == left)
            ra = next(x for x in out["arms"] if x["arm"] == right)
            c["realized_cost_difference_pp"] = 100.0 * (la["used_slot_fraction_mean"] - ra["used_slot_fraction_mean"])
            c["cost_matched_within_0p1pp"] = abs(c["realized_cost_difference_pp"]) <= 0.1 + 1e-12
            out["paired"].append(c)
            out["wins_losses"].append(paired_event_wins(events, left, right))
    if {"A", "B", "C", "D"} <= have:
        out["interaction"] = interaction(worlds, idx)
    out["cue_effect"] = [cue_effect(rows, a, d) for a, d in (("B", "A"), ("D", "C"))
                         if a in have and d in have]
    out["fa_cluster_check"] = {a: world_cluster_fa_upper(rows, a) for a in ids}
    out["ledger"] = ledger_summary(rows, ids)
    curve_arms = [a for a in arms if a.role == "curve" or a.id in ("A", "B")]
    if len(curve_arms) > 2:
        out["cost_curve"] = cost_curve(rows, worlds, curve_arms, b, 777)
        sens = [a.id for a in curve_arms if not a.comms]
        assi = [a.id for a in curve_arms if a.comms]
        out["equal_cost_gap"] = interpolated_gap(worlds, assi, sens, min(b, 4000), 778)
    return {"reduced": out, "worlds": worlds, "events": events}


# ------------------------------------------------------------------ orchestration

def _file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _state(root: Path, mode: str, budget: float) -> dict[str, Any]:
    cfg = arm_config(root, Arm("A", "glrt_uniform", False), mode, None, budget)
    assets = fit_assets(cfg, seeds_of("forecast_train"), seeds_of("forecast_validation"), "useful")
    return {"root": str(root), "mode": mode, "model": assets.model,
            "model_hash": assets.model_hash}


def run_branch(root: str | Path, mode: str = "CONTROLLED_CUE", budget: float = 0.05,
               full: bool = True, workers: int = 32, pilot: bool = False,
               label: str | None = None, run_extras: bool = True) -> dict[str, Any]:
    root = Path(root)
    assert_disjoint(root)
    tree = os.environ.get("ISAC_TREE_HASH", "")
    sha = os.environ.get("ISAC_SOURCE_SHA", "")
    tag = label or f"{mode.lower()}_{int(round(budget * 1000))}pm"
    ev_dir = root / EVIDENCE_REL / tag
    raw_dir = root / RAW_REL / (tag + "_" + (tree[:12] or "untracked"))
    ev_dir.mkdir(parents=True, exist_ok=True)
    cal_seeds = seeds_of("pilot_calibration" if pilot else "detector_calibration")
    val_seeds = seeds_of("pilot_validation" if pilot else "cue_validation")
    eval_seeds = seeds_of("pilot_evaluation" if pilot else "development_evaluation")
    t0 = time.time()
    state = _state(root, mode, budget)
    probe = arm_config(root, Arm("A", "glrt_uniform", False), mode, None, budget)
    manifest = {
        "tag": tag, "mode": mode, "budget_fraction": budget, "pilot": pilot,
        "seed_plan": SEED_PLAN, "source_sha": sha, "source_tree_hash": tree,
        "config_file": str(CONFIG_REL), "config_sha256": _file_hash(root / CONFIG_REL),
        "config_fingerprint_after_overrides": _fp(probe), "model_hash": state["model_hash"],
        "snr_db": probe["radio"]["snr_db"], "deadline_ms": probe["scheduler"]["deadline_ms"],
        "aperture_slots": 132, "fa_target_per_idle_min": FA_TARGET_PER_MIN,
        "calibration_rule": "smallest threshold with Garwood 95% upper bound <= 1 per idle minute",
        "bootstrap_resamples": 10_000, "raw_dir": str(raw_dir),
        "cohorts": {"calibration": cal_seeds[:1] + cal_seeds[-1:], "validation": val_seeds[:1] + val_seeds[-1:],
                    "evaluation": eval_seeds[:1] + eval_seeds[-1:]},
    }
    mf = ev_dir / "manifest_before_generation.json"
    if mf.exists():
        prior = json.loads(mf.read_text(encoding="utf-8"))
        if prior.get("seed_plan") != SEED_PLAN or prior.get("source_tree_hash") != tree:
            _write(ev_dir / f"manifest_superseded_{prior.get('source_tree_hash', 'x')[:8]}.json", prior)
    _write(mf, manifest)

    # Stage 1: calibrate every candidate (sensing-only gaps and the cue variants).
    stage1 = sensing_candidates() + cue_variants()
    rows1 = run_cohort(cal_seeds, stage1, {}, raw_dir / "stage1_cal", workers, budget, state)
    cal1 = calibrate(rows1, stage1, probe, cal_seeds, root, mode)
    th: dict[str, float | None] = {}
    a_th = cal1["per_arm"]["A"]["threshold"]
    for a in stage1:
        own = cal1["per_arm"][a.id]["threshold"]
        # A variant shares its sensing-only twin's calibration: the larger of the two.
        th[a.id] = (None if own is None or (a.comms and a_th is None)
                    else float(max(own, a_th)) if a.comms else float(own))
    # Stage 2: validation with the stage-1 thresholds; select the design.
    rows_v = run_cohort(val_seeds, stage1, th, raw_dir / "stage2_validation", workers, budget, state)
    alias = aliasing_diagnostic(rows_v, [a.id for a in sensing_candidates()])
    _write(ev_dir / "aliasing_diagnostic.json", alias)
    design = choose_design(rows_v, th)
    design["stage1_per_arm"] = cal1["per_arm"]
    design["validation_worlds"] = len(val_seeds)
    design["validation_eligible_events"] = design["stats"]["A"]["eligible"]
    _write(ev_dir / "design_selection.json", design)
    chosen, cooldown = design["placement"], float(design["cooldown_ms"])
    placement = design

    # Stage 3: calibrate every arm of the frozen design on the calibration worlds.
    arms = make_arms(chosen, cooldown, full=full, sensing_id=design["sensing_only_selected"])
    rows3 = run_cohort(cal_seeds, arms, {}, raw_dir / "stage3_cal", workers, budget, state)
    calib = calibrate(rows3, arms, probe, cal_seeds, root, mode)
    freeze = {"manifest": manifest, "placement": placement, "arms": [a.__dict__ for a in arms],
              "calibration": {k: v for k, v in calib.items()}}
    _write(ev_dir / "calibration_map.json", freeze)
    map_hash = hashlib.sha256(json.dumps(calib["thresholds"], sort_keys=True).encode()).hexdigest()
    (ev_dir / "calibration_map.sha256").write_text(map_hash + "\n", encoding="utf-8")
    thresholds = calib["thresholds"]

    # Stage 4: evaluation. Nothing below changes a threshold or a placement.
    rows = run_cohort(eval_seeds, arms, thresholds, raw_dir / "evaluation", workers, budget, state)
    red = reduce_evaluation(rows, arms, sensing_selected=design["sensing_only_selected"])
    summary = {"tag": tag, "thresholds": thresholds, "threshold_map_sha256": map_hash,
               "placement": chosen, "cooldown_ms": cooldown,
               "sensing_only_selected": design["sensing_only_selected"],
               "uncalibrated_groups": sorted(g for g, v in thresholds.items() if v is None),
               **red["reduced"],
               "n_evaluation_worlds": len(rows), "n_calibration_worlds": len(cal_seeds),
               "n_validation_worlds": len(val_seeds)}
    extras: dict[str, Any] = {}
    if run_extras and mode == "CONTROLLED_CUE" and abs(budget - 0.05) < 1e-9:
        extras = run_controls(root, arms, thresholds, state, raw_dir, workers, budget, pilot)
        summary["controls"] = extras
    summary["elapsed_s"] = time.time() - t0
    _write(ev_dir / "summary.json", summary)
    write_tables(ev_dir, red, arms)
    write_figures(ev_dir, red["reduced"], arms)
    return summary


def _fp(cfg: dict) -> str:
    from .config import config_fingerprint
    return config_fingerprint(cfg)


def run_controls(root: Path, arms: list[Arm], thresholds: dict, state: dict, raw_dir: Path,
                 workers: int, budget: float, pilot: bool = False) -> dict[str, Any]:
    """Stationary control and targeted robustness diagnostics, with frozen thresholds."""
    core = [a for a in arms if a.id in ("A", "B", "C", "D", "S")]
    out: dict[str, Any] = {}
    stat_seeds = seeds_of("pilot_controls" if pilot else "stationary_control")
    rows = run_cohort(stat_seeds, core, thresholds, raw_dir / "stationary", workers, budget, state,
                      extra={"robot": {"stationary": True}})
    out["stationary"] = {"worlds": len(rows), "arms": arm_summary(rows, core)}
    conditions = {
        "snr_5db": {"radio": {"snr_db": 5.0}},
        "snr_15db": {"radio": {"snr_db": 15.0}},
        "timestamp_jitter_500us": {"detector": {"timestamp_jitter_us": 500.0}},
        "drift_0p5hz": {"radio": {"drift_hz": 0.5}},
        "clutter_x2": {"radio": {"clutter_amplitude": 12.0}},
    }
    rob = {}
    four = [a for a in core if a.id in ("A", "B", "C", "D")]
    for name, extra in conditions.items():
        rws = run_cohort(seeds_of("pilot_controls" if pilot else "robustness"), four, thresholds, raw_dir / f"robust_{name}",
                         workers, budget, state, extra=extra)
        rob[name] = arm_summary(rws, four)
    out["robustness"] = rob
    return out


# -------------------------------------------------------------------- outputs

def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_tables(ev_dir: Path, red: dict[str, Any], arms: list[Arm]) -> None:
    r = red["reduced"]
    _csv(ev_dir / "arm_summary.csv", r["arms"])
    _csv(ev_dir / "per_world.csv", red["worlds"])
    _csv(ev_dir / "per_event.csv", red["events"])
    _csv(ev_dir / "paired_results.csv", [
        {**{k: v for k, v in c.items() if k != "ci95_pp"},
         "ci95_low_pp": (c["ci95_pp"] or [None, None])[0],
         "ci95_high_pp": (c["ci95_pp"] or [None, None])[1]} for c in r["paired"]])
    _csv(ev_dir / "wins_losses.csv", r["wins_losses"])
    _csv(ev_dir / "fa_exposure.csv", [
        {"arm": a["arm"], "false_alarms": a["false_alarms"], "idle_s": a["idle_s"],
         "fa_per_idle_min": a["fa_per_idle_min"], "poisson_upper95": a["fa_upper95_per_idle_min"],
         "cluster_upper95": r["fa_cluster_check"][a["arm"]]["cluster_bootstrap_upper95_per_min"],
         "certified_at_most_1_per_min": bool(
             a["fa_upper95_per_idle_min"] is not None and a["fa_upper95_per_idle_min"] <= 1.0
             and r["fa_cluster_check"][a["arm"]]["cluster_bootstrap_upper95_per_min"] <= 1.0)}
        for a in r["arms"]])
    _csv(ev_dir / "reservation_ledger.csv", r["ledger"])
    _csv(ev_dir / "cue_effect.csv", r["cue_effect"])
    if "cost_curve" in r:
        _csv(ev_dir / "cost_curve.csv", [
            {**{k: v for k, v in c.items() if not k.endswith("ci95")},
             "used_pct_ci_low": c["used_slot_pct_ci95"][0], "used_pct_ci_high": c["used_slot_pct_ci95"][1],
             "failure_pct_ci_low": c["failure_pct_ci95"][0], "failure_pct_ci_high": c["failure_pct_ci95"][1]}
            for c in r["cost_curve"]])
        _csv(ev_dir / "equal_cost_gap.csv", [
            {**{k: v for k, v in c.items() if k != "ci95_pp"},
             "ci95_low_pp": (c.get("ci95_pp") or [None, None])[0],
             "ci95_high_pp": (c.get("ci95_pp") or [None, None])[1]} for c in r["equal_cost_gap"]])


def write_figures(ev_dir: Path, r: dict[str, Any], arms: list[Arm]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "cost_curve" in r:
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        for fam, color, marker in (("sensing_only", "#0072B2", "o"), ("assisted", "#D55E00", "s")):
            pts = sorted((c for c in r["cost_curve"] if c["family"] == fam), key=lambda c: c["used_slot_pct"])
            x = [c["used_slot_pct"] for c in pts]
            y = [c["failure_pct"] for c in pts]
            lo = [c["failure_pct"] - c["failure_pct_ci95"][0] for c in pts]
            hi = [c["failure_pct_ci95"][1] - c["failure_pct"] for c in pts]
            ax.errorbar(x, y, yerr=[lo, hi], marker=marker, color=color, capsize=2, lw=1.2,
                        label="sensing only" if fam == "sensing_only" else "communication assisted")
        ax.set_xscale("log")
        ax.set_xlabel("Realized cost (% of slots used)")
        ax.set_ylabel("Deadline failure (% of eligible events)")
        ax.set_title("Development cohort, uniform 6-sample GLRT (95% world-bootstrap CI)")
        ax.legend(frameon=False)
        fig.savefig(ev_dir / "cost_vs_deadline_failure.pdf")
        plt.close(fig)
    by = {a["arm"]: a for a in r["arms"]}
    groups = [("n=6 uniform", "A", "B"), ("n=6 endpoint", "C", "D"),
              ("n=4 uniform", "A4", "B4"), ("n=4 endpoint", "C4", "D4")]
    groups = [g for g in groups if g[1] in by and g[2] in by]
    if groups:
        fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
        w = 0.36
        for i, (lab, off, on) in enumerate(groups):
            for j, (arm, col) in enumerate(((off, "#56B4E9"), (on, "#E69F00"))):
                f = by[arm]["failure"]
                ax.bar(i + (j - 0.5) * w, 100 * f, w, color=col,
                       label=("sensing only" if j == 0 else "assisted") if i == 0 else None)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel("Deadline failure (%)")
        ax.set_title("Sampling geometry at a common GLRT (development)")
        ax.legend(frameon=False)
        fig.savefig(ev_dir / "sampling_geometry.pdf")
        plt.close(fig)
        _csv(ev_dir / "sampling_geometry.csv", [
            {"geometry": lab, "sensing_only_arm": off, "assisted_arm": on,
             "sensing_only_failure": by[off]["failure"], "assisted_failure": by[on]["failure"],
             "sensing_only_used_slot_fraction": by[off]["used_slot_fraction_mean"],
             "assisted_used_slot_fraction": by[on]["used_slot_fraction_mean"]}
            for lab, off, on in groups])


def reconcile_negative_value(root: Path) -> dict[str, Any]:
    """Recompute the pooled assisted-minus-disabled difference from the event records."""
    path = Path(root) / "evidence/recovery-20261212/negative_value_events.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    def fail(col):
        return sum(1 for r in rows if r[col] in ("missed", "late"))
    n = len(rows)
    fused, disabled = fail("fused_class"), fail("nocomms_class")
    observed = (fused - disabled) / n
    reported = json.loads((Path(root) / "evidence/recovery-20261212/negative_value_analysis.json").read_text())
    stored = float(reported["fused_vs_nocomms"][0])
    by_world: dict[str, list] = {}
    for r in rows:
        by_world.setdefault(r["seed"], []).append(r)
    worlds = list(by_world.values())
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(10_000):
        draw = rng.integers(0, len(worlds), size=len(worlds))
        f = d = k = 0
        for i in draw:
            for r in worlds[i]:
                k += 1
                f += int(r["fused_class"] in ("missed", "late"))
                d += int(r["nocomms_class"] in ("missed", "late"))
        if k:
            diffs.append((f - d) / k)
    causes: dict[str, int] = {}
    for r in rows:
        if r.get("negative") == "True":
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    out = {
        "event_rows": n, "worlds": len(worlds),
        "fused_failures": fused, "disabled_failures": disabled,
        "observed_difference": observed,
        "stored_estimate": stored, "absolute_gap": abs(observed - stored),
        "recomputed_bootstrap_mean_10000": float(np.mean(diffs)),
        "bootstrap_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "stored_matches_bootstrap_mean": abs(float(np.mean(diffs)) - stored) < 0.005,
        "negative_pairs_by_cause": causes,
        "finding": (
            "The stored estimate is the mean of cluster-bootstrap resamples, not the observed "
            "point estimate (fused failures - disabled failures) / events. Report the observed "
            "value as the estimate and the resamples only for the interval."
            if abs(observed - stored) > 1e-6 else "Stored estimate equals the observed difference."),
    }
    _write(Path(root) / EVIDENCE_REL / "negative_value_reconciliation.json", out)
    return out
