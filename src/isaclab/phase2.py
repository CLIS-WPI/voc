"""Phase 2 driver: protocol, seed splits, shared state and cell runner.

Everything is development evidence on simulated worlds. This module adds no simulator, no
scheduler and no detector: it sets up configuration cells for `integration_study.run_cohort`
(production engine, production GLRT) and reduces their outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import integration_study as S
from . import lead_audit as LA

EVID = Path("evidence/phase2-20261212")
RAW = Path("artifacts/phase2-20261212")
PROTOCOL_VERSION = "phase2-v1"

# Fresh ranges. Every range is disjoint from every previous cohort (SEED_PLAN), the test seeds
# (24500-24999) and the reserved confirmatory range (30000-31599); `assert_fresh` enforces it.
SEEDS: dict[str, tuple[int, int]] = {
    "forecast_train": (45000, 45019),
    "forecast_validation": (45020, 45029),
    "smoke": (46000, 46003),
    "drift_dev": (40000, 40039),            # development of the compensation, small
    "drift_calibration": (40100, 40499),    # 400 worlds, threshold calibration
    "drift_validation": (40500, 40899),     # 400 worlds, held-out, read once after the freeze
    "stationary_calibration": (40900, 41019),
    "stationary_validation": (41020, 41139),
    "threshold_calibration": (44000, 44399),
    "dev_primary": (41200, 41399),          # 200 worlds, primary grid
    "dev_pilot": (41400, 41599),            # pilot slices before the grid is filled
    "dev_heldout": (42000, 42399),          # untouched until the boundary model is locked
    "dev_task_driven": (42500, 42699),
    "td_calibration": (44400, 44799),
    "td_stationary_calibration": (44800, 44919),
    "dev_heldout_td": (42700, 42899),
    "stationary_cal_primary": (41140, 41199),
}
RESERVED_CONFIRMATORY = (30000, 31599)
TEST_SEEDS = (24500, 24999)


def seeds(name: str) -> list[int]:
    a, b = SEEDS[name]
    return list(range(a, b + 1))


def assert_fresh() -> None:
    owner: dict[int, str] = {}
    for name, (a, b) in S.SEED_PLAN["excluded"].items():
        for s in range(a, b + 1):
            owner[s] = "prior:" + name
    for name in S.FRESH:
        for s in S.seeds_of(name):
            owner[s] = "prior:" + name
    for tag, (a, b) in (("reserved_confirmatory", RESERVED_CONFIRMATORY), ("tests", TEST_SEEDS)):
        for s in range(a, b + 1):
            owner[s] = tag
    seen: dict[int, str] = {}
    for name, (a, b) in SEEDS.items():
        for s in range(a, b + 1):
            if s in owner:
                raise RuntimeError(f"phase-2 seed {s} ({name}) collides with {owner[s]}")
            if s in seen:
                raise RuntimeError(f"phase-2 seed {s} in both {name} and {seen[s]}")
            seen[s] = name


def sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------- state

def base_extra(**traffic: Any) -> dict[str, Any]:
    """Phase-2 default overrides: stream v2 traffic with the nominal settings."""
    return {"traffic": {"stream_version": 2, **traffic}}


def merge(*parts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in parts:
        for k, v in p.items():
            out.setdefault(k, {}).update(v)
    return out


def make_state(root: Path, mode: str = "CONTROLLED_CUE", extra: dict | None = None,
               budget: float = 0.05) -> dict[str, Any]:
    """Fit the cue model once, on fresh worlds drawn from the nominal v2 stream."""
    from .experiment import fit_assets
    cfg = S.arm_config(root, S.Arm("A", "glrt_uniform", False), mode, None, budget,
                       base_extra() if extra is None else extra)
    assets = fit_assets(cfg, seeds("forecast_train"), seeds("forecast_validation"), "useful")
    return {"root": str(root), "mode": mode, "model": assets.model, "model_hash": assets.model_hash}


def smoke(root: Path, workers: int = 4) -> dict[str, Any]:
    """Measure runtime and storage per world, and exercise the audit on real episodes."""
    assert_fresh()
    t0 = time.time()
    state = make_state(root)
    t_fit = time.time() - t0
    arms = [S.Arm("A", "glrt_uniform", False),
            S.Arm("B", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0),
            S.Arm("S", "glrt_uniform", True, sham=True, placement="immediate", cooldown_ms=0.0,
                  role="sham")]
    th = {a.group: 3.0 for a in arms}
    out = root / RAW / "smoke"
    t1 = time.time()
    rows = S.run_cohort(seeds("smoke"), arms, th, out, workers, 0.05, state, extra=base_extra())
    t_run = time.time() - t1
    size = sum(f.stat().st_size for f in out.glob("seed_*.json.gz"))
    audit = []
    for r in rows:
        for a in arms:
            ev, st = LA.arm_event_rows(r["cue_rows"], r["false_bursts"], a.id, a.comms, a.sham,
                                       r["arms"][a.id], r["deadline_ns"], r["seed"])
            audit.append((a.id, LA.path_counts(ev)))
    return {"fit_s": t_fit, "run_s": t_run, "worlds": len(rows), "arms": len(arms),
            "bytes_per_world": size / max(1, len(rows)), "workers": workers,
            "cpu_count": os.cpu_count(), "audit": audit}


# ===================================================================== rescoring helpers
# Alarms never feed back into scheduling (a look is placed by cue/cadence and cooldown from
# completion times only), so a stored run can be rescored at any threshold without re-running
# the engine. Scoring needs only the eligible events and the episode length.

from types import SimpleNamespace

from .metrics import poisson_upper_rate, score_episode

PREV_THRESHOLD_UNIFORM_N6_G180 = 3.4399830417362383   # controlled_cue_50pm calibration map
GATE_A_BUDGET = 0.05
# Calibration target: Garwood 95% upper bound on the calibration worlds. The qualification test is
# a held-out upper bound <= 1, so calibrating at exactly 1 would make a nominal pass a coin flip;
# 0.75 leaves a margin. Set before any validation world was read; the first freeze (target 1.0)
# is kept as gate_a_freeze_superseded_target1p0.json.
CAL_TARGET_UB = 0.75


def _proxy_world(row: dict) -> SimpleNamespace:
    return SimpleNamespace(events=[{"onset_ns": e["onset_ns"], "end_ns": e["end_ns"]} for e in row["events"]],
                           duration_ns=int(row["duration_ns"]))


def rescore(row: dict, arm: str, threshold: float, deadline_ms: float = 200.0, warmup_s: float = 2.0) -> dict:
    sc = score_episode(_proxy_world(row), S._alarm_times(row["arms"][arm]["looks"], float(threshold)),
                       deadline_ms, warmup_s, matched_exposure=True)
    return {"seed": row["seed"], "eligible": sc.n_eligible, "timely": sc.timely, "false_alarms": sc.false_alarms,
            "idle_s": sc.idle_s, "late": sc.late, "missed": sc.missed,
            "timely_idx": [c["event"] for c in sc.classifications if c["class"] == "timely"]}


def fa_stats(per_world: list[dict], b: int = 4000, seed: int = 1) -> dict[str, Any]:
    """Alarm counts over valid idle exposure, with a Garwood bound, a world-cluster bootstrap
    bound and an over-dispersion check. Zero alarms are certified by the exact bound only."""
    k = np.array([r["false_alarms"] for r in per_world], dtype=float)
    t = np.array([r["idle_s"] for r in per_world], dtype=float) / 60.0
    tot, mins = int(k.sum()), float(t.sum())
    out: dict[str, Any] = {"worlds": len(per_world), "alarms": tot, "idle_min": mins,
                           "rate_per_min": tot / mins if mins > 0 else None}
    out["garwood_ub95_per_min"] = poisson_upper_rate(tot, mins) if mins > 0 else None
    if tot > 0:
        from scipy.stats import chi2
        out["garwood_lb95_per_min"] = float(0.5 * chi2.ppf(0.05, 2 * tot) / mins)
        idx = np.random.default_rng(seed).integers(0, len(k), size=(b, len(k)))
        rate = k[idx].sum(1) / np.maximum(t[idx].sum(1), 1e-9)
        out["cluster_bootstrap_ub95_per_min"] = float(np.quantile(rate, 0.95))
        lam = tot / mins
        out["dispersion_index"] = float(np.sum((k - lam * t) ** 2 / np.maximum(lam * t, 1e-12)) / max(1, len(k) - 1))
        out["ub95_used_per_min"] = float(max(out["garwood_ub95_per_min"], out["cluster_bootstrap_ub95_per_min"]))
    else:
        out.update({"garwood_lb95_per_min": 0.0, "cluster_bootstrap_ub95_per_min": None,
                    "dispersion_index": None, "ub95_used_per_min": out["garwood_ub95_per_min"],
                    "note": "zero alarms: certified by the exact Poisson bound only; a bootstrap has zero width"})
    return out


def classify_fa(st: dict[str, Any], limit: float = 1.0) -> str:
    """pass: upper bound <= limit; fail: lower bound > limit; otherwise uncertain."""
    if st["ub95_used_per_min"] <= limit:
        return "pass"
    if st["garwood_lb95_per_min"] > limit:
        return "fail"
    return "uncertain"


def sensitivity(per_world_cond: list[dict], per_world_ref: list[dict], b: int = 10_000, seed: int = 2) -> dict[str, Any]:
    """Timely fraction and its retention against a reference on the same worlds (paired)."""
    el_c = np.array([r["eligible"] for r in per_world_cond], float)
    ti_c = np.array([r["timely"] for r in per_world_cond], float)
    el_r = np.array([r["eligible"] for r in per_world_ref], float)
    ti_r = np.array([r["timely"] for r in per_world_ref], float)
    if el_c.sum() == 0 or el_r.sum() == 0:
        return {"events": int(el_c.sum()), "timely_cond": None}
    p_c, p_r = ti_c.sum() / el_c.sum(), ti_r.sum() / el_r.sum()
    idx = np.random.default_rng(seed).integers(0, len(el_c), size=(b, len(el_c)))
    with np.errstate(divide="ignore", invalid="ignore"):
        pc = ti_c[idx].sum(1) / el_c[idx].sum(1)
        pr = ti_r[idx].sum(1) / el_r[idx].sum(1)
        ret = pc / pr
        loss = 100.0 * (pr - pc)
    ok = np.isfinite(ret)
    return {"events": int(el_c.sum()), "timely_cond": float(p_c), "timely_ref": float(p_r),
            "retention": float(p_c / p_r), "retention_ci95": [float(np.quantile(ret[ok], .025)), float(np.quantile(ret[ok], .975))],
            "loss_pp": float(100 * (p_r - p_c)), "loss_pp_ci95": [float(np.quantile(loss[ok], .025)), float(np.quantile(loss[ok], .975))]}


def classify_sens(s: dict[str, Any], floor: float = 0.90, floor_ci: float = 0.80) -> str:
    """pass: retention >= floor and its lower 95% bound >= floor_ci; fail: upper bound < floor."""
    if s.get("retention") is None:
        return "uncertain"
    lo, hi = s["retention_ci95"]
    if s["retention"] >= floor and lo >= floor_ci:
        return "pass"
    if hi < floor:
        return "fail"
    return "uncertain"


# ============================================================================== Gate A
# Drift validation. Protocol frozen before any validation world is read:
#   detectors   : "orig" = the production GLRT; "comp" = the same GLRT with the joint
#                 common-offset profile (grid +-1 Hz, step 0.125 Hz, from the look alone);
#   arms        : A (cue disabled) and B (scheduling-only cues, horizon placement, cooldown 0),
#                 5% cap, 200 ms deadline, 10 dB, controlled cues, stream v2 nominal;
#   thresholds  : one per detector, calibrated ONCE on the nominal calibration worlds as the
#                 smallest value whose Garwood 95% upper bound is <= 1 alarm per valid idle
#                 minute for BOTH arms (max of the two), and then frozen. No per-cell tuning.
#   qualification of an (condition, detector) operating point, applied to A and B alike:
#                 false alarms pass/fail/uncertain by the upper bound (see classify_fa),
#                 sensitivity retention >= 0.90 of the production detector on the same worlds
#                 with a lower 95% bound >= 0.80 (see classify_sens), realized cost <= cap.
GATE_ARMS = [S.Arm("A", "glrt_uniform", False),
             S.Arm("B", "glrt_uniform", True, placement="horizon", cooldown_ms=0.0)]
DETECTORS = {"orig": {"detector": {"compensation": "none"}},
             "comp": {"detector": {"compensation": "offset_profile"}}}
STATIONARY = {"robot": {"stationary": True}}


def _lo(hz: float) -> dict[str, Any]:
    return {"radio": {"drift_model": "common_lo", "drift_hz": hz}}


# name -> (extra overrides, budget, motion regime used as the sensitivity reference)
CONDITIONS: dict[str, tuple[dict[str, Any], float, str]] = {
    "nominal": ({}, 0.05, "nominal"),
    "legacy_clutter_rotation_p0.5": ({"radio": {"drift_hz": 0.5}}, 0.05, "nominal"),
    "lo_zero_exact": (_lo(0.0), 0.05, "nominal"),
    "lo_p0.1": (_lo(0.1), 0.05, "nominal"),
    "lo_m0.1": (_lo(-0.1), 0.05, "nominal"),
    "lo_p0.5": (_lo(0.5), 0.05, "nominal"),
    "lo_m0.5": (_lo(-0.5), 0.05, "nominal"),
    "clutter_x2": ({"radio": {"clutter_amplitude": 12.0}}, 0.05, "nominal"),
    "clutter_x2_lo_p0.5": (merge({"radio": {"clutter_amplitude": 12.0}}, _lo(0.5)), 0.05, "nominal"),
    "busy_0.5": ({"radio": {"opportunity_busy_prob": 0.5}}, 0.05, "busy"),
    "cap_2.5pct_partial_grants": ({}, 0.025, "cap2.5"),
    "slow_motion": ({"robot": {"speed_max_mps": 0.35}}, 0.05, "slow"),
    "slow_motion_lo_p0.5": (merge({"robot": {"speed_max_mps": 0.35}}, _lo(0.5)), 0.05, "slow"),
    "slow_motion_lo_m0.5": (merge({"robot": {"speed_max_mps": 0.35}}, _lo(-0.5)), 0.05, "slow"),
}
# reference condition (no drift, same regime) whose production-detector sensitivity is the baseline
REFERENCE = {"nominal": "nominal", "busy": "busy_0.5", "cap2.5": "cap_2.5pct_partial_grants",
             "slow": "slow_motion"}


def _cell(root, state, raw: Path, tag: str, cohort: str, det: str, extra: dict, budget: float, workers: int,
          stationary: bool = False) -> list[dict]:
    ex = merge(base_extra(), DETECTORS[det], extra, STATIONARY if stationary else {})
    th = {a.group: 3.0 for a in GATE_ARMS}            # placeholder: alarms never alter scheduling
    return S.run_cohort(seeds(cohort), GATE_ARMS, th, raw / tag / det / cohort, workers, budget, state, extra=ex)


def gate_a_freeze(root: Path, workers: int = 48) -> dict[str, Any]:
    """Calibrate both detectors once, on the nominal calibration worlds, and freeze."""
    assert_fresh()
    out = root / EVID / "gate_a"
    out.mkdir(parents=True, exist_ok=True)
    raw = root / RAW / "gate_a"
    state = make_state(root)
    frozen: dict[str, Any] = {"protocol": PROTOCOL_VERSION, "model_hash": state["model_hash"],
                              "thresholds": {}, "calibration": {},
                              "source_sha": os.environ.get("ISAC_SOURCE_SHA", ""),
                              "source_tree_hash": os.environ.get("ISAC_TREE_HASH", ""),
                              "offset_grid_hz": [float(x) for x in __import__("isaclab.glrt", fromlist=["x"]).OFFSET_GRID_HZ],
                              "conditions": {k: {"extra": v[0], "budget": v[1], "reference": v[2]} for k, v in CONDITIONS.items()},
                              "classification": {"fa": "pass: UB95<=1/min; fail: LB95>1/min; else uncertain; UB=max(Garwood, cluster bootstrap)",
                                                 "sensitivity": "pass: retention>=0.90 and CI-low>=0.80; fail: CI-high<0.90; else uncertain",
                                                 "cost": "realized slot fraction <= cap"},
                              "cohorts": {k: list(SEEDS[k]) for k in ("drift_dev", "drift_calibration", "drift_validation",
                                                                      "stationary_calibration", "stationary_validation")},
                              "calibration_target_ub95_per_min": CAL_TARGET_UB,
                              "prior_regression_threshold": PREV_THRESHOLD_UNIFORM_N6_G180}
    for det in DETECTORS:
        rows = _cell(root, state, raw, "calibration_nominal", "drift_calibration", det, {}, GATE_A_BUDGET, workers)
        rows += _cell(root, state, raw, "calibration_nominal", "stationary_calibration", det, {}, GATE_A_BUDGET,
                      workers, stationary=True)
        worlds = {r["seed"]: _proxy_world(r) for r in rows}
        per = {a.id: S.fit_threshold(rows, a.id, worlds, 200.0, 2.0, target=CAL_TARGET_UB) for a in GATE_ARMS}
        vals = [per[a.id]["threshold"] for a in GATE_ARMS]
        frozen["calibration"][det] = per
        frozen["thresholds"][det] = None if any(v is None for v in vals) else float(max(vals))
    frozen["thresholds"]["prior_regression_control"] = PREV_THRESHOLD_UNIFORM_N6_G180
    S._write(out / "gate_a_freeze.json", frozen)
    (out / "gate_a_freeze.sha256").write_text(sha_json(frozen) + "\n")
    return frozen


def gate_a_validate(root: Path, workers: int = 48) -> dict[str, Any]:
    """Run every condition on the held-out validation worlds at the frozen thresholds."""
    assert_fresh()
    out = root / EVID / "gate_a"
    frozen = json.loads((out / "gate_a_freeze.json").read_text())
    th = frozen["thresholds"]
    raw = root / RAW / "gate_a"
    state = make_state(root)
    if state["model_hash"] != frozen["model_hash"]:
        raise RuntimeError("model changed since the freeze")
    per: dict[tuple[str, str, str], dict[str, list[dict]]] = {}
    cost: dict[tuple[str, str, str], float] = {}
    for cond, (extra, budget, _ref) in CONDITIONS.items():
        for det in DETECTORS:
            ev = _cell(root, state, raw, cond, "drift_validation", det, extra, budget, workers)
            st = _cell(root, state, raw, cond, "stationary_validation", det, extra, budget, workers, stationary=True)
            for arm in GATE_ARMS:
                for tname in (det,) + (("prior_regression_control",) if det == "orig" else ()):
                    thr = float(th[tname])
                    per[(cond, tname, arm.id)] = {
                        "events": [rescore(r, arm.id, thr) for r in ev],
                        "stationary": [rescore(r, arm.id, thr) for r in st]}
                cost[(cond, det, arm.id)] = max(float(np.mean([r["arms"][arm.id]["scheduler"]["realized_fraction"] for r in ev])),
                                                float(np.mean([r["arms"][arm.id]["scheduler"]["realized_fraction"] for r in st])))
    fa_rows, sens_rows, qual = [], [], []
    for (cond, det, arm), d in sorted(per.items()):
        pooled = d["events"] + d["stationary"]
        fs = fa_stats(pooled)
        fs_ev, fs_st = fa_stats(d["events"]), fa_stats(d["stationary"])
        extra, budget, regime = CONDITIONS[cond]
        ref = per[(REFERENCE[regime], "orig", arm)]["events"]
        se = sensitivity(d["events"], ref)
        fa_rows.append({"condition": cond, "detector": det, "arm": arm, "threshold": th[det], **{f"pooled_{k}": v for k, v in fs.items()},
                        "event_worlds_alarms": fs_ev["alarms"], "event_worlds_idle_min": fs_ev["idle_min"],
                        "stationary_alarms": fs_st["alarms"], "stationary_idle_min": fs_st["idle_min"],
                        "class": classify_fa(fs)})
        sens_rows.append({"condition": cond, "detector": det, "arm": arm, "reference": REFERENCE[regime] + "/orig", **se,
                          "retention_ci95": json.dumps(se.get("retention_ci95")), "loss_pp_ci95": json.dumps(se.get("loss_pp_ci95")),
                          "class": classify_sens(se)})
    S._csv(out / "gate_a_fa_exposure.csv", fa_rows)
    S._csv(out / "gate_a_sensitivity.csv", sens_rows)
    index = {(r["condition"], r["detector"], r["arm"]): r for r in fa_rows}
    sidx = {(r["condition"], r["detector"], r["arm"]): r for r in sens_rows}
    worst = {"pass": 0, "uncertain": 1, "fail": 2}
    for cond in CONDITIONS:
        for det in ("orig", "comp", "prior_regression_control"):
            if (cond, det, "A") not in index:
                continue
            fa_c = max((index[(cond, det, a.id)]["class"] for a in GATE_ARMS), key=worst.get)
            se_c = max((sidx[(cond, det, a.id)]["class"] for a in GATE_ARMS), key=worst.get)
            cost_ok = all(cost.get((cond, "orig" if det.startswith("prior") else det, a.id), 0) <= CONDITIONS[cond][1] + 1e-6 for a in GATE_ARMS)
            overall = "pass" if fa_c == se_c == "pass" and cost_ok else ("fail" if "fail" in (fa_c, se_c) or not cost_ok else "uncertain")
            qual.append({"condition": cond, "detector": det, "false_alarm": fa_c, "sensitivity": se_c,
                         "cost_within_cap": cost_ok, "qualified": overall,
                         "fa_rate_A": index[(cond, det, "A")]["pooled_rate_per_min"], "fa_ub_A": index[(cond, det, "A")]["pooled_ub95_used_per_min"],
                         "fa_rate_B": index[(cond, det, "B")]["pooled_rate_per_min"], "fa_ub_B": index[(cond, det, "B")]["pooled_ub95_used_per_min"]})
    S._csv(out / "gate_a_qualification.csv", qual)
    # The study's operating point is the production detector at the nominal condition; the
    # compensated detector is a remedy that is adopted only if it qualifies as well.
    def q_of(det):
        return {q["condition"]: q["qualified"] for q in qual if q["detector"] == det}
    qo, qc = q_of("orig"), q_of("comp")
    decision = {
        "nominal_production_detector_qualified": qo.get("nominal") == "pass",
        "nominal_compensated_detector_qualified": qc.get("nominal") == "pass",
        "production_detector": {k: [c for c, v in qo.items() if v == k] for k in ("pass", "uncertain", "fail")},
        "compensated_detector": {k: [c for c, v in qc.items() if v == k] for k in ("pass", "uncertain", "fail")},
        "rule": "production detector fails nominal -> stop expanded runs; stress-only failures -> proceed "
                "inside the qualified regime (conditions where the adopted detector passes), HOLD for broader claims",
    }
    decision["proceed"] = bool(decision["nominal_production_detector_qualified"])
    decision["adopted_detector_for_phase3"] = "orig" if decision["proceed"] else None
    decision["compensation_adopted"] = bool(decision["nominal_compensated_detector_qualified"])
    S._write(out / "gate_a_decision.json", decision)
    return {"decision": decision, "qualification": qual}


def gate_a_dev(root: Path, workers: int = 32) -> dict[str, Any]:
    """Development-only sanity check on the 40 development worlds (nothing here sets a rule)."""
    assert_fresh()
    state = make_state(root)
    raw = root / RAW / "gate_a_dev"
    res: dict[str, Any] = {}
    for cond in ("nominal", "legacy_clutter_rotation_p0.5", "lo_p0.5", "lo_zero_exact"):
        extra, budget, _ = CONDITIONS[cond]
        for det in DETECTORS:
            rows = _cell(root, state, raw, cond, "drift_dev", det, extra, budget, workers)
            z = np.array([z for r in rows for _, z, *_ in r["arms"]["A"]["looks"] if z is not None])
            pw = [rescore(r, "A", PREV_THRESHOLD_UNIFORM_N6_G180) for r in rows]
            res[f"{cond}/{det}"] = {"looks": int(z.size), "nlp_q50": float(np.quantile(z, .5)), "nlp_q99": float(np.quantile(z, .99)),
                                    "nlp_max": float(z.max()),
                                    "alarms_at_prior_threshold": int(sum(r["false_alarms"] for r in pw)),
                                    "idle_min": float(sum(r["idle_s"] for r in pw) / 60)}
    return res
