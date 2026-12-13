"""Stage `diagnostics`: residence of offered, delivered, selected and triggering forecasts; the shuffled control; clipping.

Quantile definition: numpy 'linear' interpolation on the logged triggering placements (one row per cue-triggered look).
The analytic residence law is closed-form arithmetic on the declared queue model (no simulation is run).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import audit_lib as L

D = Path("/audit/derived")
OUT = Path("/audit")
QS = (0.10, 0.25, 0.50, 0.75, 0.90)
COHORTS = ("final", "sec_zero", "sec_const100", "sec_two_state")
ARMS = ("Himm", "H316", "H266", "H216", "H166", "H116", "AGE316", "AGE266", "AGESH266")
SLOT_MS = 0.5


def fl(x: str) -> float | None:
    return None if x in ("", "None", "nan") else float(x)


def mean_of(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows if r.get(key) not in ("", None, "nan")]
    return float(np.mean(v)) if v else float("nan")


def q(v: list[float], p: float) -> float:
    return float(np.quantile(np.asarray(v, float), p, method="linear")) if v else float("nan")


def analytic_residence(step_ms: float = 10.0, hi_ms: float = 200.0, kmax: int = 200) -> dict[str, Any]:
    """Residence of the newest-created delivered forecast when every forecast (created each 10 ms) has an independent
    U(0, 200) ms delay: forecast created k steps ago is delivered iff its delay <= k*step (probability min(1, k*step/200)); the view
    is the smallest such k; residence is then U(0, k*step)."""
    pk = [min(1.0, k * step_ms / hi_ms) for k in range(kmax)]
    probs, surv = [], 1.0
    for k in range(kmax):
        probs.append(surv * pk[k])
        surv *= 1.0 - pk[k]
    probs = np.array(probs)
    grid = np.linspace(0, hi_ms, 4001)
    cdf = np.zeros_like(grid)
    for k, w in enumerate(probs):
        if w <= 0:
            continue
        top = k * step_ms
        cdf += w * np.minimum(1.0, grid / top)
    cdf /= probs.sum()
    return {f"q{int(p * 100)}": float(np.interp(p, cdf, grid)) for p in QS} | {"mean": float(np.trapz(1 - cdf, grid))}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).statistic)


def main() -> None:
    rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {"analytic_residence_ms_jitter_keep_newest": analytic_residence()}
    for cohort in COHORTS:
        pl = L.read_csv(D / f"placements_{cohort}.csv")
        qs = L.read_csv(D / f"queue_{cohort}.csv")
        by: dict[str, list[dict]] = {}
        for r in pl:
            by.setdefault(r["arm"], []).append(r)
        for arm in ARMS:
            ps = by.get(arm, [])
            if not any(r["arm"] == arm for r in qs):
                continue
            res = [fl(r["residence_ms"]) for r in ps if fl(r["residence_ms"]) is not None]
            app = [fl(r["extra_age_ms"]) for r in ps if fl(r["extra_age_ms"]) is not None]
            fa = [fl(r["forecast_age_ms"]) for r in ps if fl(r["forecast_age_ms"]) is not None]
            sw = [fl(r["sched_wait_ms"]) for r in ps if fl(r["sched_wait_ms"]) is not None]
            rem = [fl(r["remaining_ms"]) for r in ps if fl(r["remaining_ms"]) is not None]
            qq = [r for r in qs if r["arm"] == arm]
            sumc = lambda k: int(sum(float(r[k]) for r in qq if r.get(k) not in ("", None, "nan")))
            rows.append({"cohort": cohort, "arm": arm, "triggering_placements": len(ps), "shifted": sum(r["shifted"] == "True" for r in ps),
                         **{f"residence_actual_q{int(p * 100)}_ms": q(res, p) for p in QS}, "residence_actual_mean_ms": float(np.mean(res)) if res else np.nan,
                         **{f"applied_age_q{int(p * 100)}_ms": q(app, p) for p in QS},
                         "forecast_age_q50_ms": q(fa, .5), "forecast_age_q90_ms": q(fa, .9), "sched_wait_q50_ms": q(sw, .5), "sched_wait_q90_ms": q(sw, .9),
                         "remaining_q10_ms": q(rem, .1), "remaining_min_ms": float(min(rem)) if rem else np.nan,
                         "forecasts_created": sumc("n_forecasts"), "stale_drops": sumc("n_stale_drops"),
                         "stale_drop_fraction": sumc("n_stale_drops") / max(sumc("n_forecasts"), 1),
                         "offered_delay_mean_ms": mean_of(qq, "delay_ms_mean"),
                         **{f"offered_delay_q{k}_ms": mean_of(qq, f"delay_q{k}") for k in ("0.05", "0.25", "0.5", "0.75", "0.95")},
                         "cue_triggers": sumc("pc_cue_triggers"), "skipped_remaining": sumc("pc_skipped_remaining"),
                         "skipped_timestamp": sumc("pc_skipped_timestamp"), "displaced_baseline_looks": sumc("pc_displaced_baseline")})
        # shuffled control at the decision point
        key = lambda r: (r["seed"], r["time_ns"])
        age_p = {key(r): r for r in by.get("AGE266", [])}
        sh_p = {key(r): r for r in by.get("AGESH266", [])}
        common = sorted(set(age_p) & set(sh_p))
        if common:
            a_applied = np.array([fl(age_p[k]["extra_age_ms"]) for k in common], float)
            s_applied = np.array([fl(sh_p[k]["extra_age_ms"]) for k in common], float)
            actual = np.array([fl(sh_p[k]["residence_ms"]) for k in common], float)
            ds = np.array([int(sh_p[k]["start_slot"]) - int(age_p[k]["start_slot"]) for k in common]) * SLOT_MS
            from scipy.stats import spearmanr
            all_s = np.array([fl(r["extra_age_ms"]) for r in by.get("AGESH266", []) if fl(r["extra_age_ms"]) is not None])
            all_a = np.array([fl(r["extra_age_ms"]) for r in by.get("AGE266", []) if fl(r["extra_age_ms"]) is not None])
            out[f"shuffled_control_{cohort}"] = {
                "triggers_in_both": len(common), "triggers_AGE266": len(by.get("AGE266", [])), "triggers_AGESH266": len(by.get("AGESH266", [])),
                "applied_age_equals_actual_residence_share": float(np.mean(np.isclose(s_applied, actual))),
                "spearman_applied_vs_actual": float(spearmanr(s_applied, actual).statistic),
                "AGE266_applied_equals_actual_share": float(np.mean(np.isclose(a_applied, actual))),
                "ks_applied_shuffled_vs_AGE266_all_triggers": ks(all_s, all_a),
                "ks_applied_shuffled_vs_actual_residence_matched": ks(s_applied, actual),
                "mean_abs_placement_difference_ms": float(np.mean(np.abs(ds))), "median_abs_placement_difference_ms": float(np.median(np.abs(ds))),
                "share_placements_changed_by_shuffle": float(np.mean(ds != 0)),
                "applied_quantiles_shuffled_ms": {str(p): float(np.quantile(all_s, p)) for p in QS},
                "applied_quantiles_AGE266_ms": {str(p): float(np.quantile(all_a, p)) for p in QS}}
        # corrected look vs fixed H116 placement: how different are the schedules the two policies create
        h = {key(r): r for r in by.get("H116", [])}
        com = sorted(set(age_p) & set(h))
        if com:
            d = np.array([int(age_p[k]["start_slot"]) - int(h[k]["start_slot"]) for k in com]) * SLOT_MS
            out[f"AGE266_vs_H116_placement_{cohort}"] = {"common_triggers": len(com), "median_start_difference_ms": float(np.median(d)),
                                                         "q10": float(np.quantile(d, .1)), "q90": float(np.quantile(d, .9))}
        h2 = {key(r): r for r in by.get("H266", [])}
        com2 = sorted(set(age_p) & set(h2))
        if com2:
            d2 = np.array([int(age_p[k]["start_slot"]) - int(h2[k]["start_slot"]) for k in com2]) * SLOT_MS
            out[f"AGE266_vs_H266_placement_{cohort}"] = {"common_triggers": len(com2), "median_start_difference_ms": float(np.median(d2)),
                                                         "min": float(d2.min()), "max": float(d2.max()), "share_identical": float(np.mean(d2 == 0))}
    L.write_csv(OUT / "diagnostics_residence.csv", rows)
    out["quantile_definition"] = "numpy.quantile(..., method='linear') over cue-triggered looks (one row per triggering placement)"
    out["candidate_fixed_horizons_ms"] = [316, 266, 216, 166, 116]
    out["note_candidate_range"] = "H116 is the smallest positive horizon tested; 66 ms is the aperture, so horizons below 116 ms were never evaluated."
    (OUT / "diagnostics_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("analytic") or k.startswith("shuffled_control_final")}, indent=1))


if __name__ == "__main__":
    main()
