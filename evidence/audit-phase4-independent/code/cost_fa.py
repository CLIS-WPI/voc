"""Stage `cost_fa`: realized scheduling cost, direct cost-match test per contrast, and false-alarm upper bounds per arm.

Cost = 100 * mean over ALL worlds of the realized slot fraction (the quantity the original package matched on).
Direct match: |dcost| <= 0.1 pp AND |dcost| <= 5 % of the comparator's cost.
FA bound: one-sided 95 % upper limit of the alarm rate per idle minute = max(Garwood Poisson, world-cluster bootstrap 95th percentile); pass if <= 1 / min.
Communication, forecasting and compute cost are NOT observed in the saved records and are therefore not part of "cost" here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import audit_lib as L

D = Path("/audit/derived")
OUT = Path("/audit")
SEED = 20261223
COHORTS = {"final": "final-jitter", "sec_zero": "sec-zero", "sec_const100": "sec-const100", "sec_two_state": "sec-two_state"}


def main() -> None:
    cost_rows, fa_rows = [], []
    per: dict[str, dict[str, dict[str, float]]] = {}
    for cohort in COHORTS:
        wa = L.read_csv(D / f"world_arm_{cohort}.csv")
        arms = sorted({r["arm"] for r in wa})
        seeds = sorted({int(r["seed"]) for r in wa})
        pos = {s: i for i, s in enumerate(seeds)}
        idx = L.boot_index(len(seeds), SEED + len(seeds))
        per[cohort] = {}
        for arm in arms:
            rows = [r for r in wa if r["arm"] == arm]
            real = np.zeros(len(seeds)); gr = np.zeros(len(seeds)); fa = np.zeros(len(seeds)); idle = np.zeros(len(seeds))
            for r in rows:
                i = pos[int(r["seed"])]
                real[i] = float(r["realized_fraction"]); gr[i] = float(r["granted_fraction"]); fa[i] = float(r["false_alarms"]); idle[i] = float(r["idle_s"])
            L.require_complete(wa, seeds, arm)
            cost = 100.0 * real.mean()
            cb = 100.0 * real[idx].mean(1)
            k, mins = int(fa.sum()), float(idle.sum()) / 60.0
            rb = fa[idx].sum(1) / (idle[idx].sum(1) / 60.0)
            gar, bt = L.poisson_ub(k, mins), float(np.quantile(rb, 0.95))
            per[cohort][arm] = {"cost_pct": cost}
            cost_rows.append({"cohort": cohort, "arm": arm, "worlds": len(seeds), "cost_pct": cost, "cost_ci95_low": float(np.quantile(cb, .025)),
                              "cost_ci95_high": float(np.quantile(cb, .975)), "granted_pct": 100.0 * gr.mean()})
            fa_rows.append({"cohort": cohort, "arm": arm, "false_alarms": k, "idle_min": mins, "fa_rate_per_min": k / mins,
                            "garwood_ub_95": gar, "cluster_boot_ub_95": bt, "fa_bound_per_min": max(gar, bt), "within_1_per_min": max(gar, bt) <= 1.0})
    L.write_csv(OUT / "cost_by_arm.csv", cost_rows)
    L.write_csv(OUT / "fa_bounds.csv", fa_rows)
    # direct match for every contrast in paired_contrasts.csv (event weighting only, one row per cohort/comparator/candidate)
    match, seen = [], set()
    for r in L.read_csv(OUT / "paired_contrasts.csv"):
        c = r["cohort"]
        if c not in per or r["weighting"] != "event-weighted":
            continue
        key = (c, r["comparator"], r["candidate"])
        if key in seen or r["comparator"] not in per[c] or r["candidate"] not in per[c]:
            continue
        seen.add(key)
        cc, cd = per[c][r["comparator"]]["cost_pct"], per[c][r["candidate"]]["cost_pct"]
        match.append({"cohort": c, "contrast_id": r["contrast_id"], "comparator": r["comparator"], "candidate": r["candidate"],
                      "cost_comparator_pct": cc, "cost_candidate_pct": cd, "dcost_pp": cd - cc, "dcost_rel": (cd - cc) / cc,
                      "matched_direct": bool(abs(cd - cc) <= 0.1 and abs(cd - cc) <= 0.05 * cc), "V_pp": r["V_pp"]})
    L.write_csv(OUT / "cost_matching.csv", match)
    for m in match:
        print(f"{m['cohort']:14s}{m['contrast_id']:5s}{m['comparator']:>9s}->{m['candidate']:9s} {m['cost_comparator_pct']:.3f} {m['cost_candidate_pct']:.3f} d={m['dcost_pp']:+.3f} rel={m['dcost_rel']:+.3f} matched={m['matched_direct']}")
    for f in fa_rows:
        if f["cohort"] == "final":
            print(f"FA {f['arm']:9s} k={f['false_alarms']:4d} min={f['idle_min']:.1f} rate={f['fa_rate_per_min']:.4f} bound={f['fa_bound_per_min']:.4f} ok={f['within_1_per_min']}")


if __name__ == "__main__":
    main()
