"""Recompute policy comparisons and a per-world reconciliation from stored runs.

This script is read-only with respect to the study directory.  It writes an audit
package under artifacts/audit/<study_id>/.

Usage:
    PYTHONPATH=src python3 scripts/audit_study.py artifacts/study-<id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab.metrics import equal_cost_ok, poisson_upper_rate
from isaclab.statistics import paired_cluster_bootstrap


PAIRS = {
    "fused_vs_nocomms": ("fused_s2", "fused_s2_nocomms"),
    "fused_vs_s0": ("fused_s2", "s0_decusum"),
}
BUDGETS = (0.025, 0.05)
CUE = "useful"
BOOT = 10000
SEED = 12345


def _run(study: Path, cue: str, policy: str, seed: int, budget: float) -> Path | None:
    hits = sorted(study.glob(f"synthetic-{cue}-{policy}-s{seed}-r{round(budget * 10000)}-*"))
    return hits[0] if hits else None


def _metrics(run: Path | None) -> dict | None:
    if run is None:
        return None
    m = json.loads((run / "metrics.json").read_text())
    man = json.loads((run / "manifest.json").read_text())
    score = m["score"]
    sched = m["scheduler"]
    return {
        "run_id": m["run_id"],
        "policy": m["policy"],
        "seed": int(m["seed"]),
        "cue_mode": m["cue_mode"],
        "budget_fraction": float(m["budget_fraction"]),
        "world_hash": man.get("world_exogenous_hash"),
        "n_eligible": int(score["n_eligible"]),
        "timely": int(score["timely"]),
        "late": int(score["late"]),
        "missed": int(score["missed"]),
        "early": int(score["early"]),
        "duplicate": int(score["duplicate"]),
        "idle_s": float(score["idle_s"]),
        "false_alarms": int(score["false_alarms"]),
        "p_fail": float(score["p_fail"]) if score["n_eligible"] else float("nan"),
        "realized_cost": float(sched["realized_fraction"]),
        "used": int(sched["used"]),
        "n_slots": int(sched["n_slots"]),
        "granted": int(sched["granted"]),
        "requested": int(sched["requested"]),
        "status": json.loads((run / "status.json").read_text()).get("status"),
    }


def _pooled_diff(rows: pd.DataFrame, a: str, b: str, n_boot: int = BOOT,
                 seed: int = SEED) -> dict:
    """Cluster bootstrap of pooled event-weighted failure difference a-b."""
    rng = np.random.default_rng(seed)
    seeds = sorted(rows["seed"].unique())
    idx = {s: rows.index[rows["seed"] == s].to_numpy() for s in seeds}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        parts = [rows.loc[idx[s]] for s in pick]
        d = pd.concat(parts, ignore_index=True)
        aa = d[d["policy"] == a]
        bb = d[d["policy"] == b]
        dena, denb = aa["n_eligible"].sum(), bb["n_eligible"].sum()
        if dena == 0 or denb == 0:
            continue
        stats.append((1.0 - aa["timely"].sum() / dena) -
                     (1.0 - bb["timely"].sum() / denb))
    stats = np.asarray(stats)
    aa = rows[rows["policy"] == a]
    bb = rows[rows["policy"] == b]
    est = (1.0 - aa["timely"].sum() / aa["n_eligible"].sum()) - \
          (1.0 - bb["timely"].sum() / bb["n_eligible"].sum())
    return {
        "difference_event_weighted": float(est),
        "ci_low_event_weighted": float(np.percentile(stats, 2.5)),
        "ci_high_event_weighted": float(np.percentile(stats, 97.5)),
        "n_resamples": int(len(stats)),
    }


def main(study_arg: str) -> int:
    study = Path(study_arg).resolve()
    out = study.parent / "audit" / study.name
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in range(5000, 5030):
        for budget in BUDGETS:
            for comp, (a, b) in PAIRS.items():
                ma = _metrics(_run(study, CUE, a, seed, budget))
                mb = _metrics(_run(study, CUE, b, seed, budget))
                if ma is None or mb is None:
                    rows.append({"seed": seed, "budget_fraction": budget,
                                 "comparison": comp, "policy_a": a, "policy_b": b,
                                 "inclusion_status": "missing_run"})
                    continue
                reasons = []
                if ma["status"] != "COMPLETE" or mb["status"] != "COMPLETE":
                    reasons.append("incomplete_run")
                if ma["world_hash"] != mb["world_hash"]:
                    reasons.append("world_hash_mismatch")
                if ma["n_eligible"] != mb["n_eligible"]:
                    reasons.append("event_count_mismatch")
                if ma["n_eligible"] == 0:
                    reasons.append("no_eligible_events")
                status = "included" if not reasons else ";".join(reasons)
                rows.append({
                    "seed": seed, "budget_fraction": budget,
                    "comparison": comp, "policy_a": a, "policy_b": b,
                    "run_id_a": ma["run_id"], "run_id_b": mb["run_id"],
                    "n_eligible": ma["n_eligible"],
                    "timely_a": ma["timely"], "timely_b": mb["timely"],
                    "late_a": ma["late"], "late_b": mb["late"],
                    "missed_a": ma["missed"], "missed_b": mb["missed"],
                    "idle_s_a": ma["idle_s"], "idle_s_b": mb["idle_s"],
                    "false_alarms_a": ma["false_alarms"],
                    "false_alarms_b": mb["false_alarms"],
                    "realized_cost_a": ma["realized_cost"],
                    "realized_cost_b": mb["realized_cost"],
                    "used_a": ma["used"], "used_b": mb["used"],
                    "n_slots_a": ma["n_slots"], "n_slots_b": mb["n_slots"],
                    "p_fail_a_world": ma["p_fail"], "p_fail_b_world": mb["p_fail"],
                    "difference_world": ma["p_fail"] - mb["p_fail"],
                    "world_hash_match": ma["world_hash"] == mb["world_hash"],
                    "inclusion_status": status,
                })
    world = pd.DataFrame(rows)
    world.to_csv(out / "world_reconciliation.csv", index=False)

    comparisons = []
    for comp, (a, b) in PAIRS.items():
        for budget in BUDGETS:
            d = world[(world["comparison"] == comp) &
                      np.isclose(world["budget_fraction"], budget)]
            valid = d[d["inclusion_status"] != "missing_run"].copy()
            paired = d[d["inclusion_status"] == "included"].copy()
            # Long rows for absolute rates and cost/FA aggregation.
            long = []
            for side, pol in (("a", a), ("b", b)):
                long.append(pd.DataFrame({
                    "seed": valid["seed"], "policy": pol,
                    "budget_fraction": valid["budget_fraction"],
                    "n_eligible": valid["n_eligible"],
                    "timely": valid[f"timely_{side}"], "late": valid[f"late_{side}"],
                    "missed": valid[f"missed_{side}"],
                    "idle_s": valid[f"idle_s_{side}"],
                    "false_alarms": valid[f"false_alarms_{side}"],
                    "realized_cost": valid[f"realized_cost_{side}"],
                    "p_fail_world": valid[f"p_fail_{side}_world"],
                }))
            ldf = pd.concat(long, ignore_index=True)
            aa, bb = ldf[ldf.policy == a], ldf[ldf.policy == b]
            event_a = 1.0 - aa["timely"].sum() / aa["n_eligible"].sum()
            event_b = 1.0 - bb["timely"].sum() / bb["n_eligible"].sum()
            world_a = paired[f"p_fail_a_world"].mean()
            world_b = paired[f"p_fail_b_world"].mean()
            boot = paired_cluster_bootstrap(
                paired["p_fail_a_world"].to_numpy(float),
                paired["p_fail_b_world"].to_numpy(float),
                paired["seed"].to_numpy(), n_resamples=BOOT, seed=SEED)
            pool = _pooled_diff(ldf, a, b)
            cost_a = aa["realized_cost"].mean()
            cost_b = bb["realized_cost"].mean()
            comparisons.append({
                "comparison": comp, "policy_a": a, "policy_b": b,
                "cue_mode": CUE, "budget_fraction": budget,
                "n_planned_worlds": 30,
                "n_valid_pairs": int(len(valid)),
                "n_paired_worlds": int(len(paired)),
                "n_excluded_no_events": int((d["inclusion_status"] == "no_eligible_events").sum()),
                "n_missing_or_invalid": int((d["inclusion_status"] == "missing_run").sum()),
                "events_total": int(aa["n_eligible"].sum()),
                "p_fail_a_event_weighted": float(event_a),
                "p_fail_b_event_weighted": float(event_b),
                "difference_event_weighted": float(event_a - event_b),
                "ci_low_event_weighted": pool["ci_low_event_weighted"],
                "ci_high_event_weighted": pool["ci_high_event_weighted"],
                "p_fail_a_world_mean": float(world_a),
                "p_fail_b_world_mean": float(world_b),
                "difference_world_mean": float(world_a - world_b),
                "ci_low_world_mean": boot["ci_low"],
                "ci_high_world_mean": boot["ci_high"],
                "p_two_sided_approx_world_mean": boot.get("p_two_sided_approx"),
                "n_boot": BOOT, "bootstrap_unit": "whole world seed",
                "cost_a_mean": float(cost_a), "cost_b_mean": float(cost_b),
                "cost_difference": float(cost_a - cost_b),
                "cost_unit": "used resource elements / eligible resource elements",
                "cost_equal_tolerance_0.1pp": bool(equal_cost_ok(cost_a, cost_b, 0.1)),
            })
    pd.DataFrame(comparisons).to_csv(out / "policy_comparisons.csv", index=False)

    fa = []
    for budget in BUDGETS:
        for pol in ("fused_s2", "fused_s2_nocomms", "s0_decusum",
                    "traffic_only", "periodic", "oracle"):
            d = world[(world["comparison"] == "fused_vs_nocomms") &
                      np.isclose(world["budget_fraction"], budget)]
            # uses the same run data regardless of comparison label
            run_rows = []
            for seed in range(5000, 5030):
                m = _metrics(_run(study, CUE, pol, seed, budget))
                if m is not None:
                    run_rows.append(m)
            r = pd.DataFrame(run_rows)
            idle_min = r["idle_s"].sum() / 60.0
            k = int(r["false_alarms"].sum())
            fa.append({"policy": pol, "budget_fraction": budget,
                       "false_alarms": k, "idle_s": float(r["idle_s"].sum()),
                       "idle_min": float(idle_min),
                       "point_rate_per_min": float(k / idle_min) if idle_min else float("nan"),
                       "upper_95_per_min": poisson_upper_rate(k, idle_min),
                       "runs": int(len(r))})
    pd.DataFrame(fa).to_csv(out / "false_alarm_bounds.csv", index=False)

    summary = {
        "study_id": study.name,
        "source": str(study),
        "cue_mode": CUE,
        "budgets": list(BUDGETS),
        "comparisons": comparisons,
        "inclusion_counts": world["inclusion_status"].value_counts().to_dict(),
        "note": ("fused_s2_nocomms is the stored ablation run; it was verified "
                 "to equal s0_decusum exactly at the episode level."),
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else "artifacts/study-d7cb97256544f7018e43"))
