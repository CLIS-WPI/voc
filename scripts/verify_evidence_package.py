"""Verify a frozen evidence package from packaged per-run records.

Usage:
    python3 verify_package.py [package_dir]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(cond: bool, msg: str, out: list[str]) -> None:
    if not cond:
        out.append(msg)


def rows_from_manifests(pkg: Path) -> pd.DataFrame:
    recs = []
    with (pkg / "data" / "run_manifests.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            m = x["metrics"]
            sc, sch = m["score"], m["scheduler"]
            recs.append({
                "run_id": m["run_id"], "policy": m["policy"], "seed": int(m["seed"]),
                "cue_mode": m["cue_mode"], "budget_fraction": float(m["budget_fraction"]),
                "n_eligible": int(sc["n_eligible"]), "timely": int(sc["timely"]),
                "late": int(sc["late"]), "missed": int(sc["missed"]),
                "idle_s": float(sc["idle_s"]), "false_alarms": int(sc["false_alarms"]),
                "p_fail": float(sc["p_fail"]) if sc["n_eligible"] else np.nan,
                "used": int(sch["used"]), "n_slots": int(sch["n_slots"]),
                "realized_fraction": float(sch["realized_fraction"]),
                "status": x["status"].get("status"),
            })
    return pd.DataFrame(recs)


def paired_boot(a, b, groups, n=10000, seed=12345):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b, groups = a[valid], b[valid], np.asarray(groups)[valid]
    uniq = list(dict.fromkeys(groups.tolist()))
    idx = {g: np.where(groups == g)[0] for g in uniq}
    diffs = a - b
    stats = np.empty(n)
    for i in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        stats[i] = np.mean(np.concatenate([diffs[idx[g]] for g in pick]))
    return (float(np.mean(diffs)), float(np.percentile(stats, 2.5)),
            float(np.percentile(stats, 97.5)), int(len(diffs)))


def pooled_boot(rows: pd.DataFrame, a: str, b: str, n=10000, seed=12345):
    rng = np.random.default_rng(seed)
    seeds = sorted(rows.seed.unique())
    idx = {s: rows.index[rows.seed == s].to_numpy() for s in seeds}
    stats = []
    for _ in range(n):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        d = pd.concat([rows.loc[idx[s]] for s in pick], ignore_index=True)
        aa, bb = d[d.policy == a], d[d.policy == b]
        da, db = aa.n_eligible.sum(), bb.n_eligible.sum()
        if da and db:
            stats.append((1 - aa.timely.sum() / da) - (1 - bb.timely.sum() / db))
    aa, bb = rows[rows.policy == a], rows[rows.policy == b]
    est = (1 - aa.timely.sum() / aa.n_eligible.sum()) - \
          (1 - bb.timely.sum() / bb.n_eligible.sum())
    return float(est), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main(arg: str | None = None) -> int:
    pkg = Path(arg).resolve() if arg else Path(__file__).resolve().parent
    errors: list[str] = []
    for line in (pkg / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        check(sha(pkg / rel) == h, f"checksum mismatch: {rel}", errors)

    rec = rows_from_manifests(pkg)
    check(len(rec) == 1080, f"expected 1080 runs, got {len(rec)}", errors)
    check(rec.run_id.nunique() == 1080, "run IDs are not unique", errors)
    check((rec.status == "COMPLETE").all(), "not all runs are COMPLETE", errors)

    comp = pd.read_csv(pkg / "data" / "policy_comparisons.csv")
    primary = pd.read_csv(pkg / "tables" / "table_primary.csv")
    d = rec[(rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.05) &
            rec.policy.isin(["fused_s2", "fused_s2_nocomms"])]
    a = d[d.policy == "fused_s2"].sort_values("seed")
    b = d[d.policy == "fused_s2_nocomms"].sort_values("seed")
    check(list(a.seed) == list(b.seed), "primary pairs are misaligned", errors)
    pa, pb, ps = a.p_fail.to_numpy(), b.p_fail.to_numpy(), a.seed.to_numpy()
    valid = np.isfinite(pa) & np.isfinite(pb)
    diff, lo, hi, n = paired_boot(pa[valid], pb[valid], ps[valid])
    p = comp[(comp.comparison == "fused_vs_nocomms") &
             np.isclose(comp.budget_fraction, 0.05)].iloc[0]
    check(abs(diff - p.difference_world_mean) < 1e-12, "world-mean difference mismatch", errors)
    check(abs(lo - p.ci_low_world_mean) < 1e-9 and abs(hi - p.ci_high_world_mean) < 1e-9,
          "world-mean CI mismatch", errors)
    check(n == 23 and int(p.n_paired_worlds) == 23, "paired-world count mismatch", errors)
    pe, plo, phi = pooled_boot(d, "fused_s2", "fused_s2_nocomms")
    check(abs(pe - p.difference_event_weighted) < 1e-12, "pooled difference mismatch", errors)
    check(abs(plo - p.ci_low_event_weighted) < 1e-9 and
          abs(phi - p.ci_high_event_weighted) < 1e-9, "pooled CI mismatch", errors)
    check(int(primary.loc[0, "fused_timely"]) == int(a.timely.sum()), "primary timely mismatch", errors)
    check(int(primary.loc[0, "no_comms_timely"]) == int(b.timely.sum()), "primary no-comms mismatch", errors)

    fa = pd.read_csv(pkg / "data" / "false_alarm_bounds.csv")
    for pol in ("fused_s2", "fused_s2_nocomms"):
        d = rec[(rec.policy == pol) & (rec.cue_mode == "useful") &
                np.isclose(rec.budget_fraction, 0.05)]
        f = fa[(fa.policy == pol) & np.isclose(fa.budget_fraction, 0.05)].iloc[0]
        idle_min = d.idle_s.sum() / 60.0
        k = int(d.false_alarms.sum())
        check(abs(idle_min - f.idle_min) < 1e-12, f"{pol} idle mismatch", errors)
        check(k == int(f.false_alarms), f"{pol} false-alarm mismatch", errors)
        upper = 0.5 * chi2.ppf(0.95, 2 * (k + 1)) / idle_min
        check(abs(upper - f.upper_95_per_min) < 1e-12, f"{pol} FA upper mismatch", errors)

    world = pd.read_csv(pkg / "data" / "world_reconciliation.csv")
    w = world[(world.comparison == "fused_vs_nocomms") &
              np.isclose(world.budget_fraction, 0.05)]
    check(len(w) == 30, "world reconciliation does not have 30 rows", errors)
    check((w.inclusion_status == "included").sum() == 23, "world inclusion count mismatch", errors)
    check((w.inclusion_status == "no_eligible_events").sum() == 7, "event-free count mismatch", errors)
    check(w.n_eligible.sum() == 24, "eligible-event total mismatch", errors)

    od = json.loads((pkg / "data" / "oracle_diagnosis.json").read_text())
    check(od["event_worlds"] == 23 and od["events"] == 24, "oracle world/event count mismatch", errors)
    check(od["timely"] == 0 and od["late"] == 10 and od["missed"] == 14,
          "oracle outcome totals mismatch", errors)
    check(od["events_covered_by_a_look"] == 24, "oracle coverage mismatch", errors)

    result = {
        "package": str(pkg), "files": int(len((pkg / "SHA256SUMS").read_text().splitlines())),
        "runs": int(len(rec)), "primary_world_mean": diff, "primary_ci": [lo, hi],
        "pooled": pe, "pooled_ci": [plo, phi], "errors": errors,
        "ok": not errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
