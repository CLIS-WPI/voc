"""Reconstruct the exact paired event table from frozen event-level records.

Writes diagnostics only; no simulations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"


def _key(value: str) -> int:
    return int(re.search(r"(\d+)$", str(value)).group(1))


def _outcomes(seed: int, policy: str) -> pd.DataFrame:
    run = next(STUDY.glob(f"synthetic-useful-{policy}-s{seed}-r500-*"))
    o = pd.read_parquet(run / "outcomes.parquet")
    return o[o.event_key.notna()].copy()


def main() -> int:
    out = ROOT / "artifacts" / "audit" / STUDY.name / "primary_event_table"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(5000, 5030):
        a, b = _outcomes(seed, "fused_s2"), _outcomes(seed, "fused_s2_nocomms")
        a["k"], b["k"] = a.event_key.map(_key), b.event_key.map(_key)
        m = a.merge(b, on="k", suffixes=("_fused", "_nocomms"))
        for _, r in m.iterrows():
            tf = bool(r.matched_fused and not r.late_fused)
            tn = bool(r.matched_nocomms and not r.late_nocomms)
            rows.append({
                "seed": seed, "event_index": int(r.k),
                "timely_fused": tf, "timely_nocomms": tn,
                "late_fused": bool(r.late_fused), "late_nocomms": bool(r.late_nocomms),
                "matched_fused": bool(r.matched_fused),
                "matched_nocomms": bool(r.matched_nocomms),
                "outcome": ("both" if tf and tn else "fused_only" if tf else
                            "nocomms_only" if tn else "neither"),
            })
    d = pd.DataFrame(rows)
    d.to_csv(out / "event_paired.csv", index=False)
    ct = pd.crosstab(d.timely_fused, d.timely_nocomms)
    counts = {
        "n_events": int(len(d)),
        "n_worlds_with_events": int(d.seed.nunique()),
        "both_timely": int(((d.timely_fused) & (d.timely_nocomms)).sum()),
        "fused_only": int(((d.timely_fused) & (~d.timely_nocomms)).sum()),
        "nocomms_only": int(((~d.timely_fused) & (d.timely_nocomms)).sum()),
        "neither": int(((~d.timely_fused) & (~d.timely_nocomms)).sum()),
        "fused_timely": int(d.timely_fused.sum()),
        "nocomms_timely": int(d.timely_nocomms.sum()),
    }
    assert counts["both_timely"] + counts["fused_only"] == counts["fused_timely"]
    assert counts["both_timely"] + counts["nocomms_only"] == counts["nocomms_timely"]
    assert counts["both_timely"] + counts["fused_only"] + counts["nocomms_only"] + counts["neither"] == len(d)
    pd.DataFrame([counts]).to_csv(out / "paired_contingency.csv", index=False)
    g = d.groupby("seed").agg(n=("event_index", "size"),
                              timely_fused=("timely_fused", "sum"),
                              timely_nocomms=("timely_nocomms", "sum"))
    g["difference"] = g.timely_fused - g.timely_nocomms
    g.to_csv(out / "world_clusters.csv")
    (out / "paired_contingency.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
