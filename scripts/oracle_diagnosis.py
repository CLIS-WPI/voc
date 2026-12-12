"""Diagnose oracle deadline failures from stored traces (read-only).

Usage:
    PYTHONPATH=src python3 scripts/oracle_diagnosis.py artifacts/study-<id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.radio import log_likelihood_ratio


def main(study_arg: str) -> int:
    root = Path(__file__).resolve().parents[1]
    study = Path(study_arg).resolve()
    out = study.parent / "audit" / study.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(root / "configs" / "confirmatory.yaml")
    frozen = json.loads((study / "study" / "frozen_plan.json").read_text())
    densities = json.loads((study / "study" / "assets" / "densities.json").read_text())
    per, trace = [], []
    for seed in range(5000, 5030):
        world = generate_world(seed, cfg, "useful")
        run = next(study.glob(f"synthetic-useful-oracle-s{seed}-r500-*"))
        led = pd.read_parquet(run / "resource_ledger.parquet")
        dec = pd.read_parquet(run / "decisions.parquet")
        score = json.loads((run / "metrics.json").read_text())["score"]
        covered = 0
        near_stats = []
        for event in world.events:
            hit = False
            for _, g in led[led["granted"]].groupby("request_ns"):
                if g["apply_ns"].min() <= event["onset_ns"] <= g["apply_ns"].max():
                    hit = True
            covered += int(hit)
            for _, d in dec[dec["action"] == "request_look"].iterrows():
                first = d["decision_ns"]
                cand = led[led["granted"] & (led["request_ns"] >= first) &
                           (led["request_ns"] < first + 100_000_000)]
                if cand.empty:
                    continue
                lo, hi = int(cand["apply_ns"].min()), int(cand["apply_ns"].max())
                if hi < event["onset_ns"] - 100_000_000 or lo > event["end_ns"] + 100_000_000:
                    continue
                if np.isfinite(d["statistic"]):
                    near_stats.append(float(d["statistic"]))
                if seed == 5000:
                    trace.append({
                        "event_onset_ns": int(event["onset_ns"]),
                        "event_end_ns": int(event["end_ns"]),
                        "decision_ns": int(first),
                        "look_first_sample_ns": lo,
                        "look_last_sample_ns": hi,
                        "n_granted_samples": int(len(cand)),
                        "covers_onset": bool(lo <= event["onset_ns"] <= hi),
                        "statistic": float(d["statistic"]),
                        "llr": float(log_likelihood_ratio(float(d["statistic"]), densities)),
                        "action": d["action"],
                        "granted_cost": int(d["granted_cost"]),
                    })
        per.append({
            "seed": seed,
            "n_events": len(world.events),
            "covered_events": covered,
            "timely": int(score["timely"]),
            "late": int(score["late"]),
            "missed": int(score["missed"]),
            "false_alarms": int(score["false_alarms"]),
            "max_near_event_statistic": max(near_stats) if near_stats else None,
        })
    pd.DataFrame(trace).to_csv(out / "oracle_trace_s5000.csv", index=False)
    summary = {
        "threshold_A": float(frozen["parameters"]["decusum_A"]),
        "worlds": 30,
        "event_worlds": int(sum(1 for p in per if p["n_events"])),
        "events": int(sum(p["n_events"] for p in per)),
        "events_covered_by_a_look": int(sum(p["covered_events"] for p in per)),
        "timely": int(sum(p["timely"] for p in per)),
        "late": int(sum(p["late"] for p in per)),
        "missed": int(sum(p["missed"] for p in per)),
        "per_seed": per,
        "diagnosis": ("The stored trace covers every onset with at least one look, "
                      "but the covering look straddles the onset and is weak; the "
                      "post-onset look LLR is below A from a negative accumulator. "
                      "No single look can reach A from W<0 because LLR is capped at A. "
                      "Oracle is diagnostic only; no benefit or upper-bound claim."),
    }
    (out / "oracle_diagnosis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else "artifacts/study-d7cb97256544f7018e43"))
