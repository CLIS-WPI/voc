"""Development-only comparison of candidate schedulers.

Uses validation seeds 2000-2009.  It does not touch the confirmatory test seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
POLICIES = ["periodic", "traffic_only", "s0_decusum", "fused_s2",
            "fused_s2_nocomms", "oracle", "oracle_v2", "bayes_adaptive",
            "voi_scheduling", "predictive_reservation", "comm_de_cusum",
            "bayes_voi"]


def main() -> int:
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    frozen = json.loads((STUDY / "study" / "frozen_plan.json").read_text())
    cfg["scheduler"]["decusum_A"] = float(frozen["parameters"]["decusum_A"])
    model, densities = studies._load_assets(STUDY)
    out = ROOT / "artifacts" / "audit" / STUDY.name / "algorithms"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(2000, 2010):
        world = generate_world(seed, cfg, "useful")
        for pol in POLICIES:
            base = "fused_s2" if pol == "fused_s2_nocomms" else pol
            r = run_episode(world, cfg, base, densities=densities, model=model,
                            budget_fraction=0.05, seed=seed,
                            comms_enabled=not pol.endswith("_nocomms"))
            sc = score_episode(world, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            rows.append({
                "seed": seed, "policy": pol, "n_eligible": sc.n_eligible,
                "timely": sc.timely, "late": sc.late, "missed": sc.missed,
                "p_fail": sc.p_fail, "false_alarms": sc.false_alarms,
                "idle_s": sc.idle_s, "used": r.scheduler["used"],
                "n_slots": r.scheduler["n_slots"],
                "realized_fraction": r.scheduler["realized_fraction"],
                "granted": r.scheduler["granted"],
                "requested": r.scheduler["requested"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "candidate_runs.csv", index=False)
    agg = df.groupby("policy").agg(
        worlds=("seed", "nunique"), events=("n_eligible", "sum"),
        timely=("timely", "sum"), late=("late", "sum"),
        missed=("missed", "sum"), false_alarms=("false_alarms", "sum"),
        idle_s=("idle_s", "sum"), used=("used", "sum"),
        slots=("n_slots", "sum"), granted=("granted", "sum"),
        requested=("requested", "sum")).reset_index()
    agg["p_fail"] = (agg.late + agg.missed) / agg.events.replace(0, pd.NA)
    agg["realized_fraction"] = agg.used / agg.slots
    agg.to_csv(out / "candidate_summary.csv", index=False)
    print(agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
