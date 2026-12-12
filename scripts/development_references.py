"""D01 development-only reference comparison; no test seeds."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode
from isaclab import policies
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root_cause import ContinuousPolicy, PreOnsetOracle

policies.POLICIES.setdefault("oracle_continuous", ContinuousPolicy)
policies.POLICIES.setdefault("oracle_pre_onset", PreOnsetOracle)
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs/confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    rows = []
    for seed in range(2000, 2010):
        w = generate_world(seed, cfg, "useful")
        for pol in ("periodic", "randomized", "fixed_burst", "s0_decusum",
                    "fused_s2", "fused_s2_nocomms", "oracle", "oracle_v2",
                    "oracle_pre_onset", "oracle_continuous", "fused_prior"):
            base = "fused_s2" if pol == "fused_s2_nocomms" else pol
            r = run_episode(w, cfg, base, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed,
                            comms_enabled=not pol.endswith("_nocomms"))
            sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            rows.append({"seed": seed, "policy": pol, "n_eligible": sc.n_eligible,
                         "timely": sc.timely, "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"]})
        for pol, tag in (("oracle", "unconstrained_oracle"), ("fused_s2", "unconstrained_fused")):
            r = run_episode(w, cfg, pol, densities=dens, model=model,
                            budget_fraction=1.0, seed=seed)
            sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            rows.append({"seed": seed, "policy": tag, "n_eligible": sc.n_eligible,
                         "timely": sc.timely, "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"]})
        c0 = copy.deepcopy(cfg); c0["time"]["proc_delay_slots"] = 0
        r = run_episode(w, c0, "oracle", densities=dens, model=model,
                        budget_fraction=0.05, seed=seed)
        sc = score_episode(w, r.alarms_ns, c0["scheduler"]["deadline_ms"],
                           c0["study"]["warmup_s"])
        rows.append({"seed": seed, "policy": "zero_processing_oracle",
                     "n_eligible": sc.n_eligible, "timely": sc.timely,
                     "late": sc.late, "missed": sc.missed,
                     "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                     "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "development_reference_runs.csv", index=False)
    agg = df.groupby("policy").agg(worlds=("seed", "nunique"),
        events=("n_eligible", "sum"), timely=("timely", "sum"),
        late=("late", "sum"), missed=("missed", "sum"),
        false_alarms=("false_alarms", "sum"), idle_s=("idle_s", "sum"),
        used=("used", "sum"), slots=("n_slots", "sum")).reset_index()
    agg["p_fail"] = (agg.late + agg.missed) / agg.events.replace(0, np.nan)
    agg["realized_fraction"] = agg.used / agg.slots
    agg.to_csv(OUT / "development_reference_comparison.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
