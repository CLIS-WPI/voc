"""Development-only 100+ event evaluation on fresh seeds."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode
from isaclab import policies

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root_cause import ContinuousPolicy
policies.POLICIES.setdefault("oracle_continuous", ContinuousPolicy)
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    policies_to_run = ["oracle_continuous", "periodic", "de_cusum_corrected",
                       "s0_decusum", "fused_s2", "fused_s2_nocomms",
                       "oracle_v2", "fused_prior"]
    rows = []
    for seed in range(20000, 20150):
        w = generate_world(seed, cfg, "useful")
        for pol in policies_to_run:
            base = "fused_s2" if pol.endswith("_nocomms") else pol
            r = run_episode(w, cfg, base, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed,
                            comms_enabled=not pol.endswith("_nocomms"))
            sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            rows.append({"seed": seed, "policy": pol, "sham": False,
                         "n_eligible": sc.n_eligible, "timely": sc.timely,
                         "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"],
                         "excluded_events": sc.excluded_events})
        # S09 sham-trigger control: frequency/burst preserving, onset-disrupted.
        ws = studies._stress_world(w, "sham_cue", seed, cfg)
        r = run_episode(ws, cfg, "fused_s2", densities=dens, model=model,
                        budget_fraction=0.05, seed=seed)
        sc = score_episode(ws, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"])
        rows.append({"seed": seed, "policy": "fused_sham", "sham": True,
                     "n_eligible": sc.n_eligible, "timely": sc.timely,
                     "late": sc.late, "missed": sc.missed,
                     "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                     "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"],
                     "excluded_events": sc.excluded_events})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "dev_100_event_runs.csv", index=False)
    a = d.groupby("policy").agg(worlds=("seed", "nunique"), events=("n_eligible", "sum"),
                                timely=("timely", "sum"), late=("late", "sum"),
                                missed=("missed", "sum"), false_alarms=("false_alarms", "sum"),
                                idle_s=("idle_s", "sum"), used=("used", "sum"),
                                slots=("n_slots", "sum")).reset_index()
    a["p_fail"] = (a.late + a.missed) / a.events.replace(0, np.nan)
    a["realized_fraction"] = a.used / a.slots
    a.to_csv(OUT / "dev_100_event_comparison.csv", index=False)
    print("events", int(d.n_eligible.sum()))
    print(a.to_string(index=False))


if __name__ == "__main__":
    main()
