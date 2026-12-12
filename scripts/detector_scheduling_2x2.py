"""Section 5 exploratory 2x2: scheduling vs detector communication input."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"
ARMS = {"A_radio_sched_radio_det": "fused_s2_nocomms",
        "B_comm_sched_radio_det": "fused_s2",
        "C_radio_sched_comm_det": "fused_prior_nocomms",
        "D_comm_sched_comm_det": "fused_prior"}
FIXED = {"fixed_radio_det": "fixed_burst", "fixed_comm_det": "fixed_burst_prior"}


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    rows = []
    for seed in range(2000, 2010):
        w = generate_world(seed, cfg, "useful")
        for arm, pol in {**ARMS, **FIXED}.items():
            base = "fused_s2" if pol.endswith("_nocomms") else pol
            r = run_episode(w, cfg, base, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed,
                            comms_enabled=not pol.endswith("_nocomms"))
            sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            rows.append({"seed": seed, "arm": arm, "n_eligible": sc.n_eligible,
                         "timely": sc.timely, "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "detector_scheduling_2x2_runs.csv", index=False)
    a = d.groupby("arm").agg(worlds=("seed", "nunique"), events=("n_eligible", "sum"),
                             timely=("timely", "sum"), late=("late", "sum"),
                             missed=("missed", "sum"), false_alarms=("false_alarms", "sum"),
                             idle_s=("idle_s", "sum"), used=("used", "sum"),
                             slots=("n_slots", "sum")).reset_index()
    a["p_fail"] = (a.late + a.missed) / a.events.replace(0, pd.NA)
    a["realized_fraction"] = a.used / a.slots
    a.to_csv(OUT / "detector_scheduling_2x2.csv", index=False)
    print(a.to_string(index=False))


if __name__ == "__main__":
    main()
