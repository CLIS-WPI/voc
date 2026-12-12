"""Compare recovery/cooldown/fallback/burst semantics on development seeds."""

from __future__ import annotations

import copy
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
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    cases = {
        "s0_cooldown250_gap180": ("s0_decusum", {}),
        "s0_cooldown0_gap180": ("s0_decusum", {"burst_cooldown_ms": 0.0}),
        "s0_cooldown250_gap500": ("s0_decusum", {"max_gap_ms": 500.0}),
        "s0_burst1": ("s0_decusum", {"burst_length": 1}),
        "corrected": ("de_cusum_corrected", {}),
        "fused": ("fused_s2", {}),
    }
    rows = []
    for seed in range(2000, 2010):
        w = generate_world(seed, cfg, "useful")
        for name, (pol, over) in cases.items():
            c = copy.deepcopy(cfg)
            c["scheduler"].update(over)
            r = run_episode(w, c, pol, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed)
            sc = score_episode(w, r.alarms_ns, c["scheduler"]["deadline_ms"],
                               c["study"]["warmup_s"])
            t = sorted(int(x) for x in r.decisions[r.decisions.action == "request_look"].decision_ns) if "action" in r.decisions else []
            gaps = list(pd.Series(t).diff().dropna()) if t else []
            rows.append({"seed": seed, "case": name, "n_eligible": sc.n_eligible,
                         "timely": sc.timely, "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms, "idle_s": sc.idle_s,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"],
                         "median_gap_ms": float(pd.Series(gaps).median() / 1e6) if gaps else None})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "scheduler_semantics_runs.csv", index=False)
    a = d.groupby("case").agg(worlds=("seed", "nunique"), events=("n_eligible", "sum"),
                              timely=("timely", "sum"), late=("late", "sum"),
                              missed=("missed", "sum"), false_alarms=("false_alarms", "sum"),
                              idle_s=("idle_s", "sum"), used=("used", "sum"),
                              slots=("n_slots", "sum"),
                              median_gap_ms=("median_gap_ms", "median")).reset_index()
    a["p_fail"] = (a.late + a.missed) / a.events.replace(0, pd.NA)
    a["realized_fraction"] = a.used / a.slots
    a.to_csv(OUT / "scheduler_semantics.csv", index=False)
    print(a.to_string(index=False))


if __name__ == "__main__":
    main()
