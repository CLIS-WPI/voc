"""Instrument continuous references across all 150 development worlds."""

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
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    rows = []
    for seed in range(20000, 20150):
        w = generate_world(seed, cfg, "useful")
        for name, pol, budget in (("physical", "continuous_physical", 1.0),
                                  ("budgeted", "continuous_budgeted", 0.05)):
            r = run_episode(w, cfg, pol, densities=dens, model=model,
                            budget_fraction=budget, seed=seed)
            sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            looks = len(r.decisions[r.decisions.action == "request_look"])
            req = int(r.scheduler["requested"])
            grant = int(r.scheduler["granted"])
            updates = len(r.detector_updates)
            valid = sum(u["z"] is not None for u in r.detector_updates)
            invalid = updates - valid
            opps = sum(1 for u in r.detector_updates if u["alarm"])
            rows.append({"seed": seed, "reference": name, "looks": looks,
                         "requested_slots": req, "granted_slots": grant,
                         "detector_updates": updates, "valid_observations": valid,
                         "invalid_observations": invalid,
                         "alarm_opportunities": opps,
                         "alarms": len(r.alarms_ns), "timely": sc.timely,
                         "late": sc.late, "missed": sc.missed,
                         "false_alarms": sc.false_alarms,
                         "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "continuous_validation_runs.csv", index=False)
    a = d.groupby("reference").agg(worlds=("seed", "nunique"), looks=("looks", "sum"),
                                   requested_slots=("requested_slots", "sum"),
                                   granted_slots=("granted_slots", "sum"),
                                   detector_updates=("detector_updates", "sum"),
                                   valid_observations=("valid_observations", "sum"),
                                   invalid_observations=("invalid_observations", "sum"),
                                   alarm_opportunities=("alarm_opportunities", "sum"),
                                   alarms=("alarms", "sum"), timely=("timely", "sum"),
                                   late=("late", "sum"), missed=("missed", "sum"),
                                   false_alarms=("false_alarms", "sum"),
                                   used=("used", "sum"), slots=("n_slots", "sum")).reset_index()
    a["realized_fraction"] = a.used / a.slots
    a["updates_per_world"] = a.detector_updates / a.worlds
    a["valid_fraction"] = a.valid_observations / a.detector_updates.replace(0, pd.NA)
    a.to_csv(OUT / "continuous_validation.csv", index=False)
    out = {"summary": a.to_dict("records"),
           "all_worlds_have_updates": bool((d.groupby("reference").detector_updates.min() > 0).all()),
           "all_worlds_have_valid": bool((d.groupby("reference").valid_observations.min() > 0).all())}
    (OUT / "continuous_validation.json").write_text(json.dumps(out, indent=2))
    print(a.to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "summary"}, indent=2))


if __name__ == "__main__":
    main()
