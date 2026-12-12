"""Section 4 manipulation checks on development seed 2005."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import forecast_series, run_episode
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def metrics(cfg, w, model, dens):
    r = run_episode(w, cfg, "fused_s2", densities=dens, model=model,
                    budget_fraction=0.05, seed=w.seed)
    sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                       cfg["study"]["warmup_s"])
    p, age, _ = forecast_series(w, model, cfg)
    warm = int(cfg["study"]["warmup_s"] * 1e9)
    idx = int(warm // (10 * 1_000_000))
    return {"packets": len(w.packets), "commands": len(w.commands),
            "events": len(w.events), "mean_forecast": float(np.mean(p[idx:])),
            "requests": int(r.scheduler["requested"]), "alarms": len(r.alarms_ns),
            "timely": int(sc.timely), "late": int(sc.late), "missed": int(sc.missed),
            "false_alarms": int(sc.false_alarms),
            "mean_z": float(np.mean([u["z"] for u in r.detector_updates
                                     if u["z"] is not None])) if any(
                u["z"] is not None for u in r.detector_updates) else float("nan")}


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    seed = 2001
    base_world = generate_world(seed, cfg, "useful")
    base = metrics(cfg, base_world, model, dens)
    rows = []
    for scenario in ("stale_cues", "shuffled_cues", "misassociation", "silent_motion",
                     "false_commands", "clock_drift", "burst_loss",
                     "correlated_loss", "sham_cue", "new_device"):
        w = studies._stress_world(base_world, scenario, seed, cfg)
        m = metrics(cfg, w, model, dens)
        rows.append({"scenario": scenario, "seed": seed, "kind": "stress",
                     **{f"base_{k}": v for k, v in base.items()},
                     **{f"intervened_{k}": v for k, v in m.items()},
                     "changed_packets": m["packets"] != base["packets"],
                     "changed_forecast": abs(m["mean_forecast"] - base["mean_forecast"]) > 1e-12,
                     "changed_decisions": m["requests"] != base["requests"],
                     "changed_outcomes": (m["timely"], m["late"], m["missed"]) !=
                                         (base["timely"], base["late"], base["missed"]),
                     "changed_detector": not np.isclose(m["mean_z"], base["mean_z"],
                                                        equal_nan=True)})
    # Direct S01/S02/S08 interventions.
    for name, c2 in (
        ("network_delay_200ms", {**copy.deepcopy(cfg)}),
        ("load_0.95", {**copy.deepcopy(cfg)}),
        ("snr_-10db", {**copy.deepcopy(cfg)}),
    ):
        if name.startswith("network"):
            c2["traffic"]["delay_ms"] = 200.0
        elif name.startswith("load"):
            c2["traffic"]["load_multiplier"] = 0.95
        else:
            c2["radio"]["snr_db"] = -10.0
        w = generate_world(seed, c2, "useful")
        m = metrics(c2, w, model, dens)
        rows.append({"scenario": name, "seed": seed, "kind": "config",
                     **{f"base_{k}": v for k, v in base.items()},
                     **{f"intervened_{k}": v for k, v in m.items()},
                     "changed_packets": False,
                     "changed_forecast": abs(m["mean_forecast"] - base["mean_forecast"]) > 1e-12,
                     "changed_decisions": m["requests"] != base["requests"],
                     "changed_outcomes": (m["timely"], m["late"], m["missed"]) !=
                                         (base["timely"], base["late"], base["missed"]),
                     "changed_detector": not np.isclose(m["mean_z"], base["mean_z"],
                                                        equal_nan=True)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "manipulation_checks.csv", index=False)
    print(df[["scenario", "changed_packets", "changed_forecast", "changed_decisions",
              "changed_outcomes"]].to_string(index=False))


if __name__ == "__main__":
    main()
