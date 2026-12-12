"""Conditional detector calibration by realized sample count and gaps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    rows = []
    for seed in range(2000, 2010):
        w = generate_world(seed, cfg, "useful")
        r = run_episode(w, cfg, "fused_s2", densities=dens, model=model,
                        budget_fraction=0.05, seed=seed, comms_enabled=False)
        for u in r.detector_updates:
            if u["z"] is None:
                continue
            rows.append({"seed": seed, "n_samples": u["n_samples"],
                         "max_gap_ns": u["max_gap_ns"], "z": u["z"],
                         "W_after": u["W_after"]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "detector_mask_updates.csv", index=False)
    g = d.groupby("n_samples").agg(updates=("z", "size"), mean_z=("z", "mean"),
                                   sd_z=("z", "std"), p05=("z", lambda x: float(np.quantile(x, .05))),
                                   p95=("z", lambda x: float(np.quantile(x, .95))),
                                   median_gap_ms=("max_gap_ns", lambda x: float(np.nanmedian(x) / 1e6))).reset_index()
    g.to_csv(OUT / "detector_mask_calibration.csv", index=False)
    summary = {"updates": len(d), "n_samples_values": sorted(d.n_samples.unique().tolist()),
               "global_density": dens, "conditional": g.to_dict("records"),
               "max_gap_ms_range": [float(d.max_gap_ns.min() / 1e6), float(d.max_gap_ns.max() / 1e6)]}
    (OUT / "detector_mask_summary.json").write_text(json.dumps(summary, indent=2))
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
