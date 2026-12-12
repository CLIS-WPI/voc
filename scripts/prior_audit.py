"""Audit whether the sequential prior changes actual fused decisions."""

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
    for seed in range(20000, 20050):
        w = generate_world(seed, cfg, "useful")
        a = run_episode(w, cfg, "fused_s2", densities=dens, model=model,
                        budget_fraction=0.05, seed=seed)
        b = run_episode(w, cfg, "fused_prior", densities=dens, model=model,
                        budget_fraction=0.05, seed=seed)
        sa = score_episode(w, a.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"])
        sb = score_episode(w, b.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"])
        cols = ["decision_ns", "action", "requested_cost", "granted_cost", "denial_reason"]
        dec_equal = a.decisions[cols].equals(b.decisions[cols])
        prior_updates = sum(1 for u in b.detector_updates if u.get("prior_logodds", 0) != 0)
        rows.append({"seed": seed, "alarms_equal": a.alarms_ns == b.alarms_ns,
                     "decisions_equal": dec_equal,
                     "timely_equal": sa.timely == sb.timely,
                     "prior_updates": prior_updates,
                     "updates_a": len(a.detector_updates),
                     "updates_b": len(b.detector_updates)})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "prior_audit.csv", index=False)
    out = {"worlds": len(d), "alarm_equality": int(d.alarms_equal.sum()),
           "decision_equality": int(d.decisions_equal.sum()),
           "timely_equality": int(d.timely_equal.sum()),
           "worlds_with_prior_applied": int((d.prior_updates > 0).sum()),
           "prior_updates": int(d.prior_updates.sum())}
    (OUT / "prior_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
