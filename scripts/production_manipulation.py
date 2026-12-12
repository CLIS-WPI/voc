"""Verify manipulations through the production sensitivity/stress runners."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from isaclab import studies
from isaclab.config import load_config

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    frozen = json.loads((STUDY / "study" / "frozen_plan.json").read_text())
    cfg["scheduler"]["decusum_A"] = float(frozen["parameters"]["decusum_A"])
    model, dens = studies._load_assets(STUDY)
    from isaclab.experiment import Assets
    assets = Assets(model=model, densities=dens, model_hash=frozen["model_hash"],
                    train_worlds=[], validation_worlds=[], dataset_meta={},
                    calibration={}, forecast_validation={}, density_meta={})
    seed = 2001
    plan = dict(frozen["plan"])
    plan["sensitivity_seeds"] = [seed]
    plan["stress_seeds"] = [seed]
    plan["sensitivity"] = {
        "lead_ms": [0.0], "network_delay_ms": [200.0], "loss_fraction": [0.0],
        "snr_db": [-10.0], "load_fraction": [0.95], "devices": [5],
        "budgets": [0.05],
    }
    plan["stress"] = ["stale_cues", "shuffled_cues", "misassociation", "silent_motion",
                      "false_commands", "clock_drift", "burst_loss",
                      "correlated_loss", "sham_cue", "new_device"]
    runner = studies.StudyRunner(ROOT, cfg, "production-manipulation")
    runner.attach(assets)
    sens = studies.run_sensitivity(ROOT, STUDY.name, cfg, plan, runner, assets)
    stress = studies.run_stress(ROOT, STUDY.name, cfg, plan, runner, assets)
    pd.DataFrame(sens).to_csv(OUT / "production_sensitivity.csv", index=False)
    pd.DataFrame(stress).to_csv(OUT / "production_stress.csv", index=False)
    checks = {
        "sensitivity_rows": len(sens),
        "stress_rows": len(stress),
        "delay_rows": sum(r.get("gate_tag") == "sensitivity-delay" for r in sens),
        "load_rows": sum(r.get("gate_tag") == "sensitivity-load" for r in sens),
        "snr_rows": sum(r.get("gate_tag") == "sensitivity-snr" for r in sens),
        "misassociation_rows": sum(r.get("x_scenario") == "misassociation" for r in stress),
        "false_command_rows": sum(r.get("x_scenario") == "false_commands" for r in stress),
        "correlated_loss_rows": sum(r.get("x_scenario") == "correlated_loss" for r in stress),
        "sham_cue_rows": sum(r.get("x_scenario") == "sham_cue" for r in stress),
    }
    out = {"ok": all(v > 0 for v in checks.values()), "checks": checks}
    (OUT / "production_manipulation_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
