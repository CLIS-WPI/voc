"""Development-only joint acquisition-duration and detector study.

Durations are varied by burst length at a fixed 6 ms sample spacing. Densities
are refit on training seeds for each duration; thresholds are selected only on
validation seeds. No confirmatory test seed is used.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import collect_density_scores, run_episode
from isaclab.metrics import score_episode
from isaclab.radio import fit_score_densities

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
DURATIONS = [(10, 3), (20, 4), (33, 7), (50, 9), (66, 12), (100, 17)]
GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]


def _cfg_for(look_slots: int):
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    frozen = json.loads((STUDY / "study" / "frozen_plan.json").read_text())
    cfg["scheduler"]["decusum_A"] = float(frozen["parameters"]["decusum_A"])
    cfg["scheduler"]["burst_length"] = int(look_slots)
    cfg["scheduler"]["burst_spacing_slots"] = 12
    cfg["radio"]["symbols_per_look"] = int(look_slots)
    cfg["radio"]["symbol_spacing_slots"] = 12
    return cfg


def _fit_density(cfg):
    pos, neg = [], []
    for seed in range(1000, 1010):
        w = generate_world(seed, cfg, "useful")
        p, n = collect_density_scores(w, cfg)
        pos.extend(p)
        neg.extend(n)
    return fit_score_densities(np.asarray(pos), np.asarray(neg))


def _aggregate(rows):
    return {
        "worlds": len(rows), "events": int(sum(r["n_eligible"] for r in rows)),
        "timely": int(sum(r["timely"] for r in rows)),
        "late": int(sum(r["late"] for r in rows)),
        "missed": int(sum(r["missed"] for r in rows)),
        "false_alarms": int(sum(r["false_alarms"] for r in rows)),
        "idle_s": float(sum(r["idle_s"] for r in rows)),
        "used": int(sum(r["used"] for r in rows)),
        "slots": int(sum(r["n_slots"] for r in rows)),
        "usable_event_windows": int(sum(r["usable_event_windows"] for r in rows)),
    }


def _run(cfg, seed, policy, densities, model, A):
    c = copy.deepcopy(cfg)
    c["scheduler"]["decusum_A"] = float(A)
    w = generate_world(seed, c, "useful")
    r = run_episode(w, c, policy, densities=densities, model=model,
                    budget_fraction=0.05, seed=seed)
    s = score_episode(w, r.alarms_ns, c["scheduler"]["deadline_ms"],
                      c["study"]["warmup_s"])
    warm = c["study"]["warmup_s"] * 1e9
    deadline_ms = c["scheduler"]["deadline_ms"]
    usable = 0
    for e in w.events:
        if e["onset_ns"] < warm:
            continue
        if any(e["onset_ns"] <= u["time_ns"] <= e["onset_ns"] + deadline_ms * 1e6
               and u["n_samples"] >= 2 for u in r.detector_updates):
            usable += 1
    return {"seed": seed, "policy": policy, **s.to_dict(),
            "used": r.scheduler["used"], "n_slots": r.scheduler["n_slots"],
            "usable_event_windows": usable}


def _select(cfg, densities, model, policy):
    rows = []
    for A in GRID:
        rr = []
        for seed in range(2000, 2006):
            rr.append(_run(cfg, seed, policy, densities, model, A))
        agg = _aggregate(rr)
        agg["A"] = A
        agg["fa_rate"] = agg["false_alarms"] / (agg["idle_s"] / 60.0) if agg["idle_s"] else np.nan
        rows.append(agg)
    ok = [r for r in rows if np.isfinite(r["fa_rate"]) and r["fa_rate"] <= 1.0]
    best = min(ok or rows, key=lambda r: (r["p_fail"] if "p_fail" in r else
                                          (r["late"] + r["missed"]) / max(r["events"], 1)))
    return float(best["A"]), rows


def main() -> int:
    out = ROOT / "artifacts" / "audit" / STUDY.name / "joint_duration"
    out.mkdir(parents=True, exist_ok=True)
    model, base_dens = studies._load_assets(STUDY)
    thresholds, results, assets = [], [], {}
    for target, L in DURATIONS:
        cfg = _cfg_for(L)
        dens = _fit_density(cfg)
        actual_ms = (L - 1) * 6.0
        assets[str(target)] = {"target_ms": target, "look_slots": L,
                               "actual_span_ms": actual_ms,
                               "sample_spacing_ms": 6.0,
                               "coherent_gain_db_vs_12": 10 * np.log10(L / 12.0),
                               "doppler_resolution_hz": 1000.0 / actual_ms if actual_ms else None,
                               "densities": dens}
        for policy in ("fused_s2", "fused_prior"):
            A, grid = _select(cfg, dens, model, policy)
            thresholds.append({"target_ms": target, "look_slots": L,
                               "policy": policy, "selected_A": A,
                               "actual_span_ms": actual_ms,
                               "coherent_gain_db_vs_12": 10 * np.log10(L / 12.0),
                               "doppler_resolution_hz": 1000.0 / actual_ms if actual_ms else None})
            rows = [_run(cfg, seed, policy, dens, model, A) for seed in range(2000, 2010)]
            agg = _aggregate(rows)
            agg.update({"target_ms": target, "look_slots": L, "policy": policy,
                        "selected_A": A, "actual_span_ms": actual_ms,
                        "coherent_gain_db_vs_12": 10 * np.log10(L / 12.0),
                        "doppler_resolution_hz": 1000.0 / actual_ms if actual_ms else None,
                        "p_fail": (agg["late"] + agg["missed"]) / max(agg["events"], 1),
                        "p_usable_window": agg["usable_event_windows"] / max(agg["events"], 1),
                        "realized_fraction": agg["used"] / max(agg["slots"], 1)})
            results.append(agg)
            pd.DataFrame(grid).to_csv(out / f"threshold_grid_{target}_{policy}.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "selected_thresholds.csv", index=False)
    pd.DataFrame(results).to_csv(out / "duration_comparison.csv", index=False)
    (out / "duration_assets.json").write_text(json.dumps(assets, indent=2))
    # Separate scheduling-only comparison at the current 66 ms duration, using
    # the same development seeds and the frozen conventional detector.
    cfg = _cfg_for(12)
    rows = []
    for pol in ("fused_s2", "fused_s2_nocomms", "s0_decusum"):
        base = "fused_s2" if pol == "fused_s2_nocomms" else pol
        rr = []
        for seed in range(2000, 2010):
            r = _run(cfg, seed, base, base_dens, model, 8.0)
            r["policy"] = pol
            rr.append(r)
        agg = _aggregate(rr); agg["policy"] = pol
        agg["p_fail"] = (agg["late"] + agg["missed"]) / max(agg["events"], 1)
        agg["realized_fraction"] = agg["used"] / max(agg["slots"], 1)
        rows.append(agg)
    pd.DataFrame(rows).to_csv(out / "scheduling_only_development.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
