"""Section 1: reconstruct historical records and flag discrepancies.

Read-only with respect to the historical study.  Writes evidence CSVs only.
"""

from __future__ import annotations

import copy
import json
import re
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


def _key(x):
    return int(re.search(r"(\d+)$", str(x)).group(1))


def _load_outcomes(seed, pol, budget="500"):
    run = next(STUDY.glob(f"synthetic-useful-{pol}-s{seed}-r{budget}-*"))
    o = pd.read_parquet(run / "outcomes.parquet")
    return o[o.event_key.notna()].set_index(o[o.event_key.notna()].event_key.map(_key))


def main() -> int:
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    frozen = json.loads((STUDY / "study" / "frozen_plan.json").read_text())
    cfg["scheduler"]["decusum_A"] = float(frozen["parameters"]["decusum_A"])
    model, dens = studies._load_assets(STUDY)

    # H01/H02: one row per world and the exact event pairs.
    world_rows, pair_rows = [], []
    for seed in range(5000, 5030):
        w = generate_world(seed, cfg, "useful")
        rows = {}
        for pol in ("fused_s2", "fused_s2_nocomms", "s0_decusum"):
            run = next(STUDY.glob(f"synthetic-useful-{pol}-s{seed}-r500-*"))
            m = json.loads((run / "metrics.json").read_text())
            rows[pol] = {"timely": m["score"]["timely"], "late": m["score"]["late"],
                         "missed": m["score"]["missed"], "idle_s": m["score"]["idle_s"],
                         "cost": m["scheduler"]["realized_fraction"],
                         "n_eligible": m["score"]["n_eligible"]}
        world_rows.append({
            "seed": seed, "n_world_events": len(w.events),
            "n_eligible": rows["fused_s2"]["n_eligible"],
            "event_free": rows["fused_s2"]["n_eligible"] == 0,
            "fused_timely": rows["fused_s2"]["timely"],
            "nocomms_timely": rows["fused_s2_nocomms"]["timely"],
            "fused_late": rows["fused_s2"]["late"],
            "nocomms_late": rows["fused_s2_nocomms"]["late"],
            "fused_missed": rows["fused_s2"]["missed"],
            "nocomms_missed": rows["fused_s2_nocomms"]["missed"],
            "idle_s": rows["fused_s2"]["idle_s"],
            "fused_cost": rows["fused_s2"]["cost"],
            "nocomms_cost": rows["fused_s2_nocomms"]["cost"],
        })
        a, b = _load_outcomes(seed, "fused_s2"), _load_outcomes(seed, "fused_s2_nocomms")
        for k in sorted(set(a.index) & set(b.index)):
            ta = bool(a.loc[k, "matched"] and not a.loc[k, "late"])
            tb = bool(b.loc[k, "matched"] and not b.loc[k, "late"])
            pair_rows.append({"seed": seed, "event_index": int(k),
                              "timely_fused": ta, "timely_nocomms": tb,
                              "late_fused": bool(a.loc[k, "late"]),
                              "late_nocomms": bool(b.loc[k, "late"]),
                              "outcome": ("both" if ta and tb else "fused_only" if ta
                                          else "nocomms_only" if tb else "neither")})
    world = pd.DataFrame(world_rows)
    pairs = pd.DataFrame(pair_rows)
    world.to_csv(OUT / "worlds_historical.csv", index=False)
    pairs.to_csv(OUT / "event_pairs.csv", index=False)
    table = pd.DataFrame([{
        "n": len(pairs), "both": int((pairs.timely_fused & pairs.timely_nocomms).sum()),
        "fused_only": int((pairs.timely_fused & ~pairs.timely_nocomms).sum()),
        "nocomms_only": int((~pairs.timely_fused & pairs.timely_nocomms).sum()),
        "neither": int((~pairs.timely_fused & ~pairs.timely_nocomms).sum()),
        "fused_marginal": int(pairs.timely_fused.sum()),
        "nocomms_marginal": int(pairs.timely_nocomms.sum()),
    }])
    table.to_csv(OUT / "event_pairs_contingency_5pct.csv", index=False)
    assert len(pairs) == 24 and pairs.duplicated(["seed", "event_index"]).sum() == 0
    assert table.iloc[0]["both"] + table.iloc[0]["fused_only"] == 6
    assert table.iloc[0]["both"] + table.iloc[0]["nocomms_only"] == 4
    assert len(world) == 30 and int(world.event_free.sum()) == 7

    # Independent 2.5% pairwise reconstruction.
    p25 = []
    for seed in range(5000, 5030):
        a, b = _load_outcomes(seed, "fused_s2", "250"), _load_outcomes(seed, "fused_s2_nocomms", "250")
        for k in sorted(set(a.index) & set(b.index)):
            ta = bool(a.loc[k, "matched"] and not a.loc[k, "late"])
            tb = bool(b.loc[k, "matched"] and not b.loc[k, "late"])
            p25.append({"seed": seed, "event_index": int(k), "timely_fused": ta,
                        "timely_nocomms": tb})
    p25df = pd.DataFrame(p25)
    assert len(p25df) == 24 and p25df.duplicated(["seed", "event_index"]).sum() == 0
    assert int(p25df.timely_fused.sum()) == 3 and int(p25df.timely_nocomms.sum()) == 5
    p25df.to_csv(OUT / "event_pairs_2p5pct.csv", index=False)

    # H03: historical vs current diagnostic and oracle_v2, per event.
    diff_rows, summaries = [], []
    for name, pol in (("diagnostic_oracle", "oracle"), ("oracle_v2", "oracle_v2")):
        rows = []
        for seed in range(5000, 5030):
            w = generate_world(seed, cfg, "useful")
            r = run_episode(w, cfg, pol, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed)
            s = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                              cfg["study"]["warmup_s"])
            cls = {c.get("event"): (c["class"], int(c.get("alarm_ns")))
                   for c in s.classifications if "event" in c}
            rows.append({"seed": seed, "n_eligible": s.n_eligible, "timely": s.timely,
                         "late": s.late, "missed": s.missed, "alarms": r.alarms_ns,
                         "classifications": cls})
        summaries.append({"variant": name, **{k: sum(r[k] for r in rows) for k in
                         ("n_eligible", "timely", "late", "missed")}})
    # Combine historical, diagnostic and v2 classifications event by event.
    by_variant = {"diagnostic": {}, "oracle_v2": {}}
    for name, pol in (("diagnostic", "oracle"), ("oracle_v2", "oracle_v2")):
        for seed in range(5000, 5030):
            w = generate_world(seed, cfg, "useful")
            r = run_episode(w, cfg, pol, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed)
            s = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                              cfg["study"]["warmup_s"])
            cls = {c.get("event"): (c["class"], int(c.get("alarm_ns")))
                   for c in s.classifications if "event" in c}
            by_variant[name][seed] = cls
    for seed in range(5000, 5030):
        w = generate_world(seed, cfg, "useful")
        hist = _load_outcomes(seed, "oracle")
        for i, e in enumerate(w.events):
            if e["onset_ns"] < cfg["study"]["warmup_s"] * 1e9:
                continue
            h = hist.loc[i] if i in hist.index else None
            h_class = ("timely" if h is not None and h["matched"] and not h["late"]
                       else "late" if h is not None and h["late"]
                       else "missed" if h is not None else "missing")
            h_alarm = int(h["alarm_ns"]) if h is not None and pd.notna(h["alarm_ns"]) else None
            row = {"seed": seed, "event_index": i, "onset_ns": int(e["onset_ns"]),
                   "historical": h_class, "historical_alarm_ns": h_alarm}
            for label in ("diagnostic", "oracle_v2"):
                c = by_variant[label][seed].get(i)
                row[label] = c[0] if c else "missed"
                row[label + "_alarm_ns"] = c[1] if c else None
            row["changed_hist_diag"] = row["historical"] != row["diagnostic"]
            row["changed_hist_v2"] = row["historical"] != row["oracle_v2"]
            diff_rows.append(row)
    pd.DataFrame(diff_rows).to_csv(OUT / "oracle_event_diff.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "oracle_variants.csv", index=False)

    # H04: attempts, valid observations, detector updates and spacing.
    h04 = []
    for budget in (0.025, 0.05):
        ns, attempts, valid, updates, below4, diffs = [], 0, 0, 0, 0, []
        for seed in range(5000, 5030):
            w = generate_world(seed, cfg, "useful")
            r = run_episode(w, cfg, "fused_s2", densities=dens, model=model,
                            budget_fraction=budget, seed=seed, comms_enabled=False)
            ns.extend(u["n_samples"] for u in r.detector_updates)
            attempts += len(r.decisions[r.decisions.action == "request_look"])
            updates += len(r.detector_updates)
            valid += sum(u["z"] is not None for u in r.detector_updates)
            below4 += sum(u["n_samples"] < 4 for u in r.detector_updates)
            t = sorted(int(x) for x in r.decisions[r.decisions.action == "request_look"].decision_ns)
            diffs.extend(np.diff(t).tolist())
        h04.append({"budget_fraction": budget, "attempts": attempts,
                    "valid_observations": valid, "detector_updates": updates,
                    "below_four_samples": below4, "total_updates": len(ns),
                    "modal_request_spacing_ms": float(pd.Series(diffs).mode().iloc[0] / 1e6) if diffs else None,
                    "median_request_spacing_ms": float(np.median(diffs) / 1e6) if diffs else None})
    pd.DataFrame(h04).to_csv(OUT / "request_sample_reconciliation.csv", index=False)

    # H05: availability-before-observation and predictor-visible decisions.
    h05 = []
    for seed in range(5000, 5030):
        w = generate_world(seed, cfg, "useful")
        total = len(w.packets)
        bad = [p for p in w.packets if p["available_ns"] < p["observed_ns"]]
        grid_bad = [p for p in bad if (p["available_ns"] // 10_000_000) <
                    (p["observed_ns"] // 10_000_000)]
        fixed = [dict(p, available_ns=max(p["observed_ns"], p["available_ns"]))
                 for p in w.packets]
        wfix = copy.copy(w)
        wfix.packets = fixed
        p_bug, age_bug, step = forecast_series(w, model, cfg)
        p_fix, age_fix, _ = forecast_series(wfix, model, cfg)
        changed_grid = np.where(np.abs(p_bug - p_fix) > 1e-12)[0]
        tick_ns = int(cfg["time"]["tick_slots"] * w.slot_duration_ns)
        tick_times = np.arange(0, w.duration_ns, tick_ns)
        tick_idx = np.minimum(tick_times // step, len(p_bug) - 1)
        changed_ticks = int(np.sum(np.abs(p_bug[tick_idx] - p_fix[tick_idx]) > 1e-12))
        rb = run_episode(w, cfg, "fused_s2", densities=dens, model=model,
                         budget_fraction=0.05, seed=seed,
                         forecast=(p_bug, age_bug, step))
        rf = run_episode(wfix, cfg, "fused_s2", densities=dens, model=model,
                         budget_fraction=0.05, seed=seed,
                         forecast=(p_fix, age_fix, step))
        cols = ["decision_ns", "action", "requested_cost", "granted_cost", "denial_reason"]
        changed_policy_rows = int(len(rb.decisions[cols].compare(rf.decisions[cols])))
        h05.append({"seed": seed, "packets": total,
                    "availability_before_observation": len(bad),
                    "grid_visible_early": len(grid_bad),
                    "forecast_steps_changed": int(len(changed_grid)),
                    "decision_ticks_changed": changed_ticks,
                    "max_probability_change": float(np.max(np.abs(p_bug - p_fix))),
                    "policy_decision_rows_changed": changed_policy_rows,
                    "alarms_changed": int(rb.alarms_ns != rf.alarms_ns)})
    pd.DataFrame(h05).to_csv(OUT / "timestamp_reconciliation.csv", index=False)
    print("H01 worlds", len(world), "event-free", int(world.event_free.sum()))
    print("H02", table.to_dict("records")[0])
    print("H03", summaries)
    print("H04", h04)
    print("H05", pd.DataFrame(h05).sum(numeric_only=True).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
