"""Stage `mechanism`: what the ledgers measure about A vs N5_G140 discordant events and about the age/shuffled/fixed arms.

Descriptive only. Bins are fixed in advance (below) and never searched. Nothing here is a test of a hypothesis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import audit_lib as L

D = Path("/audit/derived")
OUT = Path("/audit")
A_BINS = [0, 45, 90, 135, 1e9]          # onset phase relative to A's previous look completion (max gap 180 ms)
N_BINS = [0, 35, 70, 105, 1e9]          # same, N5_G140 (max gap 140 ms)
T_BINS = [0, 10, 20, 30, 1e9]           # seconds since warm-up end
COHORTS = {"final": "final", "secondary": "sec_zero", "tuning": "tune_sensing"}   # sensing-only arms ignore forecasts: one law suffices


def binlab(x: float, edges: list[float]) -> str:
    if not np.isfinite(x):
        return "no_prior_look"
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= x < hi:
            return f"[{lo:g},{hi:g})" if hi < 1e8 else f"[{lo:g},inf)"
    return "?"


def load(cohort: str):
    ev = L.read_csv(D / f"event_{cohort}.csv")
    mech = L.read_csv(D / f"mech_events_{cohort}.csv")
    feat = {}
    for r in mech:
        feat[(r["arm"], int(r["seed"]), int(r["event"]))] = r
    return ev, feat


def fnum(x: str) -> float:
    return float("nan") if x in ("", "nan") else float(x)


def main() -> None:
    rows: list[dict[str, Any]] = []
    pooled: list[dict] = []
    for name, cohort in COHORTS.items():
        ev, feat = load(cohort)
        for r in ev:
            a, n = r["A"], r["N5_G140"]
            f_a = feat[("A", int(r["seed"]), int(r["event"]))]
            f_n = feat[("N5_G140", int(r["seed"]), int(r["event"]))]
            pooled.append({"cohort": name, "seed": int(r["seed"]), "event": int(r["event"]), "A": a, "N5": n,
                           "first_event": int(r["event"]) == 0, "since_warmup_s": fnum(f_a["since_warmup_s"]),
                           "phaseA": fnum(f_a["phase_ms"]), "phaseN": fnum(f_n["phase_ms"]),
                           "looksA": int(f_a["looks_in_window"]), "looksN": int(f_n["looks_in_window"]),
                           "scoredA": int(f_a["scored_in_window"]), "scoredN": int(f_n["scored_in_window"]),
                           "invalidA": int(f_a["invalid_in_window"]), "invalidN": int(f_n["invalid_in_window"]),
                           "marginA": fnum(f_a["z_margin"]), "marginN": fnum(f_n["z_margin"]),
                           "priorAlarmA": int(f_a["alarm_in_prior_1s"]), "priorAlarmN": int(f_n["alarm_in_prior_1s"])})
    groups = {"final": ["final"], "secondary": ["secondary"], "tuning": ["tuning"], "final+secondary": ["final", "secondary"]}
    covs = {
        "event position": lambda p: "first event in world" if p["first_event"] else "later event",
        "time since warm-up (s)": lambda p: binlab(p["since_warmup_s"], T_BINS),
        "onset phase after A's previous look (ms)": lambda p: binlab(p["phaseA"], A_BINS),
        "onset phase after N5_G140's previous look (ms)": lambda p: binlab(p["phaseN"], N_BINS),
        "N5_G140 looks completed in the 200 ms window": lambda p: str(min(p["looksN"], 4)),
        "A looks completed in the 200 ms window": lambda p: str(min(p["looksA"], 4)),
        "own prior alarm within 1 s before onset (A / N5)": lambda p: f"A={min(p['priorAlarmA'], 1)} N5={min(p['priorAlarmN'], 1)}",
    }
    for gname, members in groups.items():
        sub = [p for p in pooled if p["cohort"] in members]
        for cname, fn in covs.items():
            bins: dict[str, list[dict]] = {}
            for p in sub:
                bins.setdefault(fn(p), []).append(p)
            for b in sorted(bins):
                ps = bins[b]
                a_only = sum(1 for p in ps if p["A"] == "timely" and p["N5"] != "timely")
                n_only = sum(1 for p in ps if p["N5"] == "timely" and p["A"] != "timely")
                rows.append({"group": gname, "covariate": cname, "bin": b, "events": len(ps), "A_timely": sum(p["A"] == "timely" for p in ps),
                             "N5_timely": sum(p["N5"] == "timely" for p in ps), "A_only_timely": a_only, "N5_only_timely": n_only,
                             "net_A_minus_N5": a_only - n_only, "pp_A_minus_N5": 100.0 * (a_only - n_only) / len(ps),
                             "N5_missed_when_A_timely": sum(1 for p in ps if p["A"] == "timely" and p["N5"] == "missed"),
                             "N5_late_when_A_timely": sum(1 for p in ps if p["A"] == "timely" and p["N5"] == "late"),
                             "A_missed_when_N5_timely": sum(1 for p in ps if p["N5"] == "timely" and p["A"] == "missed"),
                             "A_late_when_N5_timely": sum(1 for p in ps if p["N5"] == "timely" and p["A"] == "late")})
    L.write_csv(OUT / "mechanism_discordance.csv", rows)
    # discordant-event signal margins: how close each arm's best in-window look was to its threshold
    marg = []
    for gname, members in groups.items():
        sub = [p for p in pooled if p["cohort"] in members]
        for lab, sel in (("A timely, N5 not", lambda p: p["A"] == "timely" and p["N5"] != "timely"),
                         ("N5 timely, A not", lambda p: p["N5"] == "timely" and p["A"] != "timely"),
                         ("both timely", lambda p: p["A"] == "timely" and p["N5"] == "timely"),
                         ("neither timely", lambda p: p["A"] != "timely" and p["N5"] != "timely")):
            ps = [p for p in sub if sel(p)]
            mA = np.array([p["marginA"] for p in ps]); mN = np.array([p["marginN"] for p in ps])
            marg.append({"group": gname, "class": lab, "events": len(ps),
                         "A_looks_in_window_mean": float(np.mean([p["looksA"] for p in ps])) if ps else np.nan,
                         "N5_looks_in_window_mean": float(np.mean([p["looksN"] for p in ps])) if ps else np.nan,
                         "A_invalid_looks_mean": float(np.mean([p["invalidA"] for p in ps])) if ps else np.nan,
                         "N5_invalid_looks_mean": float(np.mean([p["invalidN"] for p in ps])) if ps else np.nan,
                         "A_z_margin_median": float(np.nanmedian(mA)) if np.isfinite(mA).any() else np.nan,
                         "N5_z_margin_median": float(np.nanmedian(mN)) if np.isfinite(mN).any() else np.nan,
                         "A_phase_median_ms": float(np.nanmedian([p["phaseA"] for p in ps])) if ps else np.nan,
                         "N5_phase_median_ms": float(np.nanmedian([p["phaseN"] for p in ps])) if ps else np.nan})
    L.write_csv(OUT / "mechanism_margins.csv", marg)
    # schedule and resource summary of A and N5_G140 per cohort, from the look ledgers
    sched = []
    for name, cohort in COHORTS.items():
        led = L.read_csv(D / f"mech_ledger_{cohort}.csv")
        wa = {(r["arm"], r["seed"]): r for r in L.read_csv(D / f"world_arm_{cohort}.csv") if r["arm"] in ("A", "N5_G140")}
        for arm in ("A", "N5_G140"):
            ls = [r for r in led if r["arm"] == arm]
            ws = [wa[(arm, r["seed"])] for r in ls]
            ev_w = [int(w["eligible"]) for w in ws]
            cost = np.array([float(w["realized_fraction"]) for w in ws]) * 100
            has = np.array(ev_w) > 0
            sched.append({"cohort": name, "arm": arm, "worlds": len(ls), "threshold": float(ws[0]["threshold"]),
                          "looks_per_world": float(np.mean([int(r["looks"]) for r in ls])),
                          "mean_gap_between_looks_ms": float(np.nanmean([fnum(r["mean_gap_ms"]) for r in ls])),
                          "mean_samples_per_look": float(np.nanmean([fnum(r["mean_samples"]) for r in ls])),
                          "requested_slots_per_world": float(np.mean([int(r["requested"]) for r in ls])),
                          "granted_slots_per_world": float(np.mean([int(r["granted"]) for r in ls])),
                          "looks_with_denied_slots_per_world": float(np.mean([int(r["denied_looks"]) for r in ls])),
                          "busy_wasted_per_world": float(np.mean([int(r["busy_wasted"]) for r in ls])),
                          "realized_cost_pct_all_worlds": float(cost.mean()),
                          "realized_cost_pct_event_bearing_worlds": float(cost[has].mean()),
                          "realized_cost_pct_empty_worlds": float(cost[~has].mean()),
                          "false_alarms_per_world": float(np.mean([int(w["false_alarms"]) for w in ws]))})
    L.write_csv(OUT / "mechanism_schedule.csv", sched)
    print(json.dumps({"events_pooled": len(pooled)}))


if __name__ == "__main__":
    main()
