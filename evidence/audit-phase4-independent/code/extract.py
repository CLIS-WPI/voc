"""Stage `extract`: raw per-world ledgers -> independent per-world, per-arm and per-event tables.

Every raw ledger is re-scored from its looks, its thresholds and its event times with `audit_lib.score`, and compared with
(a) the stored alarm times, (b) the stored per-world score, (c) the stored classifications. The derived tables are the
inputs of every later stage.
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

import audit_lib as L

RAW = Path("/in/raw-phase4/eval")
OUT = Path("/audit/derived")

COHORTS: dict[str, tuple[str, int, int]] = {
    "final": ("final", 62000, 62699),
    "sec_zero": ("secondary_zero", 64000, 64399),
    "sec_const100": ("secondary_const100", 64000, 64399),
    "sec_two_state": ("secondary_two_state", 64000, 64399),
    "tune_sensing": ("tune_sensing", 61000, 61599),
    "tune_jitter": ("tune_jitter", 61000, 61599),
    "tune_zero": ("tune_zero", 61000, 61599),
    "tune_const100": ("tune_const100", 61000, 61599),
    "tune_two_state": ("tune_two_state", 61000, 61599),
    "tune_age_jitter": ("tune_age_jitter", 61000, 61599),
    "tune_age_shuffled": ("tune_age_shuffled", 61000, 61599),
    "pilot_gen_continuous": ("gen_continuous", 60500, 60699),
    "pilot_gen_legacy": ("gen_legacy", 60500, 60699),
    "pilot_gen_no_forced_start": ("gen_no_forced_start", 60500, 60699),
    "pilot_queue_zero": ("queue_zero", 60500, 60699),
    "pilot_queue_const50": ("queue_const50", 60500, 60699),
    "pilot_queue_const100": ("queue_const100", 60500, 60699),
}
MECH_ARMS = ("A", "N5_G140")
PLACEMENT_ARMS = ("Himm", "H316", "H266", "H216", "H166", "H116", "AGE266", "AGE316", "AGESH266")


def _look_features(looks: list, events: list[dict], thr: float, alarms: list[int], warm: int, deadline_ns: int) -> list[dict]:
    t = np.array([int(x[0]) for x in looks], dtype=np.int64)
    z = np.array([np.nan if x[1] is None else float(x[1]) for x in looks], dtype=float)
    out = []
    for i, e in enumerate(events):
        on = e["onset_ns"]
        prev = t[t <= on]
        win = (t >= on) & (t <= on + deadline_ns)
        zw = z[win]
        zw_ok = zw[np.isfinite(zw)]
        al = np.array(alarms, dtype=np.int64)
        out.append({
            "event": i, "event_index_in_world": i, "since_warmup_s": (on - warm) / 1e9,
            "phase_ms": (on - int(prev[-1])) / 1e6 if prev.size else np.nan,
            "looks_in_window": int(win.sum()), "scored_in_window": int(zw_ok.size),
            "invalid_in_window": int(zw.size - zw_ok.size),
            "max_z_in_window": float(zw_ok.max()) if zw_ok.size else np.nan,
            "z_margin": float(zw_ok.max() - thr) if zw_ok.size else np.nan,
            "alarm_in_prior_1s": int(((al > on - 1_000_000_000) & (al <= on)).sum()),
        })
    return out


def extract_world(task: tuple[str, str, int]) -> dict[str, Any]:
    cohort, dirname, seed = task
    r = L.read_json_gz(RAW / dirname / f"seed_{seed}.json.gz")
    th = r["thresholds"]
    events = [{"onset_ns": int(e["onset_ns"]), "end_ns": int(e["end_ns"])} for e in r["events"]]
    dur, warm, ddl = int(r["duration_ns"]), int(r["warmup_ns"]), int(r["deadline_ns"])
    res: dict[str, Any] = {"cohort": cohort, "seed": int(r["seed"]), "exo": r["exogenous_hash"], "phy": r["physical_hash"],
                           "n_world_events": int(r["n_world_events"]), "n_eligible": len(events), "duration_ns": dur,
                           "warmup_ns": warm, "deadline_ns": ddl, "onsets_ns": [e["onset_ns"] for e in events],
                           "ends_ns": [e["end_ns"] for e in events], "arms": {}, "mech": {}, "placements": [], "queue": {}}
    for arm, a in r["arms"].items():
        thr = float(th[L.arm_group(arm)])
        al = L.alarm_times(a["looks"], thr)
        sc = L.score(events, al, dur, ddl / 1e6, warm / 1e9)
        stored = a["score"]
        stored_cls = {c["event"]: c["class"] for c in a["classifications"] if c["class"] in ("timely", "late")}
        mine_cls = {i: c for i, c in enumerate(sc["classes"]) if c != "missed"}
        sched = a["scheduler"]
        res["arms"][arm] = {
            "thr": thr, "classes": sc["classes"], "eligible": sc["n"], "timely": sc["timely"], "late": sc["late"],
            "missed": sc["missed"], "fa": sc["false_alarms"], "idle_s": sc["idle_s"],
            "realized": float(sched["realized_fraction"]), "granted": float(sched["granted_fraction"]),
            "n_looks": len(a["looks"]), "n_alarms": len(al),
            "ok_alarms": [int(x) for x in a["alarms_ns"]] == al,
            "ok_score": (stored["timely"], stored["late"], stored["missed"], stored["false_alarms"], stored["n_eligible"]) ==
                        (sc["timely"], sc["late"], sc["missed"], sc["false_alarms"], sc["n"])
                        and abs(stored["idle_s"] - sc["idle_s"]) < 1e-9,
            "ok_classes": stored_cls == mine_cls,
        }
        if arm in MECH_ARMS:
            led = a["look_ledger"]
            res["mech"][arm] = {
                "features": _look_features(a["looks"], events, thr, al, warm, ddl),
                "ledger_n": len(led), "ledger_denied": sum(1 for x in led if x.get("denied")),
                "ledger_busy_wasted": sum(int(x.get("busy_wasted") or 0) for x in led),
                "ledger_shared": sum(int(x.get("shared") or 0) for x in led),
                "ledger_granted": sum(int(x.get("granted") or 0) for x in led),
                "ledger_requested": sum(int(x.get("requested") or 0) for x in led),
                "looks_t": [int(x[0]) for x in a["looks"]],
                "looks_n": [int(x[2]) for x in a["looks"]],
            }
        if arm in PLACEMENT_ARMS:
            for p in a["placements"]:
                if p.get("trigger"):
                    res["placements"].append({"arm": arm, "time_ns": p.get("time_ns"), "residence_ms": p.get("residence_ms"),
                                              "forecast_age_ms": p.get("forecast_age_ms"),
                                              "cue_age_ms": None if p.get("cue_age_s") is None else 1e3 * p["cue_age_s"],
                                              "reason": p.get("reason"), "shifted": p.get("shifted"),
                                              "remaining_ms": p.get("remaining_ms"), "start_slot": p.get("start_slot"),
                                          "extra_age_ms": p.get("extra_age_ms"), "sched_wait_ms": p.get("sched_wait_ms"),
                                          "h_base_ms": p.get("h_base_ms"), "forecast_id": p.get("forecast_id"),
                                          "age_mode": p.get("age_mode"), "enqueued_ns": p.get("enqueued_ns"),
                                          "delivered_ns": p.get("delivered_ns")})
            res["queue"][arm] = {"queue": a.get("queue_stats"), "policy": a.get("policy_counters")}
    return res


def run(workers: int = 40) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(c, d, s) for c, (d, a, b) in COHORTS.items() for s in range(a, b + 1)]
    with Pool(workers) as pool:
        rows = pool.map(extract_world, tasks, chunksize=4)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["cohort"], []).append(r)
    summary: dict[str, Any] = {}
    for cohort, rs in by.items():
        rs.sort(key=lambda r: r["seed"])
        arms = list(rs[0]["arms"])
        wa, ev_rows, wrows = [], [], []
        for r in rs:
            wrows.append({"cohort": cohort, "seed": r["seed"], "eligible": r["n_eligible"], "n_world_events": r["n_world_events"],
                          "exogenous_hash": r["exo"], "physical_hash": r["phy"],
                          "idle_s": r["arms"][arms[0]]["idle_s"]})
            for a in arms:
                x = r["arms"][a]
                wa.append({"cohort": cohort, "seed": r["seed"], "arm": a, "eligible": x["eligible"], "timely": x["timely"],
                           "late": x["late"], "missed": x["missed"], "false_alarms": x["fa"], "idle_s": x["idle_s"],
                           "realized_fraction": x["realized"], "granted_fraction": x["granted"], "threshold": x["thr"],
                           "n_looks": x["n_looks"], "n_alarms": x["n_alarms"]})
            for i in range(r["n_eligible"]):
                ev_rows.append({"seed": r["seed"], "event": i, "onset_ms": r["onsets_ns"][i] / 1e6,
                                **{a: r["arms"][a]["classes"][i] for a in arms}})
        L.write_csv(OUT / f"world_{cohort}.csv", wrows)
        L.write_csv(OUT / f"world_arm_{cohort}.csv", wa)
        if ev_rows and not cohort.startswith("pilot"):
            L.write_csv(OUT / f"event_{cohort}.csv", ev_rows)
        okc = {k: sum(1 for r in rs for x in r["arms"].values() if x[k]) for k in ("ok_alarms", "ok_score", "ok_classes")}
        tot = sum(len(r["arms"]) for r in rs)
        summary[cohort] = {"worlds": len(rs), "arms": arms, "world_arm_pairs": tot, **{k: v for k, v in okc.items()},
                           "eligible_events": sum(r["n_eligible"] for r in rs),
                           "event_bearing_worlds": sum(1 for r in rs if r["n_eligible"] > 0),
                           "empty_worlds": sum(1 for r in rs if r["n_eligible"] == 0)}
        if cohort in ("final", "sec_zero", "sec_const100", "sec_two_state", "tune_sensing"):
            mech = []
            for r in rs:
                for arm, m in r["mech"].items():
                    for f in m["features"]:
                        mech.append({"cohort": cohort, "seed": r["seed"], "arm": arm, **f})
            L.write_csv(OUT / f"mech_events_{cohort}.csv", mech)
            led = []
            for r in rs:
                for arm, m in r["mech"].items():
                    led.append({"cohort": cohort, "seed": r["seed"], "arm": arm, "looks": m["ledger_n"], "denied_looks": m["ledger_denied"],
                                "busy_wasted": m["ledger_busy_wasted"], "shared": m["ledger_shared"], "granted": m["ledger_granted"],
                                "requested": m["ledger_requested"], "mean_gap_ms": float(np.mean(np.diff(m["looks_t"])) / 1e6) if len(m["looks_t"]) > 1 else np.nan,
                                "mean_samples": float(np.mean(m["looks_n"])) if m["looks_n"] else np.nan})
            L.write_csv(OUT / f"mech_ledger_{cohort}.csv", led)
        if cohort in ("final", "sec_zero", "sec_const100", "sec_two_state"):
            pl = [{"cohort": cohort, "seed": r["seed"], **p} for r in rs for p in r["placements"]]
            L.write_csv(OUT / f"placements_{cohort}.csv", pl)
            qs = []
            for r in rs:
                for arm, q in r["queue"].items():
                    qq = q["queue"] or {}
                    pc = q["policy"] or {}
                    dq = qq.get("delay_ms_q") or {}
                    qs.append({"cohort": cohort, "seed": r["seed"], "arm": arm, "n_forecasts": qq.get("n_forecasts"),
                               "n_stale_drops": qq.get("n_stale_drops"), "delay_ms_mean": qq.get("delay_ms_mean"),
                               **{f"delay_q{k}": v for k, v in dq.items()},
                               **{f"pc_{k}": v for k, v in pc.items()}})
            L.write_csv(OUT / f"queue_{cohort}.csv", qs)
    (OUT / "extract_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    s = run(int(os.environ.get("AUDIT_WORKERS", "40")))
    print(json.dumps(s, indent=1, sort_keys=True))
