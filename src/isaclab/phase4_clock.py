"""Phase 4 causal-clock audit: one integer-timestamp chain from packet to alarm, and where each horizon is anchored."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase3_eval as E3
from . import phase4 as P4
from .engine import forecast_series, run_episode
from .events import generate_world

CLOCK = "clock"
QUEUE_PRIMARY = {"law": "uniform", "lo_ms": 0.0, "hi_ms": 200.0, "order": "reorder_drop"}


def queue_extra(q: dict | None) -> dict:
    ex: dict[str, Any] = {"traffic": {"added_delay_ms": 0.0}}
    if q is not None:
        ex["scheduler"] = {"forecast_queue": q}
    return ex


def chain_rows(world, res, slot_ns: int) -> list[dict]:
    """Per cue-triggered look: every timestamp of the chain, as integers (ns)."""
    led = {r["gid"]: r for r in res.diagnostics["look_ledger"]}
    upd = {u["look_gid"]: u for u in res.detector_updates}
    out = []
    for p in res.diagnostics["placement_log"]:
        if not p.get("trigger") or p.get("gid") is None:
            continue
        L, U = led.get(p["gid"]), upd.get(p["gid"])
        if L is None or U is None or not L["sample_times_ns"]:
            continue
        dec = int(p["time_ns"])
        st = sorted(int(x) for x in L["sample_times_ns"])
        out.append({
            "seed": int(world.seed), "gid": int(p["gid"]), "forecast_id": p.get("forecast_id"),
            "enqueued_ns": p.get("enqueued_ns"), "delivered_ns": p.get("delivered_ns"), "decision_ns": dec,
            "residence_ms": p.get("residence_ms"), "sched_wait_ms": p.get("sched_wait_ms"),
            "forecast_age_ms": p.get("forecast_age_ms"), "measurement_age_s": p.get("cue_age_s"),
            "extra_age_ms_used": p.get("extra_age_ms"), "h_base_ms": p.get("h_base_ms"), "remaining_ms": p.get("remaining_ms"),
            "reserved_first_slot_ns": int(L["first_slot"]) * slot_ns, "reserved_last_slot_ns": int(L["last_slot"]) * slot_ns,
            "granted_n": int(L["granted"]), "first_sample_ns": st[0], "last_sample_ns": st[-1],
            "complete_ns": int(L["complete_ns"]) if L["complete_ns"] is not None else None,
            "score_reason": U.get("score_reason"), "alarm": bool(U.get("alarm")),
            "first_sample_minus_decision_ms": (st[0] - dec) / 1e6, "last_sample_minus_decision_ms": (st[-1] - dec) / 1e6,
            "complete_minus_decision_ms": (int(L["complete_ns"]) - dec) / 1e6 if L["complete_ns"] is not None else None,
            "last_sample_minus_enqueue_ms": (st[-1] - int(p["enqueued_ns"])) / 1e6 if p.get("enqueued_ns") is not None else None,
        })
    return out


def _q(rows: list[float]) -> dict[str, Any]:
    if not rows:
        return {}
    a = np.asarray(rows, float)
    return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def stage_clock_trace(root: Path, workers: int = 0) -> dict[str, Any]:
    """Run H316 and the age-corrected arm on pilot worlds under queue delays 0, 50, 100 ms and the primary jitter and
    record, for every cue-triggered look, where the first sample, last sample and completion fall relative to the
    decision and to forecast creation. This establishes the anchor of the horizon."""
    P4.assert_fresh(root)
    th = E3.thresholds(root)["uniform_n6_g180"]
    st = E3._state(root)
    model = st["model"]
    seeds = P4.seeds("smoke") + P4.seeds("pilot")[:20]
    arms = {"H316": S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0),
            "AGE316": S.Arm("AGE316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0, age_correction="queue")}
    conds = {"d0": None, "d50": {"law": "constant", "delay_ms": 50.0}, "d100": {"law": "constant", "delay_ms": 100.0},
             "jitter0_200": QUEUE_PRIMARY}
    rows: dict[tuple, list] = {}
    example = None
    for s in seeds:
        probe = S.arm_config(root, arms["H316"], "TASK_DRIVEN", th, 0.05, queue_extra(None))
        world = generate_world(s, probe, "useful")
        fc = forecast_series(world, model, probe)
        for cname, q in conds.items():
            for aname, arm in arms.items():
                cfg = S.arm_config(root, arm, "TASK_DRIVEN", th, 0.05, queue_extra(q))
                res = run_episode(world, cfg, arm.policy, densities=None, model=model, comms_enabled=True, seed=s,
                                  budget_fraction=0.05, forecast=fc)
                ch = chain_rows(world, res, int(world.slot_duration_ns))
                rows.setdefault((cname, aname), []).extend(ch)
                if example is None and cname == "d100" and aname == "AGE316" and ch:
                    pk = [p for p, m in zip(world.packets, world.packet_meta)
                          if m.get("kind") in ("command_window", "cue_burst") and p["observed_ns"] <= ch[0]["enqueued_ns"]]
                    example = {"seed": s, "arm": "AGE316", "queue": q, "threshold": th, "slot_ns": int(world.slot_duration_ns),
                               "last_cue_packet_before_forecast": pk[-1] if pk else None, "chain": ch[0],
                               "alarms_ns": [int(a) for a in res.alarms_ns],
                               "slots": {"tick_slots": 4, "ctrl_delay_slots": 1, "lead_slots": 1, "proc_delay_slots": 3,
                                         "aperture_slots": 132}}
    table = []
    keys = (("first", "first_sample_minus_decision_ms"), ("last", "last_sample_minus_decision_ms"),
            ("complete", "complete_minus_decision_ms"), ("last_vs_enqueue", "last_sample_minus_enqueue_ms"),
            ("residence", "residence_ms"), ("remaining", "remaining_ms"))
    for (cname, aname), ch in rows.items():
        row = {"queue": cname, "arm": aname, "looks": len(ch)}
        for k, key in keys:
            for m, v in _q([c[key] for c in ch if c.get(key) is not None]).items():
                row[f"{k}_{m}"] = v
        table.append(row)
        P4.csv_out(root / P4.EVID / CLOCK / "chains" / f"{cname}_{aname}.csv", ch)
    P4.csv_out(root / P4.EVID / CLOCK / "anchor_table.csv", table)
    S._write(root / P4.EVID / CLOCK / "clock_trace_example.json", example)
    return {"conditions": len(table), "worlds": len(seeds)}
