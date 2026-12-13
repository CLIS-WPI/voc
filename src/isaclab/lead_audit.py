"""Event-level cue timing audit (Phase 2, section 1).

One row per eligible event per world and arm, built from the world's offline provenance
(`World.packet_meta`, `World.event_meta`) and the arm's own logs (placement log, cue log, look
ledger, alarms, classifications). Labels and provenance are read here, in evaluation only;
no policy ever sees them.

Three leads, all in integer nanoseconds, positive = before onset:

* input lead      = onset - first_ready,  where first_ready is the feature-ready time of the
                    first packet that provenance associates with the event;
* actionable lead = onset - first decision tick at which that packet can influence a decision
                    (the forecast is refreshed on a 10 ms grid and a decision at tick t reads
                    the value of grid index t // 10 ms), independent of what the policy did;
* placement lead  = onset - decision time of the cue-triggered placement associated with the
                    event, whether or not the look was granted, scored or completed.

The historical statistic (`integration_study.cue_effect`) is kept as a labelled diagnostic:
it is defined only for events that some scored look covers, and its trigger-to-look join is
by completion time, so a different scored look can qualify a trigger whose own look was denied
or never scored. `historical_join_audit` quantifies that.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

FORECAST_STEP_NS = 10_000_000
TTL_NS = 500_000_000          # fused_ttl_ms: a cue older than this is not usable
LEAD_GRID_MS = (-100, -50, 0, 25, 50, 75, 100, 125, 150, 200, 250)

PATH_ORDER = ("missing", "below_threshold", "ignored_cooldown", "displaced", "denied",
              "unscored", "completed")


def eligible_indices(world, warmup_ns: int) -> list[int]:
    """Indices into `world.events` that `score_episode` treats as eligible, in order."""
    return [j for j, e in enumerate(world.events)
            if warmup_ns <= e["onset_ns"] and e["end_ns"] <= world.duration_ns]


def _associated(world, j: int) -> list[int]:
    """Packet indices that provenance ties to event `j` (offline only)."""
    meta = world.packet_meta
    if not meta:
        return []
    cmd = (world.event_meta[j]["command_ref"] if world.event_meta and j < len(world.event_meta)
           else None)
    out = []
    for i, m in enumerate(meta):
        if m.get("kind") == "cue_burst" and m.get("event") == j:
            out.append(i)
        elif m.get("kind") == "command_window" and cmd is not None and m.get("command") == cmd:
            out.append(i)
    return out


def world_cue_rows(world, warmup_ns: int) -> list[dict[str, Any]]:
    """Arm-independent cue availability, one row per eligible event."""
    rows = []
    for k, j in enumerate(eligible_indices(world, warmup_ns)):
        e = world.events[j]
        on = int(e["onset_ns"])
        idx = _associated(world, j)
        row: dict[str, Any] = {
            "event_index": k, "event_key": e.get("event_key", f"ev-{j:03d}"), "truth_index": j,
            "onset_ns": on, "end_ns": int(e["end_ns"]),
            "external": (world.event_meta[j]["external"] if world.event_meta else None),
            "command_ref": (world.event_meta[j]["command_ref"] if world.event_meta else None),
            "n_assoc_packets": len(idx),
            "first_observed_ns": None, "first_available_ns": None, "first_ready_ns": None,
            "input_lead_ns": None, "actionable_tick_ns": None, "actionable_lead_ns": None,
        }
        if idx:
            pk = [world.packets[i] for i in idx]
            fr = min(int(p["feature_ready_ns"]) for p in pk)
            row.update({
                "first_observed_ns": min(int(p["observed_ns"]) for p in pk),
                "first_available_ns": min(int(p["available_ns"]) for p in pk),
                "first_ready_ns": fr,
                "input_lead_ns": on - fr,
                "actionable_tick_ns": -(-fr // FORECAST_STEP_NS) * FORECAST_STEP_NS,
            })
            row["actionable_lead_ns"] = on - row["actionable_tick_ns"]
        rows.append(row)
    return rows


def world_bursts(world) -> list[dict[str, Any]]:
    """The cue stream at the world level: every burst of cue-bearing packets, matched to an
    event or not (false bursts, cancelled-command windows, bursts of ineligible events)."""
    groups: dict[tuple, list[int]] = {}
    for i, m in enumerate(world.packet_meta):
        k = m.get("kind")
        if k == "cue_burst" and m.get("event") is not None:
            groups.setdefault(("event_burst", int(m["event"])), []).append(i)
        elif k == "false_cue":
            groups.setdefault(("false_burst", int(m["burst"])), []).append(i)
        elif k == "command_window":
            groups.setdefault(("command_window", int(m["command"])), []).append(i)
    out = []
    for (kind, ident), idx in sorted(groups.items()):
        pk = [world.packets[i] for i in idx]
        out.append({"kind": kind, "id": ident, "n_packets": len(idx),
                    "first_observed_ns": min(int(p["observed_ns"]) for p in pk),
                    "first_ready_ns": min(int(p["feature_ready_ns"]) for p in pk),
                    "last_ready_ns": max(int(p["feature_ready_ns"]) for p in pk)})
    return out


def false_burst_ready(world) -> list[list[int]]:
    """(burst id, latest feature-ready time) of every false-cue burst, for ambiguity flags."""
    last: dict[int, int] = {}
    for p, m in zip(world.packets, world.packet_meta):
        if m.get("kind") == "false_cue":
            b = int(m["burst"])
            last[b] = max(last.get(b, 0), int(p["feature_ready_ns"]))
    return [[b, r] for b, r in sorted(last.items())]


class _Ledger:
    """Look-ledger lookup. New runs carry `gid` on each placement; historical runs are joined
    on the decision time, which is unique because only one look is ever pending."""

    def __init__(self, ledger: Iterable[dict]):
        rows = list(ledger)
        self.by_gid = {int(L["gid"]): L for L in rows}
        self.by_dec = {int(L["decision_ns"]): L for L in rows}

    def get(self, placement: dict) -> dict | None:
        if placement.get("gid") is not None:
            return self.by_gid.get(int(placement["gid"]))
        if not placement.get("n_slots"):
            return None
        return self.by_dec.get(int(placement["time_ns"]))


def arm_event_rows(world_rows: list[dict], fb: list, arm_id: str, comms: bool, sham: bool,
                   arm_out: dict, deadline_ns: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Per-event path rows and the cue stream for one arm of one world."""
    placements = arm_out["placements"]
    cue_log = arm_out.get("cue_log")      # None for runs made before the cue log existed
    ledger = _Ledger(arm_out["look_ledger"])
    cls = {int(c["event"]): c for c in arm_out["classifications"]
           if c.get("class") in ("timely", "late") and "event" in c}
    triggers = [p for p in placements if p.get("trigger")]

    def ambiguous(t_ns: int) -> bool:
        return any(t_ns - 100_000_000 < r <= t_ns for _, r in fb)

    # --- the cue stream: every trigger, matched or not -------------------------------------
    first_ready = {r["event_index"]: r["first_ready_ns"] for r in world_rows}
    onset = {r["event_index"]: r["onset_ns"] for r in world_rows}
    stream, taken = [], set()
    for p in sorted(triggers, key=lambda x: x["time_ns"]):
        t = int(p["time_ns"])
        cand = [k for k, fr in first_ready.items()
                if fr is not None and fr <= t <= onset[k] + TTL_NS and k not in taken]
        k = max(cand, key=lambda q: first_ready[q]) if cand else None
        if k is not None:
            taken.add(k)
        L = ledger.get(p)
        stream.append({
            "seed": seed, "arm": arm_id, "trigger_time_ns": t, "gid": p.get("gid"),
            "associated_event_index": k, "ambiguous_false_burst_within_100ms": ambiguous(t),
            "sham": sham, "cue_p": p.get("cue_p"), "placement_reason": p.get("reason"),
            "n_slots_placed": p.get("n_slots"), "start_slot": p.get("start_slot"),
            "end_slot": p.get("end_slot"),
            "granted": None if L is None else L["granted"],
            "outcome": None if L is None else L["outcome"],
            "complete_ns": None if L is None else L["complete_ns"],
            "score": None if L is None else L["score"],
            "denied": None if L is None else L["denied"],
            "granted_ns": None if L is None else L.get("granted_ns"),
            "sample_times_ns": None if L is None else L.get("sample_times_ns"),
        })
    trig_of = {s["associated_event_index"]: s for s in stream
               if s["associated_event_index"] is not None}

    # --- one row per eligible event ----------------------------------------------------------
    out = []
    for r in world_rows:
        k = r["event_index"]
        on = r["onset_ns"]
        row = {"seed": seed, "arm": arm_id, **{c: r[c] for c in (
            "event_index", "event_key", "onset_ns", "end_ns", "external", "n_assoc_packets",
            "first_observed_ns", "first_available_ns", "first_ready_ns", "input_lead_ns",
            "actionable_tick_ns", "actionable_lead_ns")}}
        if r["first_ready_ns"] is None:
            timing = "missing"
        elif r["input_lead_ns"] < 0:
            timing = "late"
        else:
            timing = "early_or_on_time"
        row["cue_timing"] = timing
        s = trig_of.get(k)
        row.update({"trigger_time_ns": None, "placement_lead_ns": None, "gid": None,
                    "placement_reason": None, "granted_samples": None, "granted_ns": None,
                    "sample_times_ns": None, "look_complete_ns": None, "look_outcome": None,
                    "look_score": None, "denied": None})
        if not comms:
            path = "cue_disabled"
        elif timing == "missing":
            path = "missing"
        elif s is not None:
            row["trigger_time_ns"] = s["trigger_time_ns"]
            row["placement_lead_ns"] = on - s["trigger_time_ns"]
            row["gid"] = s["gid"]
            row["placement_reason"] = s["placement_reason"]
            if s["outcome"] is None or not s["n_slots_placed"]:
                path = "denied"                       # nothing could be placed
            else:
                row.update({"granted_samples": s["granted"], "granted_ns": s["granted_ns"],
                            "sample_times_ns": s["sample_times_ns"],
                            "look_complete_ns": s["complete_ns"], "look_outcome": s["outcome"],
                            "look_score": s["score"], "denied": s["denied"]})
                if s["granted"] == 0:
                    path = "denied"
                elif s["outcome"] == "scored":
                    path = "completed"
                else:
                    path = "unscored"
        elif cue_log is None:
            path = "no_trigger_unresolved"            # historical run: no per-tick cue log
        else:
            lo = r["actionable_tick_ns"]
            runs = [c for c in cue_log if lo is not None
                    and c["end_ns"] >= lo and c["start_ns"] <= on + TTL_NS]
            reasons = {c["reason"] for c in runs}
            if "ignored_pending" in reasons:
                path = "displaced"
            elif "ignored_cooldown" in reasons:
                path = "ignored_cooldown"
            else:
                path = "below_threshold"
        row["path"] = path
        c = cls.get(k)
        row["final_class"] = c["class"] if c else "missed"
        row["alarm_ns"] = int(c["alarm_ns"]) if c else None
        row["timely"] = bool(c and c["class"] == "timely")
        # Historical, coverage-conditioned diagnostic, kept verbatim and labelled.
        row["hist_covered_by_any_scored_look"] = any(
            L["outcome"] == "scored" and L["complete_ns"] is not None
            and on <= L["complete_ns"] <= on + deadline_ns for L in arm_out["look_ledger"])
        out.append(row)
    return out, stream


def lead_availability(rows: list[dict], key: str, grid_ms: Iterable[int] = LEAD_GRID_MS) -> list[dict]:
    """Fraction of ALL eligible events whose `key` lead is at least L ms (missing counts as
    not available), with conditional quantiles and denominators."""
    n = len(rows)
    vals = [r[key] / 1e6 for r in rows if r.get(key) is not None]
    out = []
    for L in grid_ms:
        k = sum(1 for v in vals if v >= L)
        out.append({"lead_key": key, "at_least_ms": L, "events_all": n, "events_with_lead": len(vals),
                    "events_at_least": k, "fraction_of_all_eligible": k / n if n else None,
                    "fraction_of_those_with_a_cue": k / len(vals) if vals else None})
    if vals:
        q = np.percentile(vals, [10, 25, 50, 75, 90])
        out.append({"lead_key": key, "at_least_ms": "quantiles", "events_all": n,
                    "events_with_lead": len(vals), "q10": q[0], "q25": q[1], "q50": q[2],
                    "q75": q[3], "q90": q[4]})
    return out


def path_counts(rows: list[dict]) -> dict[str, Any]:
    """Counts of every stage with explicit definitions (see HANDOFF). Stages overlap only where
    stated: cue_timing and path are separate axes; `path` is exclusive; timely/failed is the
    final, path-independent outcome."""
    n = len(rows)
    c: dict[str, Any] = {"eligible_events": n}
    for t in ("missing", "late", "early_or_on_time"):
        c[f"timing_{t}"] = sum(1 for r in rows if r["cue_timing"] == t)
    for p in PATH_ORDER + ("cue_disabled", "no_trigger_unresolved"):
        c[f"path_{p}"] = sum(1 for r in rows if r["path"] == p)
    c["timely"] = sum(1 for r in rows if r["timely"])
    c["failed"] = n - c["timely"]
    for p in PATH_ORDER:
        sub = [r for r in rows if r["path"] == p]
        c[f"path_{p}_timely"] = sum(1 for r in sub if r["timely"])
    c["triggered_events"] = sum(1 for r in rows if r["trigger_time_ns"] is not None)
    c["late_and_triggered"] = sum(1 for r in rows if r["cue_timing"] == "late"
                                  and r["trigger_time_ns"] is not None)
    return c


def historical_join_audit(world_rows: list[dict], rows_assisted: list[dict], stream: list[dict],
                          arm_out: dict, deadline_ns: int, slot_ns: int = 500_000,
                          proc_ns: int = 1_500_000) -> dict[str, Any]:
    """Replay the historical `effective lead` statistic and classify each entry by what the
    trigger it credits actually did."""
    ledger = _Ledger(arm_out["look_ledger"])
    trig = [p for p in arm_out["placements"] if p.get("trigger") and p.get("end_slot") is not None]
    out = {"entries": 0, "own_look_scored_completed_in_window": 0, "own_look_denied": 0,
           "own_look_unscored": 0, "own_look_scored_outside_window": 0, "no_ledger_row": 0}
    for r in rows_assisted:
        if not r["hist_covered_by_any_scored_look"]:
            continue
        on = r["onset_ns"]
        for p in trig:
            done = int(p["end_slot"]) * slot_ns + proc_ns
            if on <= done <= on + deadline_ns:
                out["entries"] += 1
                L = ledger.get(p)
                if L is None:
                    out["no_ledger_row"] += 1
                elif L["granted"] == 0:
                    out["own_look_denied"] += 1
                elif L["outcome"] != "scored":
                    out["own_look_unscored"] += 1
                elif L["complete_ns"] is not None and on <= L["complete_ns"] <= on + deadline_ns:
                    out["own_look_scored_completed_in_window"] += 1
                else:
                    out["own_look_scored_outside_window"] += 1
                break
    return out
