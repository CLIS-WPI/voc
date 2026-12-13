"""Deterministic discrete-event episode engine.

Per slot: release completed deliveries, update visible features, decide, apply
admission and budget rules, acquire permitted samples, then enqueue processed
observations after the modeled delay.  A decision cannot consume its own
measurement.  Queue wait, processing, delivery, stalls and drops are recorded
separately.  Modelled and measured delays are never summed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import rng as make_rng
from .constants import NS_PER_MS, NS_PER_S
from .policies import BasePolicy, Look
from .glrt import score_glrt
from .radio import RadioConfig, RadioLink, motion_score
from .scheduler import CommonScheduler
from .traffic import forecast_at, window_features


@dataclass
class EpisodeResult:
    policy: str
    seed: int
    cue_mode: str
    budget_fraction: float
    alarms_ns: list[int]
    decisions: pd.DataFrame
    ledger: pd.DataFrame
    scheduler: dict[str, Any]
    world_summary: dict[str, Any]
    detector: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    detector_updates: list[dict[str, Any]] = field(default_factory=list)
    evidence_class: str = "SYNTHETIC"


def forecast_series(world, model, cfg: Mapping[str, Any], step_ns: int = 10 * NS_PER_MS):
    n_steps = world.duration_ns // step_ns + 1
    p = np.zeros(n_steps, dtype=float)
    age = np.full(n_steps, 1e9, dtype=float)
    if model is None:
        return p, age, step_ns
    windows = cfg["traffic"]["windows_ms"]
    for i in range(n_steps):
        t = i * step_ns
        prob, meta, _ = forecast_at(world, model, int(t), windows)
        p[i] = prob
        age[i] = meta["last_age_s"]
    return p, age, step_ns


def run_episode(world, cfg: Mapping[str, Any], policy_name: str,
                densities: Mapping[str, float] | None = None,
                model=None, budget_fraction: float | None = None,
                comms_enabled: bool = True, seed: int | None = None,
                max_slots: int | None = None,
                forecast: tuple | None = None) -> EpisodeResult:
    from .policies import build_policy

    tm = cfg["time"]
    n_slots = world.duration_ns // world.slot_duration_ns
    if max_slots is not None:
        n_slots = min(n_slots, int(max_slots))
    budget = float(budget_fraction if budget_fraction is not None else cfg["scheduler"]["budget_fraction"])
    seed = int(world.seed if seed is None else seed)
    policy: BasePolicy = build_policy(policy_name, cfg, densities=densities,
                                      seed=seed, comms_enabled=comms_enabled)
    scheduler = CommonScheduler(budget, n_slots, cfg["scheduler"]["bucket_capacity_probes"],
                                cfg["scheduler"]["shared_acquisition"],
                                strict_order=bool(cfg["scheduler"].get("strict_order", False)))
    radio_cfg = RadioConfig.from_cfg(cfg)
    link = RadioLink(radio_cfg, world.rng_seeds["channel"], "tx0-rx0")
    sigma2 = radio_cfg.noise_floor ** 2
    det_cfg = cfg["detector"] if "detector" in cfg else {}
    detector_kind = str(det_cfg.get("kind", "energy_llr"))
    sham_shift_ns = int(det_cfg.get("sham_shift_ns", 2_000_000_000))
    if forecast is None:
        p_series, age_series, step_ns = forecast_series(world, model, cfg)
    else:
        p_series, age_series, step_ns = forecast
    # Optional pure-delay diagnostic (default 0, identical): each completed forecast reaches the policy `forecast_queue_delay_ms`
    # later with unchanged contents; the first steps have no forecast (boundary censoring).
    q_ms = float(cfg.get("scheduler", {}).get("forecast_queue_delay_ms", 0.0))
    if q_ms > 0.0:
        k = int(round(q_ms * 1e6 / step_ns))
        p_series = np.concatenate([np.zeros(k), np.asarray(p_series)[:-k]])
        age_series = np.concatenate([np.full(k, 1e9), np.asarray(age_series)[:-k]])
    # Phase 4 forecast delivery queue (default absent: identical). Each forecast is delivered after an exogenous
    # per-forecast delay; the scheduler's view at a slot is the newest-created forecast delivered by then. The view is
    # expanded to slot resolution so the existing per-slot lookups (and the sham lookup) are unchanged.
    fq = cfg.get("scheduler", {}).get("forecast_queue")
    qinfo = None
    base_step = step_ns
    if fq and str(fq.get("law", "none")) != "none":
        from . import forecast_queue as FQ
        sch = FQ.schedule(int(world.seed), len(p_series), step_ns, int(world.slot_duration_ns), fq)
        vidx = sch.view(np.arange(n_slots, dtype=np.int64) * int(world.slot_duration_ns))
        have = vidx >= 0
        safe = np.maximum(vidx, 0)
        p_series = np.where(have, np.asarray(p_series)[safe], 0.0)
        age_series = np.where(have, np.asarray(age_series)[safe], 1e9)
        step_ns = int(world.slot_duration_ns)
        qinfo = {"vidx": vidx, "sch": sch, "stats": FQ.stats(sch)}
    ticks = int(tm["tick_slots"])
    ctrl = int(tm["ctrl_delay_slots"])
    lead = int(tm["lead_slots"])
    proc = int(tm["proc_delay_slots"])

    arrivals: dict[int, list[tuple[Look, list]]] = {}
    slot_to_looks: dict[int, list[tuple[int, Look]]] = {}
    look_samples: dict[int, list[tuple[int, np.ndarray]]] = {}
    look_meta: dict[int, dict[str, Any]] = {}
    completions: dict[int, list[int]] = {}
    decisions: list[dict[str, Any]] = []
    alarm_slots: list[int] = []
    emitted_decision_gids: set[int] = set()
    detector_updates: list[dict[str, Any]] = []
    pending_grants: dict[int, int] = {}

    for slot in range(n_slots):
        t_ns = slot * world.slot_duration_ns
        i_series = min(t_ns // step_ns, len(p_series) - 1)
        # 1) request arrivals precede decisions (explicit tie rule)
        for look, reqs in arrivals.pop(slot, []):
            adm = scheduler.admit(reqs, slot, world.opportunities)
            granted = [a for a in adm if a.granted and not a.shared]
            shared = [a for a in adm if a.granted and a.shared]
            look_meta[look.gid]["admissions"] = adm
            look_meta[look.gid]["granted_slots"] = {a.slot for a in adm if a.granted}
            if not any(a.granted for a in adm):
                # no measurement will arrive; complete immediately after processing
                completions.setdefault(slot + proc, []).append(look.gid)
                continue
            for a in adm:
                if a.granted:
                    slot_to_looks.setdefault(a.slot, []).append((look.gid, look))
        # 2) scheduled completions (deliveries) precede decisions at the same tick
        for gid in completions.pop(slot, []):
            meta = look_meta.get(gid, {})
            samples = sorted(look_samples.pop(gid, []), key=lambda x: x[0])
            score_reason = "energy"
            if detector_kind == "glrt":
                sched_slots = meta.get("slots") or []
                bank_span = ((max(sched_slots) - min(sched_slots)) * world.slot_duration_ns
                             / NS_PER_S) if len(sched_slots) > 1 else None
                det_times = np.asarray([t / NS_PER_S for t, _ in samples], dtype=float)
                jitter_us = float(det_cfg.get("timestamp_jitter_us", 0.0))
                if jitter_us > 0.0 and det_times.size:
                    # Imperfect-timing diagnostic: the detector is told jittered
                    # times; the radio sampled the true ones.
                    jg = make_rng(int(world.seed), "timestamp_jitter", int(gid))
                    det_times = det_times + jg.normal(0.0, jitter_us * 1e-6, det_times.size)
                scored = score_glrt(
                    [s for _, s in samples],
                    det_times,
                    min_samples=int(det_cfg.get("min_samples", 4)),
                    fmax_hz=float(det_cfg.get("fmax_hz", 40.0)),
                    cap=int(det_cfg.get("bank_cap", 16)),
                    sigma2=sigma2,
                    bank_span_s=bank_span,
                    compensation=str(det_cfg.get("compensation", "none")),
                )
                z = scored.nlp if str(det_cfg.get("statistic", "nlp")) == "nlp" else scored.value
                score_reason = scored.reason
            else:
                z = motion_score([s for _, s in samples], [t for t, _ in samples],
                                 sigma2=sigma2, min_samples=max(2, policy.L // 3))
            meta["n_samples"] = len(samples)
            meta["sample_times_ns"] = [int(t) for t, _ in samples]
            meta["score"] = z
            meta["score_reason"] = score_reason
            meta["complete_ns"] = int(t_ns)
            policy.on_complete(gid, t_ns)
            w_before = float(policy.det.W)
            if detector_kind == "glrt":
                alarm = policy.det.update_glrt(z, t_ns)
            else:
                alarm = policy.det.update(z, t_ns, key=(policy.name, gid))
            sample_times = sorted(int(t) for t, _ in samples)
            gaps = [b - a for a, b in zip(sample_times, sample_times[1:])]
            detector_updates.append({
                "time_ns": int(t_ns), "look_gid": int(gid),
                "n_samples": int(meta.get("n_samples", 0)),
                "first_sample_ns": sample_times[0] if sample_times else None,
                "last_sample_ns": sample_times[-1] if sample_times else None,
                "max_gap_ns": max(gaps) if gaps else None,
                "z": float(z) if z is not None else None,
                "score_reason": score_reason,
                "detector_kind": detector_kind,
                "W_before": w_before, "W_after": float(policy.det.W),
                "prior_logodds": float(getattr(policy.det, "prior_logodds", 0.0)),
                "prior_forecast_id": getattr(policy.det, "prior_forecast_id", None),
                "alarm": bool(alarm),
            })
            dm = meta.get("decision_row")
            if dm is not None:
                dm["statistic"] = float(z) if z is not None else float("nan")
                dm["_look_gid"] = gid
                decisions.append(dm)
                emitted_decision_gids.add(gid)
            if alarm:
                alarm_slots.append(slot)
                decisions.append(_decision_row(cfg, policy.name, int(t_ns), int(t_ns),
                                               meta.get("prior", 0.0), policy.det.W,
                                               "alarm", 0, 0, ""))
        # 3) policy decision at tick boundaries
        if slot % ticks == 0:
            if getattr(policy, "uses_onsets", False):
                ctx_onsets = [e["onset_ns"] for e in world.events]
            else:
                ctx_onsets = []
            sham_t = max(0, t_ns - sham_shift_ns)
            i_sham = min(sham_t // step_ns, len(p_series) - 1)
            arrival_slot = slot + ctrl
            if qinfo is None:
                f_idx = int(i_series)                        # grid forecast in view; delivered when created
                f_created = f_idx * int(step_ns)
                f_deliv = f_created
            else:
                f_idx = int(qinfo["vidx"][i_series])
                f_created = f_idx * int(base_step) if f_idx >= 0 else None
                f_deliv = int(qinfo["sch"].delivered_ns[f_idx]) if f_idx >= 0 else None
            ctx = {
                "n_slots": n_slots, "forecast": float(p_series[i_series]),
                "age_s": float(age_series[i_series]), "oracle_onsets": ctx_onsets,
                "slot": slot, "budget_tokens": float(scheduler.s.tokens),
                "budget_capacity": float(scheduler.s.capacity),
                "budget_remaining": int(scheduler.s.total_cap - scheduler.s.granted),
                "forecast_id": f"{world.seed}:{world.cue_mode}:{base_step}:{f_idx}" if f_idx >= 0 else None,
                "forecast_created_ns": f_created,
                # integer timestamps a receiving scheduler can read in one clock domain (None = absent)
                "forecast_enqueued_ns": f_created, "forecast_delivered_ns": f_deliv,
                "forecast_sham": float(p_series[i_sham]),
                "forecast_sham_age": float(age_series[i_sham]),
                "token_view": scheduler.token_view(arrival_slot),
            }
            looks = policy.decide(int(t_ns), slot, ctx)
            for look in looks:
                look_meta[look.gid] = {
                    "decision_ns": int(t_ns), "slots": list(look.slots),
                    "prior": float(p_series[i_series]), "decision_row": {
                        **_decision_row(cfg, policy.name, int(t_ns), int(t_ns),
                                        float(p_series[i_series]), 0.0,
                                        "request_look", len(look.slots), 0, ""),
                        "x_forecast_id": ctx.get("forecast_id"),
                        "x_forecast_created_ns": ctx.get("forecast_created_ns"),
                    },
                }
                reqs = policy.to_requests(look)
                arr_slot = min(look.slots) - lead
                arr_slot = max(slot + ctrl, arr_slot)
                arrivals.setdefault(arr_slot, []).append((look, reqs))
                completions.setdefault(max(look.slots) + proc, []).append(look.gid)
        # 4) acquire permitted samples for this slot
        if slot in slot_to_looks:
            busy = bool(world.opportunities[slot])
            used = scheduler.apply(slot, busy)
            y = link.sample(t_ns, world) if used else None
            for gid, look in slot_to_looks[slot]:
                look_meta[gid].setdefault("applied", 0)
                look_meta[gid]["applied"] += 1
                if used:
                    look_samples.setdefault(gid, []).append((int(t_ns), y))

    # finalise decision rows with granted cost
    for gid, meta in look_meta.items():
        dm = meta.get("decision_row")
        if dm is not None:
            adm = meta.get("admissions", [])
            dm["granted_cost"] = int(sum(1 for a in adm if a.granted and not a.shared))
            if not adm:
                dm["denial_reason"] = "no_arrival"
            elif all(not a.granted for a in adm):
                dm["denial_reason"] = adm[0].reason
            if gid not in emitted_decision_gids:
                dm["_look_gid"] = gid
                decisions.append(dm)

    # resource ledger
    led = []
    for a in scheduler.admissions:
        led.append({
            "request_ns": int(a.arrival_slot * world.slot_duration_ns),
            "apply_ns": int(a.slot * world.slot_duration_ns),
            "cost": int(1 if a.granted and not a.shared else 0),
            "cost_unit": "resource_element",
            "granted": bool(a.granted),
            "shared": bool(a.shared),
            "denial_reason": "" if a.granted else a.reason,
            "budget_tokens_before": float(a.tokens_before),
            "budget_tokens_after": float(a.tokens_after),
            "budget_tokens": float(a.tokens_after),
            "x_slot": int(a.slot),
        })
    led_df = pd.DataFrame(led)

    # One terminal outcome per look request: scored, abstained (with the reason),
    # or expired because the episode ended first.
    look_ledger = []
    for gid, meta in sorted(look_meta.items()):
        adm = meta.get("admissions", [])
        granted = sum(1 for a in adm if a.granted and not a.shared)
        shared = sum(1 for a in adm if a.granted and a.shared)
        denied: dict[str, int] = {}
        for a in adm:
            if not a.granted:
                denied[a.reason] = denied.get(a.reason, 0) + 1
        done = "complete_ns" in meta
        n_used = int(meta.get("n_samples", 0)) if done else 0
        if not done:
            outcome = "expired_at_episode_end"
        elif meta.get("score_reason", "ok") != "ok":
            outcome = "abstained:" + str(meta.get("score_reason"))
        else:
            outcome = "scored"
        slots = meta.get("slots", [])
        look_ledger.append({
            "gid": int(gid), "decision_ns": int(meta.get("decision_ns", 0)),
            "first_slot": int(min(slots)) if slots else None,
            "last_slot": int(max(slots)) if slots else None,
            "requested": len(slots), "granted": int(granted), "shared": int(shared),
            "denied": denied, "applied": int(meta.get("applied", 0)),
            "busy_wasted": int(meta.get("applied", 0)) - n_used if done else None,
            "samples_used": n_used,
            "granted_ns": sorted(int(a.slot * world.slot_duration_ns) for a in adm if a.granted),
            "sample_times_ns": [int(x) for x in meta.get("sample_times_ns", [])],
            "complete_ns": int(meta["complete_ns"]) if done else None,
            "outcome": outcome,
            "score": None if meta.get("score") is None else float(meta["score"]),
        })

    dec_df = pd.DataFrame(decisions)
    if "_look_gid" in dec_df.columns:
        dec_df = dec_df.drop_duplicates(subset=["_look_gid"], keep="first").drop(columns=["_look_gid"])
    diag = {
        "n_slots": n_slots,
        "slot_duration_ns": world.slot_duration_ns,
        "n_look_requests": policy.requests_made,
        "n_detector_updates": policy.det.updates,
        "n_detector_attempted": policy.det.attempted,
        "n_detector_invalid": policy.det.invalid,
        "n_detector_scored": policy.det.scored,
        "n_detector_threshold_tested": policy.det.threshold_tested,
        "n_refractory_suppressed": policy.det.refractory_suppressed,
        "n_infeasible_proposals": int(getattr(policy, "infeasible", 0)),
        "placement_log": list(getattr(policy, "placement_log", [])),
        "cue_log": list(getattr(policy, "cue_log", [])),
        "queue_stats": None if qinfo is None else qinfo["stats"],
        "policy_counters": dict(getattr(policy, "counters", {})),
        "look_ledger": look_ledger,
        "n_unfinished_looks": int(sum(1 for r in look_ledger if r["outcome"] == "expired_at_episode_end")),
        "discarded_stale": policy.det.discarded,
        "detector_kind": detector_kind,
        "alarm_slots": alarm_slots,
        "modelled_delay_ns": int((ctrl + lead + proc) * world.slot_duration_ns),
        "timing_mode": "simulated_time",
        "world_exogenous_hash": world.exogenous_hash(),
    }
    return EpisodeResult(
        policy=policy.name, seed=seed, cue_mode=world.cue_mode,
        budget_fraction=budget,
        alarms_ns=[int(s * world.slot_duration_ns) for s in alarm_slots],
        decisions=dec_df, ledger=led_df, scheduler=scheduler.summary(),
        world_summary={"n_events": len(world.events),
                       "exogenous_hash": world.exogenous_hash()},
        detector={"W_final": float(policy.det.W), "updates": policy.det.updates,
                  "discarded": policy.det.discarded},
        diagnostics=diag,
        detector_updates=detector_updates,
    )


def _decision_row(cfg, policy, decision_ns, cutoff_ns, prior, statistic, action,
                  requested_cost, granted_cost, denial_reason) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0", "source_id": "synthetic_isac", "session_id": "synthetic",
        "episode_id": "episode", "evidence_class": "SYNTHETIC", "row_id": "",
        "policy": policy, "decision_ns": int(decision_ns), "input_cutoff_ns": int(cutoff_ns),
        "prior": float(prior), "statistic": float(statistic), "action": action,
        "requested_cost": int(requested_cost), "granted_cost": int(granted_cost),
        "denial_reason": denial_reason,
        "deadline_ns": int(cfg["scheduler"]["deadline_ms"] * NS_PER_MS),
    }


def run_cutoff_check(world, cfg, policy_name, cutoff_ns: int, densities=None,
                     model=None) -> dict[str, Any]:
    """T07 support: compare earlier decisions when the future is replaced.

    The caller must supply a modified world for the second call; this helper only
    exposes the prefix of recorded decisions.
    """
    full = run_episode(world, cfg, policy_name, densities=densities, model=model)
    if full.decisions.empty:
        return {"prefix_empty": True}
    d = full.decisions
    return {"prefix": d[d["decision_ns"] <= cutoff_ns].to_dict("records")}
