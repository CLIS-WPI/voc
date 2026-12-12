"""Oracle root-cause diagnostics.

Runs diagnostic references on the frozen test seeds without changing any
existing study.  This is not a confirmatory run and writes only to
artifacts/audit/<study>/oracle_root_cause/.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode
from isaclab.policies import (BasePolicy, Look, OraclePolicy, POLICIES)


STUDY_ID = "study-0ba4f0ea665f4eb300d1"
SEEDS = list(range(5000, 5030))
BUDGET = 0.05
DEADLINE_MS = 200.0


class ContinuousPolicy(BasePolicy):
    name = "oracle_continuous"
    uses_traffic = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.L = 2

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        start = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
        slots = [start, start + 1]
        slots = [s for s in slots if s < ctx["n_slots"]]
        if not slots:
            return []
        g = self.gid
        self.gid += 1
        look = Look(g, slots, "continuous")
        self.pending = look
        self.requests_made += 1
        return [look]


class PreOnsetOracle(OraclePolicy):
    name = "oracle_pre_onset"

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        events = [e for e in ctx.get("oracle_onsets", []) if e > t_ns - 1_000_000_000]
        pre = [e for e in events if e - 2_000_000 <= t_ns <= e]
        if pre:
            start = int(math.ceil((pre[0] + 1) / slot_ns))
            look = self.make_look(start, ctx["n_slots"], "pre-onset")
            return [look] if look else []
        return super().decide(t_ns, slot, ctx)


POLICIES["oracle_continuous"] = ContinuousPolicy
POLICIES["oracle_pre_onset"] = PreOnsetOracle


def _score(world, result, cfg):
    s = score_episode(world, result.alarms_ns, cfg["scheduler"]["deadline_ms"],
                      cfg["study"]["warmup_s"])
    return s.to_dict()


def _aggregate(rows):
    out = {"worlds": len(rows), "events": int(sum(r["n_eligible"] for r in rows)),
           "timely": int(sum(r["timely"] for r in rows)),
           "late": int(sum(r["late"] for r in rows)),
           "missed": int(sum(r["missed"] for r in rows)),
           "false_alarms": int(sum(r["false_alarms"] for r in rows)),
           "idle_s": float(sum(r["idle_s"] for r in rows))}
    out["p_fail"] = (out["late"] + out["missed"]) / out["events"] if out["events"] else float("nan")
    out["timely_fraction"] = out["timely"] / out["events"] if out["events"] else float("nan")
    return out


def _run_variant(name, cfg, assets, budget=BUDGET, zero_proc=False):
    c = copy.deepcopy(cfg)
    if zero_proc:
        c["time"]["proc_delay_slots"] = 0
    rows, events = [], []
    for seed in SEEDS:
        w = generate_world(seed, c, "useful")
        r = run_episode(w, c, name, densities=assets[1], model=assets[0],
                        budget_fraction=budget, seed=seed)
        sc = _score(w, r, c)
        rows.append({"seed": seed, **sc})
        for e in w.events:
            if e["onset_ns"] < c["study"]["warmup_s"] * 1e9:
                continue
            events.append({"seed": seed, "variant": name, "event_key": e["event_key"],
                           "onset_ns": int(e["onset_ns"]), "end_ns": int(e["end_ns"]),
                           "deadline_ns": int(e["onset_ns"] + DEADLINE_MS * 1e6),
                           "alarms_ns": [int(a) for a in r.alarms_ns],
                           "n_alarm": len(r.alarms_ns),
                           "n_updates": len(r.detector_updates),
                           "scheduler": r.scheduler,
                           "detector": r.detector})
    return _aggregate(rows), pd.DataFrame(rows), pd.DataFrame(events)


def _look_groups(ledger):
    out = []
    for req, g in ledger.groupby("request_ns"):
        g = g.sort_values("apply_ns")
        granted = g[g.granted]
        out.append({
            "request_ns": int(req),
            "first_apply_ns": int(g.apply_ns.min()),
            "last_apply_ns": int(g.apply_ns.max()),
            "requested": int(len(g)),
            "granted": int(len(granted)),
            "applied_ns": [int(x) for x in granted.apply_ns.tolist()],
        })
    return out


def _event_diagnostics(seed, world, result, cfg):
    rows = []
    looks = _look_groups(result.ledger)
    updates = result.detector_updates
    A = float(cfg["scheduler"]["decusum_A"])
    deadline_ms = float(cfg["scheduler"]["deadline_ms"])
    for e in world.events:
        onset, end = int(e["onset_ns"]), int(e["end_ns"])
        deadline = int(onset + deadline_ms * 1e6)
        near = [l for l in looks if l["last_apply_ns"] >= onset - 100_000_000 and
                l["first_apply_ns"] <= deadline + 100_000_000]
        covering = [l for l in looks if l["first_apply_ns"] <= onset <= l["last_apply_ns"]]
        post = [l for l in looks if any(onset <= t <= deadline for t in l["applied_ns"])]
        post_samples = sorted(t for l in post for t in l["applied_ns"] if onset <= t <= deadline)
        event_updates = [u for u in updates if onset - 100_000_000 <= u["time_ns"] <= deadline]
        after_onset_updates = [u for u in event_updates if u["time_ns"] >= onset]
        max_w = max([u["W_after"] for u in after_onset_updates], default=None)
        max_z = max([u["z"] for u in after_onset_updates if u["z"] is not None], default=None)
        alarm = next((int(a) for a in result.alarms_ns if onset - 100_000_000 <= a <= deadline + 1_000_000_000), None)
        if alarm is not None and alarm <= deadline:
            outcome = "timely"
        elif alarm is not None:
            outcome = "late"
        elif post_samples:
            outcome = "missed_after_observation"
        elif covering:
            outcome = "missed_no_post_sample"
        else:
            outcome = "missed_no_covering_look"
        reason = outcome
        if outcome == "missed_after_observation" and max_w is not None and max_w < A:
            reason = "threshold_not_crossed"
        if not post_samples and covering:
            reason = "observation_window_straddles_onset"
        if not near:
            reason = "no_look_near_event"
        first_req = min([l["request_ns"] for l in near], default=None)
        first_apply = min([l["first_apply_ns"] for l in near], default=None)
        acquired = sum(l["granted"] for l in near)
        requested_near = sum(l["requested"] for l in near)
        slot_ns = float(cfg["time"]["slot_duration_s"]) * 1e9
        rows.append({
            "seed": seed, "event_key": e["event_key"], "onset_ns": onset,
            "end_ns": end, "deadline_ns": deadline, "outcome": outcome,
            "reason": reason, "alarm_ns": alarm,
            "first_request_ns": first_req, "first_grant_ns": first_apply,
            "n_looks_near": len(near), "n_covering_looks": len(covering),
            "n_post_onset_looks": len(post), "n_post_onset_samples": len(post_samples),
            "first_post_onset_sample_ns": post_samples[0] if post_samples else None,
            "last_post_onset_sample_ns": post_samples[-1] if post_samples else None,
            "acquisition_duration_ns": (post[0]["last_apply_ns"] - post[0]["first_apply_ns"]) if post else None,
            "request_to_first_sample_ns": (post[0]["first_apply_ns"] - post[0]["request_ns"]) if post else None,
            "granted_in_window": int(acquired),
            "requested_in_window": int(requested_near),
            "denied_in_window": int(requested_near - acquired),
            "detector_threshold_A": A,
            "proc_delay_ns": int(cfg["time"]["proc_delay_slots"] * slot_ns),
            "look_span_ns": int((cfg["scheduler"]["burst_length"] - 1) *
                                cfg["scheduler"]["burst_spacing_slots"] * slot_ns),
            "max_W_after_onset": max_w, "max_z_after_onset": max_z,
            "n_detector_updates_window": len(event_updates),
            "budget_tokens_min": float(result.ledger["budget_tokens"].min()) if len(result.ledger) else None,
            "budget_tokens_max": float(result.ledger["budget_tokens"].max()) if len(result.ledger) else None,
            "episode_cap": int(result.scheduler["total_cap"]),
            "episode_unspent": int(result.scheduler["total_cap"] - result.scheduler["used"]),
            "episode_used": int(result.scheduler["used"]),
            "episode_granted": int(result.scheduler["granted"]),
            "episode_requested": int(result.scheduler["requested"]),
            "episode_budget_fraction": float(result.budget_fraction),
        })
    return rows


def _trace_rows(seed, world, result, cfg):
    rows = []
    for e in world.events:
        if e["onset_ns"] < cfg["study"]["warmup_s"] * 1e9:
            continue
        onset, end = int(e["onset_ns"]), int(e["end_ns"])
        deadline = int(onset + cfg["scheduler"]["deadline_ms"] * 1e6)
        for l in _look_groups(result.ledger):
            if l["last_apply_ns"] < onset - 100_000_000 or l["first_apply_ns"] > deadline + 100_000_000:
                continue
            rows.append({
                "seed": seed, "event_key": e["event_key"], "onset_ns": onset,
                "deadline_ns": deadline, "request_ns": l["request_ns"],
                "first_sample_ns": l["first_apply_ns"], "last_sample_ns": l["last_apply_ns"],
                "granted_samples": l["granted"], "requested_samples": l["requested"],
                "covers_onset": l["first_apply_ns"] <= onset <= l["last_apply_ns"],
                "post_onset_samples": sum(1 for t in l["applied_ns"] if onset <= t <= deadline),
            })
    for u in result.detector_updates:
        if not any(e["onset_ns"] - 100_000_000 <= u["time_ns"] <= e["onset_ns"] + cfg["scheduler"]["deadline_ms"] * 1e6 + 1_000_000_000 for e in world.events):
            continue
        rows.append({"seed": seed, "record": "detector_update", **u})
    return rows


def main(study_arg: str = f"artifacts/{STUDY_ID}") -> int:
    root = Path(__file__).resolve().parents[1]
    study = (root / study_arg).resolve()
    out = root / "artifacts" / "audit" / study.name / "oracle_root_cause"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(root / "configs" / "confirmatory.yaml")
    frozen = json.loads((study / "study" / "frozen_plan.json").read_text())
    cfg["scheduler"]["decusum_A"] = float(frozen["parameters"]["decusum_A"])
    assets = studies._load_assets(study)

    variants = {
        "perfect_onset_oracle_5pct": ("oracle", BUDGET, False),
        "unlimited_budget_oracle": ("oracle", 1.0, False),
        "zero_processing_oracle": ("oracle", BUDGET, True),
        "pre_onset_oracle": ("oracle_pre_onset", BUDGET, False),
        "oracle_v2_5pct": ("oracle_v2", BUDGET, False),
        "continuous_sensing_100pct": ("oracle_continuous", 1.0, False),
    }
    summary, event_rows, trace_rows = [], [], []
    for name, (pol, budget, zero) in variants.items():
        agg, per_world, events = _run_variant(pol, cfg, assets, budget=budget, zero_proc=zero)
        summary.append({"reference": name, **agg})
        if name == "perfect_onset_oracle_5pct":
            for seed in SEEDS:
                w = generate_world(seed, cfg, "useful")
                r = run_episode(w, cfg, "oracle", densities=assets[1],
                                model=assets[0], budget_fraction=BUDGET, seed=seed)
                event_rows.extend(_event_diagnostics(seed, w, r, cfg))
                trace_rows.extend(_trace_rows(seed, w, r, cfg))

    # Ideal-observation detector: use the actual oracle schedule and treat any
    # post-onset sample before the deadline as immediately detectable.
    ideal = []
    for seed in SEEDS:
        w = generate_world(seed, cfg, "useful")
        r = run_episode(w, cfg, "oracle", densities=assets[1],
                        model=assets[0], budget_fraction=BUDGET, seed=seed)
        sc = score_episode(w, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"])
        timed = 0
        for e in w.events:
            onset, deadline = e["onset_ns"], e["onset_ns"] + cfg["scheduler"]["deadline_ms"] * 1e6
            if any(onset <= t <= deadline for l in _look_groups(r.ledger)
                   for t in l["applied_ns"]):
                timed += 1
        ideal.append({"seed": seed, "n_events": sc.n_eligible, "ideal_timely": timed,
                      "actual_late": int(sc.late), "actual_missed": int(sc.missed),
                      "alarms": int(len(r.alarms_ns))})
    idf = pd.DataFrame(ideal)
    summary.append({
        "reference": "ideal_observation_detector", "worlds": len(idf),
        "events": int(idf.n_events.sum()), "timely": int(idf.ideal_timely.sum()),
        "late": 0, "missed": 0,
        "actual_frozen_late": int(idf.actual_late.sum()),
        "actual_frozen_missed": int(idf.actual_missed.sum()),
        "false_alarms": int(idf.alarms.sum()), "idle_s": float("nan"),
        "p_fail": float(1 - idf.ideal_timely.sum() / max(idf.n_events.sum(), 1)),
        "timely_fraction": float(idf.ideal_timely.sum() / max(idf.n_events.sum(), 1)),
        "note": "offline counterfactual: any post-onset sample before deadline",
    })

    v2_event_rows = []
    for seed in SEEDS:
        w = generate_world(seed, cfg, "useful")
        r = run_episode(w, cfg, "oracle_v2", densities=assets[1],
                        model=assets[0], budget_fraction=BUDGET, seed=seed)
        v2_event_rows.extend(_event_diagnostics(seed, w, r, cfg))
    pd.DataFrame(summary).to_csv(out / "oracle_reference_comparison.csv", index=False)
    pd.DataFrame(event_rows).to_csv(out / "oracle_event_diagnostics.csv", index=False)
    pd.DataFrame(v2_event_rows).to_csv(out / "oracle_v2_event_diagnostics.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(out / "oracle_traces.csv", index=False)
    pd.DataFrame(ideal).to_csv(out / "ideal_observation_by_seed.csv", index=False)

    ev = pd.DataFrame(event_rows)
    reasons = ev.reason.value_counts().to_dict() if not ev.empty else {}
    (out / "oracle_root_cause_summary.json").write_text(json.dumps({
        "study": study.name, "seeds": SEEDS, "budget": BUDGET,
        "deadline_ms": DEADLINE_MS, "references": summary,
        "event_failure_reasons": reasons,
        "events": int(len(ev)),
        "events_with_post_onset_samples": int((ev.n_post_onset_samples > 0).sum()),
        "events_with_covering_look": int((ev.n_covering_looks > 0).sum()),
        "events_threshold_not_crossed": int((ev.reason == "threshold_not_crossed").sum()),
        "events_late": int((ev.outcome == "late").sum()),
        "events_missed": int((ev.outcome == "missed_after_observation").sum() +
                             (ev.outcome == "missed_no_post_sample").sum() +
                             (ev.outcome == "missed_no_covering_look").sum()),
    }, indent=2))
    print((out / "oracle_root_cause_summary.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else f"artifacts/{STUDY_ID}"))
