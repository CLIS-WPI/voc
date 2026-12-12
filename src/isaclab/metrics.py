"""Event scoring, false-alarm exposure and equal-cost comparison (R14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .constants import NS_PER_MS, NS_PER_S


@dataclass
class EpisodeScore:
    n_eligible: int
    timely: int
    late: int
    missed: int
    early: int
    duplicate: int
    false_alarms: int
    idle_s: float
    latency_ms: list[float]
    classifications: list[dict[str, Any]]
    mask_start_ns: int = 0
    mask_end_ns: int = 0
    excluded_events: int = 0

    @property
    def p_fail(self) -> float:
        return 1.0 - self.timely / self.n_eligible if self.n_eligible else float("nan")

    @property
    def fa_rate_per_min(self) -> float:
        return self.false_alarms / (self.idle_s / 60.0) if self.idle_s > 0 else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_eligible": self.n_eligible, "timely": self.timely, "late": self.late,
            "missed": self.missed, "early": self.early, "duplicate": self.duplicate,
            "false_alarms": self.false_alarms, "idle_s": self.idle_s,
            "idle_min": self.idle_s / 60.0,
            "p_fail": self.p_fail, "fa_rate_per_min": self.fa_rate_per_min,
            "latency_ms_median": float(np.median(self.latency_ms)) if self.latency_ms else None,
            "latency_ms_p95": float(np.percentile(self.latency_ms, 95)) if self.latency_ms else None,
            "latency_ms_n": len(self.latency_ms),
            "mask_start_ns": self.mask_start_ns, "mask_end_ns": self.mask_end_ns,
            "excluded_events": self.excluded_events,
        }


def poisson_upper_rate(k: int, exposure_min: float, confidence: float = 0.95) -> float:
    """One-sided Poisson upper confidence bound on a rate per minute."""
    if exposure_min <= 0:
        return float("nan")
    from scipy.stats import chi2
    upper_count = 0.5 * chi2.ppf(1.0 - (1.0 - confidence), 2 * (k + 1))
    return float(upper_count / exposure_min)


POST_EVENT_MS = 100.0  # alarms in [end, end+100 ms] are late/duplicate, never false


def score_episode(world, alarms_ns: Sequence[int], deadline_ms: float = 200.0,
                  warmup_s: float = 2.0, target_key: str = "robot-0",
                  matched_exposure: bool = False) -> EpisodeScore:
    """Score one episode.

    `matched_exposure=True` removes the same post-event window from idle exposure
    that the alarm rule already excludes from false alarms, so the numerator and
    the denominator of the false-alarm rate share one time mask. The default keeps
    the historical exposure for reproducing earlier results.
    """
    deadline_ns = int(deadline_ms * NS_PER_MS)
    warmup_ns = int(warmup_s * NS_PER_S)
    valid_end_ns = int(world.duration_ns)
    events = [e for e in world.events
              if warmup_ns <= e["onset_ns"] and e["end_ns"] <= valid_end_ns]
    excluded = len(world.events) - len(events)
    alarms = sorted(int(a) for a in alarms_ns
                    if warmup_ns <= int(a) <= valid_end_ns)
    matched_events: set[int] = set()
    classifications: list[dict[str, Any]] = []
    latency: list[float] = []
    timely = late = missed = early = duplicate = fa = 0
    consumed: set[int] = set()

    for a in alarms:
        # earliest unmatched onset that can still accept this alarm
        cand = [i for i, e in enumerate(events)
                if i not in matched_events and e["onset_ns"] <= a <= e["onset_ns"] + deadline_ns]
        if cand:
            i = min(cand, key=lambda j: events[j]["onset_ns"])
            matched_events.add(i)
            consumed.add(a)
            timely += 1
            latency.append((a - events[i]["onset_ns"]) / NS_PER_MS)
            classifications.append({"alarm_ns": a, "event": i, "class": "timely"})
            continue
        # late: after deadline but inside event or shortly after
        late_c = [i for i, e in enumerate(events)
                  if i not in matched_events and e["onset_ns"] + deadline_ns < a <= e["end_ns"] + 100 * NS_PER_MS]
        if late_c:
            i = min(late_c, key=lambda j: events[j]["onset_ns"])
            matched_events.add(i)
            late += 1
            classifications.append({"alarm_ns": a, "event": i, "class": "late"})
            continue
        # early: before an onset (but not during an event already started)
        early_c = [i for i, e in enumerate(events)
                   if a < e["onset_ns"] and (e["onset_ns"] - a) <= 1000 * NS_PER_MS]
        if early_c:
            early += 1
            classifications.append({"alarm_ns": a, "event": early_c[0], "class": "early"})
            # premature confirmation during idle time is also a false alarm
        # duplicate: same event window, first alarm already consumed
        dup_c = [i for i, e in enumerate(events)
                 if e["onset_ns"] <= a <= e["end_ns"] + 100 * NS_PER_MS]
        if dup_c:
            duplicate += 1
            classifications.append({"alarm_ns": a, "event": dup_c[0], "class": "duplicate"})
        if not dup_c and not early_c:
            fa += 1
            classifications.append({"alarm_ns": a, "class": "false"})
        elif early_c:
            fa += 1

    missed = len(events) - timely - late
    # eligible idle exposure: outside every labeled event, after warmup
    idle_ns = 0
    t = warmup_ns
    post_ns = int(POST_EVENT_MS * NS_PER_MS) if matched_exposure else 0
    for e in sorted(events, key=lambda x: x["onset_ns"]):
        lo = max(t, e["onset_ns"])
        idle_ns += max(0, lo - t)
        t = max(t, e["end_ns"] + post_ns)
    idle_ns += max(0, world.duration_ns - t)
    return EpisodeScore(
        n_eligible=len(events), timely=timely, late=late, missed=missed, early=early,
        duplicate=duplicate, false_alarms=fa, idle_s=idle_ns / NS_PER_S,
        latency_ms=latency, classifications=classifications,
        mask_start_ns=warmup_ns, mask_end_ns=valid_end_ns,
        excluded_events=excluded,
    )


def equal_cost_ok(realized_a: float, realized_b: float, tolerance_pp: float = 0.1) -> bool:
    return abs(realized_a - realized_b) * 100.0 <= tolerance_pp + 1e-12


def relative_saving(c0: float, c1: float) -> float:
    if c0 <= 0:
        return float("nan")
    return (c0 - c1) / c0


def aggregate_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_ev = sum(r["n_eligible"] for r in rows)
    timely = sum(r["timely"] for r in rows)
    late = sum(r["late"] for r in rows)
    missed = sum(r["missed"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    idle = sum(r["idle_s"] for r in rows)
    return {
        "n_worlds": n, "n_events": n_ev, "timely": timely, "late": late, "missed": missed,
        "p_fail": 1.0 - timely / n_ev if n_ev else float("nan"),
        "false_alarms": fa, "idle_s": idle,
        "fa_rate_per_min": fa / (idle / 60.0) if idle > 0 else float("nan"),
        "fa_upper_95_per_min": poisson_upper_rate(fa, idle / 60.0) if idle > 0 else float("nan"),
        "timely_fraction": timely / n_ev if n_ev else float("nan"),
    }
