"""Pilot policies sharing one detector, alarm rule, reset and refractory settings.

Policy differences are confined to *when* measurements are requested.  Only RF
scores update the detector.  Traffic forecasts may schedule acquisitions but can
never emit an alarm (T15).  Oracle knows onset times for scheduling only and must
still acquire and detect through the same detector; it is a reference, not a
proven optimum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .config import rng as make_rng
from .feasibility import TokenView, place
from .radio import fit_score_densities, log_likelihood_ratio
from .scheduler import SlotRequest


@dataclass
class Look:
    gid: int
    slots: list[int]
    tag: str = "look"


class DetectorState:
    def __init__(self, cfg: Mapping[str, Any], densities: Mapping[str, float] | None):
        s = cfg["scheduler"]
        self.A = float(s["decusum_A"])
        self.h = float(s["decusum_h"])
        self.mu = float(s["decusum_mu"])
        self.W = 0.0
        self.prior_logodds = 0.0
        self.prior_forecast_id = None
        self.densities = densities
        self.refractory_ns = int(s["refractory_s"] * 1e9)
        self.reset_ns = 0
        self.alarms = 0
        self.updates = 0
        self.discarded = 0
        self.attempted = 0
        self.invalid = 0
        self.scored = 0
        self.threshold_tested = 0
        self.refractory_suppressed = 0
        self.pending_key: tuple | None = None
        det = cfg["detector"] if isinstance(cfg, Mapping) and "detector" in cfg else {}
        self.kind = str(det.get("kind", "energy_llr"))
        raw_th = det.get("threshold", None)
        self.glrt_threshold = float("inf") if raw_th is None else float(raw_th)

    def recover(self) -> None:
        if self.W < 0:
            self.W = min(0.0, self.W + self.mu)

    def update(self, z: float | None, t_ns: int, key: tuple | None = None) -> bool:
        # Counters are shared with update_glrt so every policy reconciles:
        #   attempted = invalid + discarded + scored,  scored = threshold_tested.
        self.attempted += 1
        if z is None:
            self.invalid += 1
            return False
        if self.pending_key is not None and key is not None and key != self.pending_key:
            self.discarded += 1
            return False
        self.scored += 1
        self.threshold_tested += 1
        self.updates += 1
        llr = log_likelihood_ratio(float(z), self.densities) if self.densities else float(z)
        llr += float(np.clip(self.prior_logodds, -8.0, 8.0))
        self.W = max(-self.h, self.W + llr)
        if self.W >= self.A:
            if t_ns >= self.reset_ns:
                self.alarms += 1
                self.W = 0.0
                self.reset_ns = t_ns + self.refractory_ns
                return True
            self.refractory_suppressed += 1
            self.W = 0.0
        return False

    def update_glrt(self, score: float | None, t_ns: int) -> bool:
        """Per-look threshold. The F statistic is not added into the CUSUM.

        Forecast log-odds are ignored. An uncalibrated threshold is +inf, so a
        missing calibration abstains from alarms rather than borrowing A=8.
        """
        self.attempted += 1
        if score is None:
            self.invalid += 1
            return False
        self.scored += 1
        self.threshold_tested += 1
        self.updates += 1
        if float(score) >= self.glrt_threshold:
            if t_ns >= self.reset_ns:
                self.alarms += 1
                self.reset_ns = t_ns + self.refractory_ns
                return True
            self.refractory_suppressed += 1
            self.W = 0.0
        return False


class BasePolicy:
    name = "base"
    uses_traffic = False

    def __init__(self, cfg: Mapping[str, Any], densities=None, seed: int = 0):
        self.cfg = cfg
        s = cfg["scheduler"]
        self.L = int(s["burst_length"])
        self.spacing = int(s["burst_spacing_slots"])
        self.cooldown_ns = int(s["burst_cooldown_ms"] * 1e6)
        self.max_gap_ns = int(s["max_gap_ms"] * 1e6)
        self.theta = float(s["fused_theta"])
        self.ttl_ns = int(s["fused_ttl_ms"] * 1e6)
        self.det = DetectorState(cfg, densities)
        self.gid = 0
        self.pending: Look | None = None
        self.trigger_latch_ns: int | None = None
        self.last_look_ns: int | None = None
        self.last_complete_ns: int = -10**18
        self.rng = make_rng(seed, "policy", self.name)
        self.requests_made = 0
        self.comms_enabled = True

    def look_span_slots(self) -> int:
        return (self.L - 1) * self.spacing + 1

    def make_look(self, start_slot: int, n_slots: int, tag: str = "look") -> Look | None:
        slots = [start_slot + i * self.spacing for i in range(self.L)]
        slots = [s for s in slots if s < n_slots]
        if len(slots) < max(2, self.L // 3):
            return None
        return self._register_look(slots, tag)

    def _register_look(self, slots: list[int], tag: str) -> Look | None:
        if len(slots) < 2:
            return None
        g = self.gid
        self.gid += 1
        look = Look(g, list(slots), tag)
        self.pending = look
        self.last_look_ns = slots[0]
        self.requests_made += 1
        return look

    def to_requests(self, look: Look) -> list[SlotRequest]:
        return [SlotRequest(s, look.tag, look.gid) for s in look.slots]

    def can_start(self, t_ns: int) -> bool:
        return self.pending is None and (t_ns - self.last_complete_ns) >= self.cooldown_ns

    def on_complete(self, gid: int, t_ns: int) -> None:
        if self.pending is not None and self.pending.gid == gid:
            self.pending = None
        self.last_complete_ns = t_ns

    def decide(self, t_ns: int, slot: int, ctx: Mapping[str, Any]) -> list[Look]:
        raise NotImplementedError


class PeriodicPolicy(BasePolicy):
    name = "periodic"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.period_slots = max(self.look_span_slots(), int(round(
            self.L / max(self.cfg["scheduler"]["budget_fraction"], 1e-6))))
        self.next_slot = 0

    def decide(self, t_ns, slot, ctx):
        if self.pending is None and slot >= self.next_slot:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            self.next_slot = st + self.period_slots
            return [look] if look else []
        return []


class RandomizedPolicy(BasePolicy):
    name = "randomized"

    def decide(self, t_ns, slot, ctx):
        if not self.can_start(t_ns):
            return []
        tick = int(self.cfg["time"]["tick_slots"])
        p_look = min(1.0, self.cfg["scheduler"]["budget_fraction"] / self.L * tick)
        if self.rng.random() < p_look:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class FixedBurstPolicy(BasePolicy):
    """Contiguous (spacing 1) bursts at a fixed period."""
    name = "fixed_burst"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.spacing = 1
        self.next_slot = 0
        self.period_slots = max(2, int(round(self.L / max(
            self.cfg["scheduler"]["budget_fraction"], 1e-6))))

    def decide(self, t_ns, slot, ctx):
        if self.pending is None and slot >= self.next_slot:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"], "burst")
            self.next_slot = st + self.period_slots
            return [look] if look else []
        return []

    def __post_init__(self):
        pass


class DeCuSumPolicy(BasePolicy):
    name = "s0_decusum"

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        if self.pending is None and (t_ns - self.last_complete_ns) >= self.cooldown_ns:
            if self.det.W >= 0:
                st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
                look = self.make_look(st, ctx["n_slots"])
                return [look] if look else []
        return []


class ContinuousPhysicalPolicy(BasePolicy):
    """Reference A: unrestricted physical aperture with adjacent samples."""

    name = "continuous_physical"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.L = 2
        self.spacing = 1

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        start = slot + int(self.cfg["time"]["ctrl_delay_slots"] +
                           self.cfg["time"]["lead_slots"])
        look = self.make_look(start, ctx["n_slots"])
        return [look] if look else []


class ContinuousBudgetedPolicy(BasePolicy):
    """Reference B: 5% budget with a feasible two-sample aperture."""

    name = "continuous_budgeted"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.L = 2
        self.spacing = 20
        self.initial_offset_slots = 10

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        start = slot + int(self.cfg["time"]["ctrl_delay_slots"] +
                           self.cfg["time"]["lead_slots"]) + self.initial_offset_slots
        look = self.make_look(start, ctx["n_slots"])
        return [look] if look else []


class CorrectedDeCuSumPolicy(BasePolicy):
    """Explicit fallback/recovery DE-CuSum variant for scheduler semantics."""

    name = "de_cusum_corrected"

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        if not self.can_start(t_ns):
            return []
        self.det.recover()
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        if self.det.W >= 0 or stale:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] +
                            self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class TrafficOnlyPolicy(BasePolicy):
    name = "traffic_only"
    uses_traffic = True

    def decide(self, t_ns, slot, ctx):
        p = ctx.get("forecast", 0.0)
        age = ctx.get("age_s", 1e9)
        trigger = p >= self.theta and age * 1e9 <= self.ttl_ns
        if trigger:
            self.trigger_latch_ns = t_ns
        latched = (self.trigger_latch_ns is not None and
                   (t_ns - self.trigger_latch_ns) <= self.ttl_ns)
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        ready = self.pending is None
        if not ready:
            return []
        if latched or self.can_start(t_ns) and stale:
            self.trigger_latch_ns = None
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class FusedPolicy(BasePolicy):
    name = "fused_s2"
    uses_traffic = True

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = ctx.get("forecast", 0.0)
        age = ctx.get("age_s", 1e9)
        trigger = self.comms_enabled and p >= self.theta and age * 1e9 <= self.ttl_ns
        if trigger:
            self.trigger_latch_ns = t_ns
        latched = (self.comms_enabled and self.trigger_latch_ns is not None and
                   (t_ns - self.trigger_latch_ns) <= self.ttl_ns)
        stale = self.comms_enabled and (self.last_complete_ns < 0 or
                                        (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        base = self.det.W >= 0
        ready = self.pending is None
        if not ready:
            return []
        if latched or (self.can_start(t_ns) and (base or stale)):
            self.trigger_latch_ns = None
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class OraclePolicy(BasePolicy):
    name = "oracle"
    uses_onsets = True

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        span_ns = self.look_span_slots() * slot_ns
        upcoming = [e for e in ctx.get("oracle_onsets", []) if e > t_ns - 50_000_000]
        near = [e for e in upcoming if e - span_ns <= t_ns <= e + span_ns]
        near_event = any(t_ns - 50_000_000 < e <= t_ns + 1_000_000_000 for e in upcoming)
        stale = ((self.last_complete_ns < 0 or
                  (t_ns - self.last_complete_ns) >= self.max_gap_ns) and not near_event)
        if near or (stale and self.can_start(t_ns)):
            base = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            if near:
                base = max(base, int(round((near[0] - span_ns / 2.0) / slot_ns)))
            look = self.make_look(base, ctx["n_slots"], "oracle")
            return [look] if look else []
        return []


class OracleV2Policy(OraclePolicy):
    """Versioned diagnostic oracle with a 1 s post-onset search horizon.

    The original oracle drops an event from its future list 50 ms after onset.
    That allows only one look after onset and cannot refill a detector that
    starts below zero.  V2 keeps the event eligible for 1 s after onset so
    consecutive looks can accumulate evidence.  It still uses only the onset
    time and the common detector; it is not an upper bound.
    """

    name = "oracle_v2"

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        span_ns = self.look_span_slots() * slot_ns
        upcoming = [e for e in ctx.get("oracle_onsets", []) if e > t_ns - 1_000_000_000]
        near = [e for e in upcoming if e - span_ns <= t_ns <= e + 1_000_000_000]
        near_event = any(t_ns - 50_000_000 < e <= t_ns + 1_000_000_000 for e in upcoming)
        stale = ((self.last_complete_ns < 0 or
                  (t_ns - self.last_complete_ns) >= self.max_gap_ns) and not near_event)
        if near or (stale and self.can_start(t_ns)):
            base = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            if near:
                base = max(base, int(round((near[0] - span_ns / 2.0) / slot_ns)))
            look = self.make_look(base, ctx["n_slots"], "oracle")
            return [look] if look else []
        return []


class CommPriorFusedPolicy(FusedPolicy):
    """Fused scheduling with a causal communication-derived detector prior."""

    name = "fused_prior"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prior_weight = 1.0
        self._prior_consumed = False
        self._last_prior = None

    def decide(self, t_ns, slot, ctx):
        self.det.prior_logodds = 0.0
        p = float(np.clip(ctx.get("forecast", 0.0), 1e-4, 1.0 - 1e-4))
        age = float(ctx.get("age_s", 1e9))
        usable = age * 1e9 <= self.ttl_ns
        vintage = ctx.get("forecast_id")
        if usable and vintage is not None and vintage != self._last_prior:
            self.det.prior_logodds = self.prior_weight * np.log(p / (1.0 - p))
            self.det.prior_forecast_id = vintage
            self._last_prior = vintage
            self._prior_consumed = True
        return super().decide(t_ns, slot, ctx)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-float(np.clip(x, -30.0, 30.0))))


def _posterior(forecast: float, statistic: float) -> float:
    p = float(np.clip(forecast, 1e-6, 1.0 - 1e-6))
    return _sigmoid(np.log(p / (1.0 - p)) + float(np.clip(statistic, -8.0, 8.0)))


class PriorOnlyFusedPolicy(CommPriorFusedPolicy):
    """Arm C: radio-only scheduling, communication-informed detector prior."""

    name = "fused_prior_nocomms"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.comms_enabled = False


class FixedPriorPolicy(FixedBurstPolicy):
    """Fixed acquisition trace with a communication-informed detector prior."""

    name = "fixed_burst_prior"

    def decide(self, t_ns, slot, ctx):
        p = float(np.clip(ctx.get("forecast", 0.0), 1e-4, 1.0 - 1e-4))
        age = float(ctx.get("age_s", 1e9))
        self.det.prior_logodds = (np.log(p / (1.0 - p))
                                  if age * 1e9 <= self.ttl_ns else 0.0)
        return super().decide(t_ns, slot, ctx)


class BayesAdaptivePolicy(BasePolicy):
    """Candidate Bayesian adaptive scheduler (development diagnostic)."""

    name = "bayes_adaptive"
    uses_traffic = True

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = float(ctx.get("forecast", 0.0))
        age = float(ctx.get("age_s", 1e9))
        posterior = _posterior(p, self.det.W)
        armed = posterior >= 0.55 and age * 1e9 <= self.ttl_ns
        if armed:
            self.trigger_latch_ns = t_ns
        latched = (self.trigger_latch_ns is not None and
                   (t_ns - self.trigger_latch_ns) <= self.ttl_ns)
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        if self.pending is not None:
            return []
        if latched or (self.can_start(t_ns) and (posterior >= 0.55 or self.det.W >= 0 or stale)):
            self.trigger_latch_ns = None
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class VoISchedulingPolicy(BasePolicy):
    """Candidate value-of-information scheduler using a declared loss model."""

    name = "voi_scheduling"
    uses_traffic = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detect_prob = 0.80
        self.cost = 0.25
        self.false_alarm_cost = 0.10

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = float(ctx.get("forecast", 0.0))
        age = float(ctx.get("age_s", 1e9))
        posterior = _posterior(p, self.det.W)
        if self.pending is not None or not self.can_start(t_ns):
            return []
        q_wait = posterior
        q_sense = (self.cost + (1.0 - posterior) * self.false_alarm_cost +
                   posterior * (1.0 - self.detect_prob))
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        cue_action = (q_wait - q_sense > 0.0 and posterior >= 0.25 and
                      age * 1e9 <= self.ttl_ns)
        if not cue_action and not stale:
            return []
        st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
        look = self.make_look(st, ctx["n_slots"])
        return [look] if look else []


class PredictiveReservationPolicy(BasePolicy):
    """Candidate reservation scheduler that shifts the burst after a cue."""

    name = "predictive_reservation"
    uses_traffic = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reserve_slots = 20

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = float(ctx.get("forecast", 0.0))
        age = float(ctx.get("age_s", 1e9))
        if self.pending is not None or not self.can_start(t_ns):
            return []
        if p >= self.theta and age * 1e9 <= self.ttl_ns:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] +
                            self.cfg["time"]["lead_slots"]) + self.reserve_slots
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        if stale:
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class CommAssistedDeCuSumPolicy(BasePolicy):
    """Candidate communication-assisted DE-CuSum with an onset-aligned burst."""

    name = "comm_de_cusum"
    uses_traffic = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_lead_slots = 10

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = float(ctx.get("forecast", 0.0))
        age = float(ctx.get("age_s", 1e9))
        trigger = p >= self.theta and age * 1e9 <= self.ttl_ns
        if trigger:
            self.trigger_latch_ns = t_ns
        latched = (self.trigger_latch_ns is not None and
                   (t_ns - self.trigger_latch_ns) <= self.ttl_ns)
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        if self.pending is not None:
            return []
        if latched or (self.can_start(t_ns) and (self.det.W >= 0 or stale)):
            self.trigger_latch_ns = None
            extra = self.extra_lead_slots if trigger else 0
            st = slot + int(self.cfg["time"]["ctrl_delay_slots"] +
                            self.cfg["time"]["lead_slots"]) + extra
            look = self.make_look(st, ctx["n_slots"])
            return [look] if look else []
        return []


class BayesianVoIPolicy(BayesAdaptivePolicy):
    """Candidate combined Bayesian posterior and VoI scheduler."""

    name = "bayes_voi"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detect_prob = 0.80
        self.cost = 0.20
        self.false_alarm_cost = 0.08

    def decide(self, t_ns, slot, ctx):
        self.det.recover()
        p = float(ctx.get("forecast", 0.0))
        age = float(ctx.get("age_s", 1e9))
        posterior = _posterior(p, self.det.W)
        if self.pending is not None or not self.can_start(t_ns):
            return []
        q_wait = posterior
        q_sense = (self.cost + (1.0 - posterior) * self.false_alarm_cost +
                   posterior * (1.0 - self.detect_prob))
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        cue_action = (q_wait - q_sense > 0.0 and posterior >= 0.35 and
                      age * 1e9 <= self.ttl_ns)
        if not cue_action and not stale:
            return []
        st = slot + int(self.cfg["time"]["ctrl_delay_slots"] + self.cfg["time"]["lead_slots"])
        look = self.make_look(st, ctx["n_slots"])
        return [look] if look else []


class GlrtGeometryPolicy(BasePolicy):
    """Feasible GLRT look. Communication changes only when a look is placed.

    Every arm uses this class with the same fallback, geometry, cooldown and
    placement code. Without a usable cue a look starts on the maximum-gap rule.
    With one (and a cooldown of `burst_cooldown_ms` since the last look) the look is
    either reserved to end at the forecast horizon (`cue_placement=horizon`) or
    started at once (`immediate`). No onset time, future grant or score is read.
    The sensing-only arm is this class with the cue switched off.
    """

    name = "glrt_uniform"
    geometry = "uniform"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.placement_log: list[dict] = []
        self.cue_log: list[dict] = []
        self.infeasible = 0
        # Phase 4 (age correction): counters and trace. Nothing here changes a default arm.
        self.counters: dict[str, int] = {"skipped_remaining": 0, "skipped_timestamp": 0, "displaced_baseline": 0,
                                         "cue_triggers": 0}
        self._trace: dict = {}
        self._last_created_ns = -1
        self._age_rng = make_rng(int(kwargs.get("seed", 0)), "age_shuffle")
        # A cue-triggered look must be allowed to precede the max-gap fallback, so the
        # cue cooldown is its own setting (default: the historical burst cooldown).
        det = self.cfg.get("detector", {})
        if det.get("cue_cooldown_ms") is not None:
            self.cooldown_ns = int(float(det["cue_cooldown_ms"]) * 1e6)
        # The generator starts tasks on a 0.1 s lattice, so a fixed-phase periodic look
        # sequence aliases with event onsets and its result depends on which period
        # happens to line up. A per-world random initial phase, drawn from the world
        # seed alone (so paired arms share it), removes that dependence.
        self.phase_ns = 0
        if bool(det.get("fallback_random_phase", True)):
            slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
            span = self.max_gap_ns + int(int(det.get("aperture_slots", 132)) * slot_ns)
            g = make_rng(int(kwargs.get("seed", 0)), "fallback_phase")
            self.phase_ns = int(g.uniform(0.0, float(span)))
        if bool(self.cfg.get("detector", {}).get("sham", False)):
            self.name = type(self).name + "_sham"

    def _cue(self, ctx) -> tuple[bool, float, float]:
        det = self.cfg.get("detector", {})
        if bool(det.get("sham", False)):
            p = float(ctx.get("forecast_sham", 0.0))
            age = float(ctx.get("forecast_sham_age", 1e9))
            use_cue = True
        else:
            p = float(ctx.get("forecast", 0.0))
            age = float(ctx.get("age_s", 1e9))
            use_cue = bool(self.comms_enabled)
        usable = use_cue and p >= self.theta and age * 1e9 <= self.ttl_ns
        return usable, p, age

    def _place(self, t_ns, slot, ctx, start, trigger, shifted, p, age, note=""):
        det = self.cfg.get("detector", {})
        ctrl = int(self.cfg["time"]["ctrl_delay_slots"])
        aperture = int(det.get("aperture_slots", 132))
        n_req = int(det.get("samples", 6))
        view = ctx.get("token_view")
        n_slots = int(ctx["n_slots"])
        row = {"time_ns": int(t_ns), "trigger": bool(trigger), "shifted": bool(shifted),
               "cue_p": float(p), "cue_age_s": float(age), "requested_n": n_req,
               "cue_placement": str(det.get("cue_placement", "horizon")), "note": note, **self._trace}
        if not isinstance(view, TokenView) or start >= n_slots:
            self.infeasible += 1
            self.placement_log.append({**row, "reason": "no_token_view", "n_slots": 0,
                                       "start_slot": None, "end_slot": None})
            return []
        placed = place(self.geometry, start, aperture, n_req, view, slot + ctrl)
        row.update({"reason": placed.reason, "n_slots": len(placed.slots),
                    "start_slot": int(placed.slots[0]) if placed.slots else None,
                    "end_slot": int(placed.slots[-1]) if placed.slots else None})
        self.placement_log.append(row)
        if not placed.feasible or placed.slots[-1] >= n_slots:
            self.infeasible += 1
            return []
        look = self._register_look(list(placed.slots), self.geometry)
        row["gid"] = look.gid if look else None
        return [look] if look else []

    def _log_cue(self, t_ns: int, reason: str, p: float) -> None:
        """Run-length log of decision ticks at which a usable cue was present, with what became
        of it. Evaluation only: nothing reads it back into a decision."""
        tick_ns = int(self.cfg["time"]["tick_slots"] * float(self.cfg["time"]["slot_duration_s"]) * 1e9)
        last = self.cue_log[-1] if self.cue_log else None
        if (last is not None and last["reason"] == reason
                and t_ns - last["end_ns"] <= tick_ns):
            last["end_ns"] = int(t_ns)
            last["n_ticks"] += 1
            last["p_max"] = max(last["p_max"], float(p))
        else:
            self.cue_log.append({"start_ns": int(t_ns), "end_ns": int(t_ns), "reason": reason,
                                 "n_ticks": 1, "p_max": float(p)})

    def decide(self, t_ns, slot, ctx):
        det = self.cfg.get("detector", {})
        cue, p, age = self._cue(ctx)
        if self.pending is not None:
            if cue:
                self._log_cue(t_ns, "ignored_pending", p)
            return []
        cooled = (t_ns - self.last_complete_ns) >= self.cooldown_ns
        if cue and not cooled:
            self._log_cue(t_ns, "ignored_cooldown", p)
        trigger = bool(cue and cooled)
        if self.last_complete_ns < 0:
            stale = t_ns >= self.phase_ns
        else:
            stale = (t_ns - self.last_complete_ns) >= self.max_gap_ns
        self._trace = self._forecast_trace(t_ns, ctx) if cue else {}
        if not trigger and not stale:
            return []
        ctrl = int(self.cfg["time"]["ctrl_delay_slots"])
        lead = int(self.cfg["time"]["lead_slots"])
        aperture = int(det.get("aperture_slots", 132))
        start = slot + ctrl + lead
        shifted = False
        if trigger and str(det.get("cue_placement", "horizon")) == "horizon":
            s2 = self._horizon_start(start, t_ns, ctx, det, aperture)
            if s2 is None:
                # The corrected horizon cannot be used causally (remaining time shorter than the look, or the
                # forecast timestamps are not trustworthy): predeclared fallback to the sensing-only rule.
                self._log_cue(t_ns, "skipped_" + self._trace.get("skip", "unusable"), p)
                trigger = False
                if not stale:
                    return []
            else:
                start, shifted = s2, True
        if trigger:
            self._log_cue(t_ns, "triggered", p)
            self.counters["cue_triggers"] += 1
            if stale:
                self.counters["displaced_baseline"] += 1     # a baseline look was due at this tick and is replaced
        return self._place(t_ns, slot, ctx, start, trigger, shifted, p, age)

    def _forecast_trace(self, t_ns: int, ctx) -> dict:
        """Observable clock fields of the forecast in view (evaluation log only; the decision reads none of them
        unless `detector.age_correction` is set, and then only the enqueue and delivery stamps)."""
        c, d = ctx.get("forecast_enqueued_ns"), ctx.get("forecast_delivered_ns")
        ok = c is not None and d is not None
        return {"forecast_id": ctx.get("forecast_id"), "enqueued_ns": c, "delivered_ns": d,
                "residence_ms": (d - c) / 1e6 if ok else None,
                "forecast_age_ms": (t_ns - c) / 1e6 if c is not None else None,
                "sched_wait_ms": (t_ns - d) / 1e6 if d is not None else None}

    def _extra_age_ms(self, t_ns: int, ctx, mode: str) -> float | None:
        """Observable queue residence of the forecast in view, or None when its timestamps cannot be trusted.

        `queue` reads the enqueue stamp and the delivery stamp; residence is delivery minus enqueue. Untrusted:
        a stamp is absent, delivery precedes enqueue (negative), delivery is in the future of the decision, the
        residence exceeds the cue TTL (a stale or corrupt stamp), or the forecast is older than one already seen
        (reordered). `shuffled` ignores the forecast and draws an age from a pre-generated tuning stream."""
        if mode == "shuffled":
            stream = self.cfg["detector"].get("age_stream_ms")
            if not stream:
                return None
            return float(stream[int(self._age_rng.integers(0, len(stream)))])
        c, d = ctx.get("forecast_enqueued_ns"), ctx.get("forecast_delivered_ns")
        if c is None or d is None:
            self._trace["skip"] = "timestamp"
            return None
        c, d = int(c), int(d)
        if d < c or d > t_ns or (d - c) > self.ttl_ns or c < self._last_created_ns:
            self._trace["skip"] = "timestamp"
            return None
        self._last_created_ns = c
        return (d - c) / 1e6

    def _horizon_start(self, start, t_ns, ctx, det, aperture):
        slot_s = float(self.cfg["time"]["slot_duration_s"])
        h_ms = det.get("cue_horizon_ms")
        h_ms = float(self.cfg["traffic"]["forecast_horizon_ms"]) if h_ms is None else float(h_ms)
        mode = str(det.get("age_correction", "none"))
        if mode != "none":
            extra = self._extra_age_ms(t_ns, ctx, mode)
            if extra is None:
                self.counters["skipped_timestamp"] += 1
                self._trace.setdefault("skip", "timestamp")
                return None
            h_eff = h_ms - extra
            self._trace.update({"age_mode": mode, "extra_age_ms": extra, "h_base_ms": h_ms, "remaining_ms": h_eff})
            if h_eff < aperture * slot_s * 1e3:        # the look cannot end at the target: never backdate samples
                self.counters["skipped_remaining"] += 1
                self._trace["skip"] = "remaining"
                return None
            h_ms = h_eff
        horizon = int(round(h_ms * 1e-3 / slot_s))
        return start + max(0, horizon - aperture)


class GlrtEndpointPolicy(GlrtGeometryPolicy):
    name = "glrt_endpoint"
    geometry = "endpoint"


class GlrtTrueLeadDiagnostic(GlrtGeometryPolicy):
    """DIAGNOSTIC ONLY (Phase 3). A cue triggers exactly as in the fixed-horizon arm, but the look is placed from the
    event-specific TRUE onset: it starts at max(earliest feasible slot, onset slot) for the next eligible onset in
    [decision tick - 150 ms, decision tick + 450 ms], plus a fixed offset (`true_lead_offset_ms`, default 0); a cue with no such onset (a false or cancelled cue) falls back to
    the locked fixed horizon, so the arm never ignores a cue because it knows the cue is false. Privilege: the exact onset
    time of the next event. It is not a causal controller and never a comparator for a claim.
    """

    name = "glrt_true_lead_diagnostic"
    uses_onsets = True

    def _horizon_start(self, start, t_ns, ctx, det, aperture):
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        cand = [int(o) for o in ctx.get("oracle_onsets", []) if t_ns - 150_000_000 <= int(o) <= t_ns + 450_000_000]
        if not cand:
            return super()._horizon_start(start, t_ns, ctx, det, aperture)
        off = int(round(float(det.get("true_lead_offset_ms", 0.0)) * 1e6 / slot_ns))
        return max(start, int(min(cand) // slot_ns) + off)


class GlrtOracleDiagnostic(GlrtGeometryPolicy):
    """DIAGNOSTIC ONLY. Starts a feasible look at the true onset.

    It reads the labelled onsets, so it is not a causal controller and is never a
    comparator for a claim. It shows what the same detector and the same bucket
    allow when the look is aligned to the event.
    """

    name = "glrt_oracle_diagnostic"
    uses_onsets = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._used_onsets: set[int] = set()

    def decide(self, t_ns, slot, ctx):
        if self.pending is not None:
            return []
        slot_ns = float(self.cfg["time"]["slot_duration_s"]) * 1e9
        ctrl = int(self.cfg["time"]["ctrl_delay_slots"])
        lead = int(self.cfg["time"]["lead_slots"])
        earliest = slot + ctrl + lead
        for onset in ctx.get("oracle_onsets", []):
            onset = int(onset)
            if onset in self._used_onsets:
                continue
            target = int(onset // slot_ns)
            if earliest - 4 <= target <= earliest + 40:
                self._used_onsets.add(onset)
                return self._place(t_ns, slot, ctx, max(earliest, target), True, True,
                                   1.0, 0.0, note="oracle_onset")
        stale = (self.last_complete_ns < 0 or
                 (t_ns - self.last_complete_ns) >= self.max_gap_ns)
        if stale:
            return self._place(t_ns, slot, ctx, earliest, False, False, 0.0, 0.0)
        return []


POLICIES = {
    "periodic": PeriodicPolicy,
    "randomized": RandomizedPolicy,
    "fixed_burst": FixedBurstPolicy,
    "s0_decusum": DeCuSumPolicy,
    "de_cusum_corrected": CorrectedDeCuSumPolicy,
    "continuous_physical": ContinuousPhysicalPolicy,
    "continuous_budgeted": ContinuousBudgetedPolicy,
    "traffic_only": TrafficOnlyPolicy,
    "fused_s2": FusedPolicy,
    "oracle": OraclePolicy,
    "oracle_v2": OracleV2Policy,
    "fused_prior": CommPriorFusedPolicy,
    "fused_prior_nocomms": PriorOnlyFusedPolicy,
    "fixed_burst_prior": FixedPriorPolicy,
    "bayes_adaptive": BayesAdaptivePolicy,
    "voi_scheduling": VoISchedulingPolicy,
    "predictive_reservation": PredictiveReservationPolicy,
    "comm_de_cusum": CommAssistedDeCuSumPolicy,
    "bayes_voi": BayesianVoIPolicy,
    "glrt_uniform": GlrtGeometryPolicy,
    "glrt_endpoint": GlrtEndpointPolicy,
    "glrt_oracle_diagnostic": GlrtOracleDiagnostic,
    "glrt_true_lead_diagnostic": GlrtTrueLeadDiagnostic,
}


def build_policy(name: str, cfg: Mapping[str, Any], densities=None, seed: int = 0,
                 comms_enabled: bool = True):
    p = POLICIES[name](cfg, densities=densities, seed=seed)
    p.comms_enabled = comms_enabled
    if not comms_enabled:
        p.name = name + "_nocomms"
    return p
