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
        self.densities = densities
        self.refractory_ns = int(s["refractory_s"] * 1e9)
        self.reset_ns = 0
        self.alarms = 0
        self.updates = 0
        self.discarded = 0
        self.pending_key: tuple | None = None

    def recover(self) -> None:
        if self.W < 0:
            self.W = min(0.0, self.W + self.mu)

    def update(self, z: float | None, t_ns: int, key: tuple | None = None) -> bool:
        if z is None:
            return False
        if self.pending_key is not None and key is not None and key != self.pending_key:
            self.discarded += 1
            return False
        self.updates += 1
        llr = log_likelihood_ratio(float(z), self.densities) if self.densities else float(z)
        self.W = max(-self.h, self.W + llr)
        if self.W >= self.A:
            if t_ns >= self.reset_ns:
                self.alarms += 1
                self.W = 0.0
                self.reset_ns = t_ns + self.refractory_ns
                return True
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
        g = self.gid
        self.gid += 1
        look = Look(g, slots, tag)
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


POLICIES = {
    "periodic": PeriodicPolicy,
    "randomized": RandomizedPolicy,
    "fixed_burst": FixedBurstPolicy,
    "s0_decusum": DeCuSumPolicy,
    "traffic_only": TrafficOnlyPolicy,
    "fused_s2": FusedPolicy,
    "oracle": OraclePolicy,
    "oracle_v2": OracleV2Policy,
}


def build_policy(name: str, cfg: Mapping[str, Any], densities=None, seed: int = 0,
                 comms_enabled: bool = True):
    p = POLICIES[name](cfg, densities=densities, seed=seed)
    p.comms_enabled = comms_enabled
    if not comms_enabled:
        p.name = name + "_nocomms"
    return p
