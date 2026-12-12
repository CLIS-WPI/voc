"""Common causal token-bucket scheduler shared by every policy.

Admission happens at the request arrival time.  A shared acquisition is charged
once even when it observes several targets.  Grants are reservations; a busy
radio opportunity can still waste a reserved probe, which is recorded separately
from used resource elements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class SlotRequest:
    slot: int
    tag: str = "look"
    group: int = -1


@dataclass
class Admission:
    slot: int
    tag: str
    group: int
    granted: bool
    shared: bool
    reason: str
    arrival_slot: int
    tokens_before: float = 0.0
    tokens_after: float = 0.0


@dataclass
class SchedulerState:
    budget_fraction: float
    n_slots: int
    capacity: float = 1.5
    refill_per_slot: float | None = None
    tokens: float = 0.0
    granted_slots: dict[int, str] = field(default_factory=dict)
    requested: int = 0
    granted: int = 0
    shared: int = 0
    denied_budget: int = 0
    denied_other: int = 0
    reserved_unused: int = 0
    used: int = 0
    total_cap: int = 0

    def __post_init__(self) -> None:
        if self.refill_per_slot is None:
            self.refill_per_slot = self.budget_fraction
        self.total_cap = int(self.budget_fraction * self.n_slots)
        self.tokens = float(self.capacity)


class CommonScheduler:
    def __init__(self, budget_fraction: float, n_slots: int, capacity: float = 1.5,
                 shared: bool = True, strict_order: bool = False):
        """`strict_order` guarantees the bucket is replayed in slot order.

        The default keeps the historical admission rule, which charges a request
        for an earlier slot against the later bucket state. With capacity 1.5
        and unit spends that rule can only deny more, never grant more, than an
        in-order replay, so it did not inflate any historical result. With
        `strict_order` such a request is denied explicitly as `retroactive`.
        """
        self.strict_order = bool(strict_order)
        self.s = SchedulerState(budget_fraction=float(budget_fraction), n_slots=int(n_slots),
                                capacity=float(capacity))
        self.ledger: list[dict[str, Any]] = []
        self.admissions: list[Admission] = []

    def _projected(self, slot: int) -> float:
        now = self.s
        # tokens available at future slot after refill, minus all reservations
        refill = now.refill_per_slot or 0.0
        elapsed = max(0, slot - min(now.granted_slots, default=slot))
        reserved_future = sum(1 for sl in now.granted_slots if sl >= slot)
        # conservative: current tokens plus refill up to slot minus one per future reservation
        return now.tokens + refill * max(0, elapsed) - reserved_future

    def admit(self, requests: Iterable[SlotRequest], now_slot: int,
              busy: Any = None) -> list[Admission]:
        out: list[Admission] = []
        for r in requests:
            self.s.requested += 1
            before = float(self.s.tokens)
            def emit(a: Admission) -> None:
                a.tokens_before = before
                a.tokens_after = float(self.s.tokens)
                out.append(a)
            if r.slot < now_slot:
                emit(Admission(r.slot, r.tag, r.group, False, False,
                               "too_late", now_slot))
                self.s.denied_other += 1
                continue
            if r.slot in self.s.granted_slots:
                self.s.shared += 1
                emit(Admission(r.slot, r.tag, r.group, True, True,
                               "shared_acquisition", now_slot))
                continue
            if self.s.granted >= self.s.total_cap:
                emit(Admission(r.slot, r.tag, r.group, False, False,
                               "episode_cap", now_slot))
                self.s.denied_budget += 1
                continue
            if self.s.granted + 1 > self.s.total_cap:
                emit(Admission(r.slot, r.tag, r.group, False, False,
                               "episode_cap", now_slot))
                self.s.denied_budget += 1
                continue
            # Refill continuously up to the requested slot.
            refill = self.s.refill_per_slot or 0.0
            ann = getattr(self, "_last_slot", now_slot)
            if self.strict_order and r.slot < ann:
                emit(Admission(r.slot, r.tag, r.group, False, False,
                               "retroactive", now_slot))
                self.s.denied_other += 1
                continue
            self.s.tokens = min(self.s.capacity, self.s.tokens + max(0, r.slot - ann) * refill)
            self._last_slot = max(ann, r.slot)
            if self.s.tokens < 1.0:
                emit(Admission(r.slot, r.tag, r.group, False, False,
                               "token_bucket", now_slot))
                self.s.denied_budget += 1
                continue
            self.s.tokens -= 1.0
            self.s.granted += 1
            self.s.granted_slots[r.slot] = r.tag
            emit(Admission(r.slot, r.tag, r.group, True, False, "granted", now_slot))
        self.admissions.extend(out)
        return out

    def token_view(self, arrival_slot: int):
        """Read-only snapshot. Admission remains the only writer."""
        from .feasibility import TokenView
        last = getattr(self, "_last_slot", int(arrival_slot))
        return TokenView(
            tokens=float(self.s.tokens),
            capacity=float(self.s.capacity),
            refill_per_slot=float(self.s.refill_per_slot or 0.0),
            last_slot=int(last),
            granted_slots=set(self.s.granted_slots),
            remaining_cap=int(self.s.total_cap - self.s.granted),
        )

    def apply(self, slot: int, busy: bool) -> bool:
        """Book an acquired sample.  Returns True if a probe was actually used."""
        if slot not in self.s.granted_slots:
            return False
        if busy:
            self.s.reserved_unused += 1
            self.ledger.append({"slot": slot, "used": 0, "reserved_unused": 1,
                                "reason": "busy_opportunity"})
            return False
        self.s.used += 1
        self.ledger.append({"slot": slot, "used": 1, "reserved_unused": 0,
                            "reason": "used"})
        return True

    def summary(self) -> dict[str, Any]:
        s = self.s
        return {
            "budget_fraction": s.budget_fraction,
            "n_slots": s.n_slots,
            "total_cap": s.total_cap,
            "requested": s.requested,
            "granted": s.granted,
            "shared": s.shared,
            "denied_budget": s.denied_budget,
            "denied_other": s.denied_other,
            "reserved_unused": s.reserved_unused,
            "used": s.used,
            "realized_fraction": s.used / s.n_slots if s.n_slots else 0.0,
            "granted_fraction": s.granted / s.n_slots if s.n_slots else 0.0,
            "tokens_end": s.tokens,
        }

    def conservation_ok(self) -> bool:
        s = self.s
        # every requested slot is either granted, shared, or denied; used+unused<=granted
        accounted = s.granted + s.shared + s.denied_budget + s.denied_other
        return (accounted == s.requested and
                s.used + s.reserved_unused <= s.granted and
                s.granted <= s.total_cap)
