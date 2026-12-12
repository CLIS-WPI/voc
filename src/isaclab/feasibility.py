"""Deterministic feasibility of a proposed acquisition under the token bucket.

This replays the same refill, capacity clip and spend as `CommonScheduler.admit`.
It does not grant anything. A schedule that borrows from future refill, repeats
a slot, or spends a token it does not have is rejected before the radio is called.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenView:
    tokens: float
    capacity: float
    refill_per_slot: float
    last_slot: int
    granted_slots: set[int] = field(default_factory=set)
    remaining_cap: int = 10**9

    def copy(self) -> "TokenView":
        return TokenView(self.tokens, self.capacity, self.refill_per_slot,
                         self.last_slot, set(self.granted_slots), self.remaining_cap)


@dataclass(frozen=True)
class Placement:
    slots: tuple[int, ...]
    requested: int
    kind: str
    reason: str

    @property
    def feasible(self) -> bool:
        return bool(self.slots) and self.reason in ("ok", "reduced_count")


def replay(slots: list[int], view: TokenView, arrival_slot: int) -> tuple[bool, str, TokenView]:
    """Replay admission of `slots` in order. Returns (all_granted, reason, end_state)."""
    state = view.copy()
    if state.last_slot is None:
        state.last_slot = arrival_slot
    for slot in slots:
        if slot < arrival_slot:
            return False, "too_late", state
        if slot in state.granted_slots:
            return False, "already_reserved", state
        if state.remaining_cap < 1:
            return False, "episode_cap", state
        elapsed = max(0, int(slot) - int(state.last_slot))
        state.tokens = min(state.capacity, state.tokens + elapsed * state.refill_per_slot)
        state.last_slot = max(int(state.last_slot), int(slot))
        if state.tokens < 1.0:
            return False, "token_bucket", state
        state.tokens -= 1.0
        state.remaining_cap -= 1
        state.granted_slots.add(int(slot))
    return True, "granted", state


def _min_gap(view: TokenView) -> int:
    """Slots required to recover one token after the bucket has been spent to zero."""
    refill = view.refill_per_slot
    if refill <= 0:
        return 10**9
    return int(np_ceil(1.0 / refill))


def np_ceil(x: float) -> int:
    import math
    return int(math.ceil(x - 1e-12))


def propose_uniform(start: int, n_samples: int, aperture_slots: int) -> list[int]:
    if n_samples < 2 or aperture_slots < 1:
        return []
    step = aperture_slots / (n_samples - 1)
    slots = [int(round(start + i * step)) for i in range(n_samples)]
    # Integer rounding can collide. Nudge forward without leaving the aperture.
    end = start + aperture_slots
    fixed: list[int] = []
    prev = start - 1
    for s in slots:
        s = max(s, prev + 1)
        if s > end:
            return []
        fixed.append(s)
        prev = s
    fixed[0] = start
    fixed[-1] = end
    if len(set(fixed)) != len(fixed):
        return []
    return fixed


def propose_endpoint(start: int, n_samples: int, aperture_slots: int, min_gap: int) -> list[int]:
    """Two groups at the ends, separated by at least `min_gap` slots.

    Adjacent samples inside a group are also `min_gap` apart. A tighter cluster
    is not proposed: the bucket cannot grant it, and the unconstrained cluster
    is reported by `unconstrained_endpoint` instead.
    """
    if n_samples < 2 or min_gap < 1:
        return []
    n1 = n_samples // 2
    n2 = n_samples - n1
    end = start + aperture_slots
    left = [start + i * min_gap for i in range(n1)]
    right = [end - (n2 - 1 - i) * min_gap for i in range(n2)]
    if left[-1] >= right[0]:
        return []
    slots = left + right
    if len(set(slots)) != len(slots):
        return []
    if slots[-1] != end or slots[0] != start:
        return []
    return slots


def unconstrained_endpoint(start: int, n_samples: int = 8, aperture_slots: int = 132) -> list[int]:
    """The audit's 0.5 ms clusters. Diagnostic only; the bucket rejects it."""
    n1 = n_samples // 2
    n2 = n_samples - n1
    end = start + aperture_slots
    left = [start + i for i in range(n1)]
    right = [end - (n2 - 1 - i) for i in range(n2)]
    return left + right


def place(kind: str, start: int, aperture_slots: int, n_samples: int,
          view: TokenView, arrival_slot: int,
          allow_fewer: bool = True) -> Placement:
    """Largest feasible member of the family, at most `n_samples`."""
    if kind not in ("uniform", "endpoint"):
        return Placement((), n_samples, kind, "unknown_kind")
    gap = _min_gap(view)
    order = range(n_samples, 1, -1) if allow_fewer else (n_samples,)
    saw_empty = False
    for n in order:
        if kind == "uniform":
            slots = propose_uniform(start, n, aperture_slots)
        else:
            slots = propose_endpoint(start, n, aperture_slots, gap)
        if not slots:
            saw_empty = True
            continue
        ok, reason, _ = replay(slots, view, arrival_slot)
        if ok:
            status = "ok" if n == n_samples else "reduced_count"
            return Placement(tuple(slots), n_samples, kind, status)
        if not allow_fewer:
            return Placement((), n_samples, kind, reason)
    return Placement((), n_samples, kind, "no_feasible_member" if saw_empty else "token_bucket")
