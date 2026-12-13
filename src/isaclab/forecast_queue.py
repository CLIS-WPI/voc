"""Forecast delivery queue (Phase 4).

Forecasts are created on a fixed grid downstream of feature construction and delivered to the scheduler after a
per-forecast delay. The delays are an exogenous stream keyed on the world seed, so every arm of a paired comparison
sees the same deliveries. The policy never reads the delays: it reads the three integer timestamps a receiving
scheduler can observe, `enqueued_ns` (stamped when the forecast was created), `delivered_ns` (its own clock when the
forecast arrived) and the forecast id.

Declared queue behaviour (`order = "reorder_drop"`, the primary):
    * forecasts may overtake each other (independent per-forecast delay, no head-of-line blocking);
    * the receiver keeps the newest-created delivered forecast and discards a late-arriving older one (coalescing:
      "keep latest"); a discarded forecast is counted as a stale drop and never becomes the scheduler's view;
    * there is no expiry (the largest primary delay, 200 ms, is below the 500 ms cue TTL) and no capacity drop.
`order = "fifo"` adds head-of-line blocking (delivery is the running maximum of created + delay).
The view is monotone in creation time, so a cached forecast is never re-stamped: its residence is fixed at creation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .config import rng


@dataclass
class Schedule:
    created_ns: np.ndarray      # int64, forecast i is created at i * step
    delay_ns: np.ndarray        # int64, exogenous queue delay of forecast i
    delivered_ns: np.ndarray    # int64, created + delay (FIFO: running maximum)
    stale_drop: np.ndarray      # bool, forecast i never becomes the view (a newer one arrived no later)
    _sorted_t: np.ndarray
    _runmax: np.ndarray

    def view(self, t_ns: np.ndarray) -> np.ndarray:
        """Index of the newest-created forecast delivered at or before each time; -1 when none."""
        pos = np.searchsorted(self._sorted_t, np.asarray(t_ns, dtype=np.int64), side="right") - 1
        out = np.where(pos >= 0, self._runmax[np.maximum(pos, 0)], -1)
        return out.astype(np.int64)


def delays_ns(seed: int, n: int, slot_ns: int, q: Mapping[str, Any]) -> np.ndarray:
    law = str(q.get("law", "none"))
    if law == "none":
        d = np.zeros(n)
    elif law == "constant":
        d = np.full(n, float(q["delay_ms"]))
    elif law == "uniform":
        d = rng(seed, "forecast_queue", "uniform").uniform(float(q.get("lo_ms", 0.0)), float(q["hi_ms"]), n)
    elif law == "two_state":
        # Matched-mean correlated delay: a two-state Markov chain over forecast steps. State L has delay
        # centre `low_ms`, state H `high_ms`, each plus uniform(-half_width, +half_width); `p_stay` is the per-step
        # persistence of H and `p_high` the stationary probability of H (the L -> H probability follows).
        g = rng(seed, "forecast_queue", "two_state")
        p_high, p_stay = float(q["p_high"]), float(q["p_stay"])
        p_hl = 1.0 - p_stay                                                   # P(H -> L)
        p_lh = p_hl * p_high / max(1.0 - p_high, 1e-12)                       # P(L -> H), stationary mix p_high
        u = g.random(n)
        st = np.zeros(n, dtype=bool)
        st[0] = g.random() < p_high
        for i in range(1, n):
            st[i] = (u[i] < p_stay) if st[i - 1] else (u[i] < p_lh)
        hw = float(q.get("half_width_ms", 25.0))
        d = np.where(st, float(q["high_ms"]), float(q["low_ms"])) + g.uniform(-hw, hw, n)
        d = np.maximum(d, 0.0)
    else:
        raise ValueError(f"forecast_queue.law {law!r} is not defined")
    return (np.rint(d * 1e6 / slot_ns) * slot_ns).astype(np.int64)


def schedule(seed: int, n_steps: int, step_ns: int, slot_ns: int, q: Mapping[str, Any]) -> Schedule:
    created = np.arange(n_steps, dtype=np.int64) * int(step_ns)
    delay = delays_ns(seed, n_steps, int(slot_ns), q)
    delivered = created + delay
    if str(q.get("order", "reorder_drop")) == "fifo":
        delivered = np.maximum.accumulate(delivered)
    order = np.lexsort((np.arange(n_steps), delivered))          # by delivery time, ties by creation order
    sorted_t = delivered[order]
    runmax = np.maximum.accumulate(order)
    # forecast i is stale when a newer forecast is delivered no later than it
    sufmin = np.minimum.accumulate(delivered[::-1])[::-1]
    nxt = np.concatenate([sufmin[1:], [np.iinfo(np.int64).max]])
    stale = nxt <= delivered
    return Schedule(created, delay, delivered, stale, sorted_t, runmax)


def stats(sch: Schedule) -> dict[str, Any]:
    d = sch.delay_ns / 1e6
    return {"n_forecasts": int(len(d)), "n_stale_drops": int(sch.stale_drop.sum()),
            "delay_ms_mean": float(d.mean()),
            "delay_ms_q": {str(q): float(np.quantile(d, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
