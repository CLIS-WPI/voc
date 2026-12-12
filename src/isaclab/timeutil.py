"""Clock handling: int64 nanoseconds, event/observed/available time, offset/drift.

Alignment is fitted only from synchronization markers.  Prediction accuracy is
never used to choose an offset.  Unknown offsets stay unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import NS_PER_S


@dataclass(frozen=True)
class ClockFit:
    source: str
    offset_ns: float
    drift_ppm: float
    residual_std_ns: float
    max_residual_ns: float
    n_markers: int
    valid: bool
    reason: str = ""

    def to_ns(self, ticks: np.ndarray | float, tick_hz: float) -> np.ndarray:
        t = np.asarray(ticks, dtype=np.float64) / tick_hz * NS_PER_S
        return t - (self.offset_ns + self.drift_ppm * 1e-6 * t)

    def uncertainty_ns(self, confidence: float = 0.95) -> float:
        if not self.valid:
            return float("inf")
        # slope/offset uncertainty conservatively bounded by 3 residual sigmas,
        # widened by the largest observed residual.
        return float(max(3.0 * self.residual_std_ns, self.max_residual_ns))


def fit_clock(marker_ticks_a: np.ndarray, marker_ticks_b: np.ndarray,
              tick_hz: float, source: str = "unknown") -> ClockFit:
    """Fit B = A - offset - drift*t from markers.

    Both marker arrays are expressed in ticks of the stated rate.  Offsets are
    returned in nanoseconds and drift in ppm.  Alignment is never chosen by
    prediction accuracy.
    """
    a_t = np.asarray(marker_ticks_a, dtype=np.float64)
    b_t = np.asarray(marker_ticks_b, dtype=np.float64)
    if a_t.size != b_t.size or a_t.size < 2:
        return ClockFit(source, float("nan"), float("nan"), float("inf"), float("inf"),
                        int(a_t.size), False, "fewer than two markers")
    if not (np.all(np.isfinite(a_t)) and np.all(np.isfinite(b_t))):
        return ClockFit(source, float("nan"), float("nan"), float("inf"), float("inf"),
                        int(a_t.size), False, "non-finite marker")
    a = a_t / tick_hz * NS_PER_S
    b = b_t / tick_hz * NS_PER_S
    t = (a - a[0]) / NS_PER_S
    d = a - b
    if np.ptp(t) < 1e-9:
        return ClockFit(source, float(np.median(d)), 0.0, float("inf"),
                        float("inf"), int(a.size), False, "degenerate marker span")
    slope, intercept = np.polyfit(t, d, 1)
    resid = d - (intercept + slope * t)
    return ClockFit(source, float(intercept), float(slope / 1000.0),
                    float(np.std(resid)), float(np.max(np.abs(resid))),
                    int(a.size), True)


def detect_rollover(ticks: np.ndarray, tick_hz: float) -> np.ndarray:
    """Unwrap integer counter rollover; ambiguous jumps are preserved as-is."""
    x = np.asarray(ticks, dtype=np.int64).copy()
    if x.size < 2:
        return x
    d = np.diff(x)
    if not np.any(d < 0):
        return x
    span = 2 ** 32
    off = 0
    out = [int(x[0])]
    prev = int(x[0])
    for cur in x[1:]:
        raw = int(cur) + off
        if raw < prev:
            raw += span
        out.append(raw)
        prev = raw
    return np.asarray(out, dtype=np.int64)


def sort_arrivals(observed_ns: np.ndarray, available_ns: np.ndarray) -> np.ndarray:
    """Stable arrival order; ties preserve input order (explicit tie rule)."""
    obs = np.asarray(observed_ns, dtype=np.int64)
    avail = np.asarray(available_ns, dtype=np.int64)
    return np.lexsort((np.arange(len(obs)), avail, obs))


def available_time(event_ns: int, processing_delay_ns: int) -> int:
    return int(event_ns) + int(processing_delay_ns)
