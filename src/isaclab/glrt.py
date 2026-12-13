"""Clutter-cancelling GLRT for irregular complex CSI.

Ported from the independent audit (`audit/detector_feasibility.py` on
`audit/oracle-feasibility-20261212`, commit ce13af5). The production engine and
the tests call this module. The historical differential-energy score stays in
`radio.motion_score`.

Per subcarrier the look is modelled as

    y_n = c + a exp(j 2 pi f t_n) + noise,

with c, a and the noise variance unknown. The reported statistic is the maximum,
over a fixed Doppler bank, of the variance-free F ratio. Multiplying both
degrees of freedom by two (the real-equivalent count) does not change F. The
analytic noncentral-F reference uses the real degrees of freedom.

Times are seconds since an arbitrary origin. Callers convert nanoseconds.
A blocked sample is omitted from `samples` or marked False in `mask`; either
way it is excluded before the projection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LookScore:
    value: float | None
    reason: str
    n_samples: int
    n_bins: int
    n_usable_bins: int
    statistic: str = "glrt_f"
    nlp: float | None = None   # -log10 of the single-bin central-F tail at `value`


def null_neg_log10_p(f_value: float, n_samples: int, n_subcarriers: int) -> float:
    """-log10 P(F >= f) for one bin under noise only.

    With K subcarriers and n usable samples the null law of the ratio is
    F(2K, 2K(n-2)). Expressing the score as a tail probability puts looks
    with different usable counts on one scale, so a single calibrated threshold
    conditions on n through the degrees of freedom. The bank maximum is not
    corrected here: the threshold is calibrated empirically on that maximum.
    """
    from scipy.stats import f as _f
    dfn = 2 * int(n_subcarriers)
    dfd = 2 * int(n_subcarriers) * (int(n_samples) - 2)
    if dfd < 1:
        return float("nan")
    return float(-_f.logsf(float(f_value), dfn, dfd) / math.log(10.0))


def doppler_bank(duration_s: float, fmax_hz: float = 40.0, cap: int = 16) -> np.ndarray:
    """Symmetric bank. Bin spacing is 0.5/T, matching the audit grid."""
    duration = max(float(duration_s), 1e-3)
    df = 0.5 / duration
    fmax = max(float(fmax_hz), 2.0 / duration)
    n = int(min(int(cap), max(2, math.floor(fmax / df))))
    return np.linspace(-n * df, n * df, 2 * n + 1)


def _as_matrix(samples: list[np.ndarray] | np.ndarray,
               times_s: np.ndarray,
               mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    y = np.asarray(samples)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.ndim != 2:
        return y, times_s, np.zeros(0, dtype=bool), "bad_shape"
    times = np.asarray(times_s, dtype=float).reshape(-1)
    if times.shape[0] != y.shape[0]:
        return y, times, np.zeros(0, dtype=bool), "length_mismatch"
    if mask is None:
        m = np.ones(y.shape[0], dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.shape[0] != y.shape[0]:
            return y, times, m, "length_mismatch"
    if not np.all(np.isfinite(y.real)) or not np.all(np.isfinite(y.imag)):
        return y, times, m, "non_finite"
    if not np.all(np.isfinite(times)):
        return y, times, m, "non_finite_time"
    return y, times, m, None


# Common-offset grid for `compensation="offset_profile"`: +-1 Hz in 0.125 Hz steps. The step
# bounds the residual phase error of a mismatched offset at about 0.026 rad over a 66 ms look.
OFFSET_GRID_HZ = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.125), 6)


def score_glrt(samples: list[np.ndarray] | np.ndarray,
               times_s: np.ndarray,
               mask: np.ndarray | None = None,
               *,
               min_samples: int = 4,
               fmax_hz: float = 40.0,
               cap: int = 16,
               frequency_hz: float | None = None,
               sigma2: float = 1.0,
               bank_span_s: float | None = None,
               compensation: str = "none",
               offset_grid_hz: np.ndarray | None = None) -> LookScore:
    """Score one look. `frequency_hz` selects the known-Doppler diagnostic.

    `compensation="offset_profile"` adds one nuisance parameter, a common oscillator offset
    `delta`, as a joint GLRT: for every `delta` on a fixed grid the look is derotated by
    exp(-j 2 pi delta t); the null residual is the smallest constant-clutter residual over
    the grid, the alternative residual is the smallest one-tone residual over (grid, Doppler
    bank), and the F-type ratio is formed from the two. Nothing but the samples of this look
    is read (no true offset, no future data, no extra observation). The default `"none"` is
    the original statistic, bit for bit.

    `sigma2` is accepted so callers can pass the radio noise floor. The F ratio
    does not use it. The coherent power diagnostic does.

    `bank_span_s` sizes the Doppler bank from the nominal (scheduled) look span,
    as the audit does, so the bank does not change with the realized mask. When
    it is None the span of the usable samples is used.
    """
    y, times, m, err = _as_matrix(samples, times_s, mask)
    if err:
        return LookScore(None, err, 0, 0, 0)
    idx = np.flatnonzero(m)
    n = int(idx.size)
    if n < int(min_samples):
        return LookScore(None, "insufficient_samples", n, 0, 0)
    t = times[idx]
    if np.unique(np.round(t, 12)).size != t.size:
        return LookScore(None, "duplicate_timestamps", n, 0, 0)
    obs = y[idx]
    duration = float(t.max() - t.min()) if bank_span_s is None else float(bank_span_s)
    if frequency_hz is None:
        freqs = doppler_bank(duration, fmax_hz=fmax_hz, cap=cap)
    else:
        freqs = np.asarray([float(frequency_hz)], dtype=float)
    best = None
    usable = 0
    k = obs.shape[1]
    rank = 1
    resid = n - 1 - rank
    if resid < 1:
        return LookScore(None, "insufficient_residual_dof", n, int(freqs.size), 0)
    dfn = k * rank
    dfd = k * resid
    if compensation == "none":
        deltas = [None]
    elif compensation == "offset_profile":
        deltas = list(OFFSET_GRID_HZ if offset_grid_hz is None else np.asarray(offset_grid_hz, float))
    else:
        raise ValueError(f"unknown compensation {compensation!r}")
    per_delta = []                 # (null residual energy, best explained energy over the bank)
    for delta in deltas:
        o = obs if delta is None else obs * np.exp(-2j * np.pi * float(delta) * t)[:, None]
        # Constant clutter, per subcarrier, on the observed samples only.
        centered = o - o.mean(axis=0, keepdims=True)
        e0 = float(np.sum(np.abs(centered) ** 2))
        q_best = None
        for f in freqs:
            phase = np.exp(1j * (2.0 * np.pi * float(f) * t))
            # Project the steering vector off the constant, then normalize.
            u = phase - phase.mean()
            nrm = float(np.linalg.norm(u))
            if nrm <= 1e-6:
                continue
            u = u / nrm
            proj = u.conj() @ centered
            q = float(np.sum(np.abs(proj) ** 2))
            usable += 1
            if q_best is None or q > q_best:
                q_best = q
        if q_best is not None:
            per_delta.append((e0, q_best))
    if per_delta:
        if len(per_delta) == 1:
            # F = (Q/dfn) / ((E0-Q)/dfd). Scaling dfn and dfd by 2 leaves F unchanged. The F
            # ratio is monotone in Q, so the best bin is the bin with the largest Q.
            e0, q = per_delta[0]
            best = (q / dfn) / (max(e0 - q, 1e-18) / dfd)
        else:
            # Joint GLRT over (offset, Doppler): the null explains the look with constant
            # clutter under its best offset, the alternative adds one tone under its best
            # offset. Taking the offset that makes the clutter constant (minimum residual)
            # is what a likelihood does; maximising the F ratio over offsets would instead
            # reward a mismatched offset, which turns constant clutter into apparent motion.
            e0_null = min(e for e, _ in per_delta)
            r_alt = min(e - q for e, q in per_delta)
            best = (max(e0_null - r_alt, 0.0) / dfn) / (max(r_alt, 1e-18) / dfd)
    if usable == 0 or best is None:
        return LookScore(None, "rank_deficient", n, int(freqs.size), 0)
    if not math.isfinite(best):
        return LookScore(None, "non_finite_statistic", n, int(freqs.size), usable)
    return LookScore(float(best), "ok", n, int(freqs.size), usable,
                     nlp=null_neg_log10_p(best, n, k))


def coherent_power(samples, times_s, mask=None, *, sigma2: float = 1.0,
                   min_samples: int = 4, fmax_hz: float = 40.0, cap: int = 16) -> LookScore:
    """Known-variance bank, kept for the parity fixture. Not the production alarm."""
    scored = score_glrt(samples, times_s, mask, min_samples=min_samples,
                        fmax_hz=fmax_hz, cap=cap)
    if scored.reason != "ok":
        return LookScore(None, scored.reason, scored.n_samples, scored.n_bins, 0,
                         statistic="coherent_power")
    y, times, m, _ = _as_matrix(samples, times_s, mask)
    idx = np.flatnonzero(m)
    t = times[idx]
    centered = y[idx] - y[idx].mean(axis=0, keepdims=True)
    freqs = doppler_bank(float(t.max() - t.min()), fmax_hz=fmax_hz, cap=cap)
    best = None
    usable = 0
    for f in freqs:
        phase = np.exp(1j * (2.0 * np.pi * float(f) * t))
        u = phase - phase.mean()
        nrm = float(np.linalg.norm(u))
        if nrm <= 1e-6:
            continue
        u = u / nrm
        q = float(np.sum(np.abs(u.conj() @ centered) ** 2))
        usable += 1
        stat = q / float(sigma2)
        if best is None or stat > best:
            best = stat
    return LookScore(None if best is None else float(best),
                     "ok" if best is not None else "rank_deficient",
                     int(idx.size), int(freqs.size), usable, statistic="coherent_power")


def known_doppler_noncentrality(unit_echo: np.ndarray, times_s: np.ndarray,
                                mask: np.ndarray, snr_db: float, frequency_hz: float,
                                sigma2: float = 1.0) -> float:
    """Real chi-square noncentrality of the known-frequency test.

    `unit_echo` is the complex echo at amplitude 1, shape (N, K). This is the
    audit formula λ = sum_k 2 |u^H echo_k|^2 / σ^2. It is a model calculation,
    not an information-theoretic bound.
    """
    amp = 10.0 ** (float(snr_db) / 20.0)
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 4:
        return 0.0
    y = amp * np.asarray(unit_echo)
    y = y.copy()
    y[~m] = 0.0
    mean = y[m].mean(axis=0)
    yc = y - mean
    yc[~m] = 0.0
    t = np.asarray(times_s, dtype=float)[m]
    phase = np.exp(1j * (2.0 * np.pi * float(frequency_hz) * t))
    u = phase - phase.mean()
    nrm = float(np.linalg.norm(u))
    if nrm <= 1e-6:
        return 0.0
    u = u / nrm
    q = float(np.sum(np.abs(u.conj() @ yc[m]) ** 2))
    return 2.0 * q / float(sigma2)
