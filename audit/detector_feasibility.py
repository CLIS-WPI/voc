"""Independent detector feasibility study.

Development partitions only. Calibration seeds 4200-4239 set every threshold.
Evaluation seeds 4300-4419 are not used to choose thresholds, spacings, or delays.
Confirmatory holdout seeds are refused.

The radio cache stores clutter, noise and a unit echo separately, so every SNR
shares one noise draw and one trajectory. Acquisition masks are functions of the
world seed alone.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import chi2, ncf

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from isaclab.config import load_config  # noqa: E402
from isaclab.constants import NS_PER_MS, NS_PER_S, SPEED_OF_LIGHT  # noqa: E402
from isaclab.events import generate_world  # noqa: E402
from isaclab.radio import (  # noqa: E402
    RadioConfig, RadioLink, log_likelihood_ratio, path_length,
)
from isaclab.scheduler import CommonScheduler, SlotRequest  # noqa: E402

SLOT_NS = 500_000
PROC_NS = 3 * SLOT_NS
WARMUP_NS = 2 * NS_PER_S
DURATION_NS = 40 * NS_PER_S
DEADLINE_NS = 200 * NS_PER_MS
REFRACTORY_S = 1.0
FA_PER_MIN = 1.0
SIGMA2 = 1.0
FC = 3.5e9
N_SC = 64

FROZEN = {
    "mu0": -0.0010198670098397911,
    "sd0": 0.046768570994887675,
    "mu1": 0.10640761036193455,
    "sd1": 0.1446446212610961,
}

# target_ms, n_symbols, spacing_slots. Span matches the earlier audit.
APERTURES = (
    (10, 3, 12),
    (20, 4, 12),
    (33, 7, 12),
    (50, 9, 12),
    (66, 12, 12),
    (100, 17, 12),
    (150, 26, 12),
)
GRANTS = ("full", "busy", "budget_0.05")
SNRS = (-10, -5, 0, 5, 10, 15, 20, 25, 30)
DETS = (
    "diff_energy",
    "time_aware",
    "coherent_ndft",
    "glrt",
    "msd",
    "filterbank_zerofill",
    "known_doppler_glrt",
    "diff_frozen",
)
# Fair detectors are calibrated. The last two are references.
CALIBRATED = DETS[:6]
BOUNDS = ("known_doppler_glrt",)
FROZEN_DETS = ("diff_frozen",)

SPACE_DURATION_MS = (36, 66, 150)
SPACE_N = (4, 8, 12)
SPACE_KIND = ("uniform", "endpoint")
DELAYS_MS = tuple(range(0, 181, 5))

FORBIDDEN = (
    set(range(1000, 1030)) | set(range(2000, 2010)) | set(range(3000, 3010))
    | set(range(5000, 5030)) | set(range(7000, 7003)) | set(range(9000, 9003))
    | set(range(10000, 11500)) | set(range(4000, 4120))
)
CAL_SEEDS = tuple(range(4200, 4240))
EVAL_SEEDS = tuple(range(4300, 4420))


def span_ns(n_symbols: int, spacing_slots: int) -> int:
    return (n_symbols - 1) * spacing_slots * SLOT_NS


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"),) * 3
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def fa_upper_per_min(alarms: int, idle_s: float) -> float:
    minutes = idle_s / 60.0
    if minutes <= 0:
        return float("nan")
    return float(0.5 * chi2.ppf(0.95, 2 * (alarms + 1)) / minutes)


def token_mask(n_symbols: int, spacing_slots: int, budget: float = 0.05) -> np.ndarray:
    start = 1000
    sched = CommonScheduler(budget, 200_000, 1.5, True)
    reqs = [SlotRequest(start + i * spacing_slots, "look", 1) for i in range(n_symbols)]
    adm = sched.admit(reqs, start - 1)
    return np.array([a.granted and not a.shared for a in adm], dtype=bool)


def doppler_hz(world, t0: int, t1: int, tx, rx) -> float:
    if t1 <= t0:
        return 0.0
    d0 = path_length(world.position_at_ns(t0), tx, rx)
    d1 = path_length(world.position_at_ns(t1), tx, rx)
    return float(-(d1 - d0) / ((t1 - t0) / NS_PER_S) * FC / SPEED_OF_LIGHT)


class RadioParts:
    """Clutter, noise and unit-amplitude echo, keyed by timestamp."""

    def __init__(self, link: RadioLink, world):
        self.link = link
        self.world = world
        self.tx = link.cfg.tx
        self.rx = link.cfg.rx
        self.mem: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _one(self, t_ns: int):
        t_ns = int(t_ns)
        hit = self.mem.get(t_ns)
        if hit is not None:
            return hit
        y = np.asarray(self.link.sample(t_ns, self.world), dtype=np.complex128)
        p = self.world.position_at_ns(t_ns)
        excess = path_length(p, self.tx, self.rx) - self.link.d0
        phase = 2 * np.pi * self.link.cfg.fc_hz / SPEED_OF_LIGHT * excess
        unit = np.exp(1j * (phase - 2 * np.pi * self.link.freqs * excess / SPEED_OF_LIGHT))
        echo = self.link.echo_amp * unit
        t_s = t_ns / NS_PER_S
        drift = np.exp(1j * 2 * np.pi * self.link.drift_hz * t_s)
        clutter = self.link.clutter_amp * np.exp(1j * self.link.clutter_phase) * drift
        noise = y - clutter - echo
        hit = (clutter, noise, unit)
        self.mem[t_ns] = hit
        return hit

    def cube(self, times_ns: np.ndarray, snr_db: float, clutter_scale: float = 1.0) -> np.ndarray:
        """Return Y with shape (n_look, n_symbol, n_subcarrier). times_ns is (L, N)."""
        flat = np.asarray(times_ns, dtype=np.int64).ravel()
        uniq = np.unique(flat)
        for t in uniq:
            self._one(int(t))
        amp = 10 ** (float(snr_db) / 20.0)  # sigma = 1
        L, N = times_ns.shape
        Y = np.empty((L, N, N_SC), dtype=np.complex128)
        # Fill from the cache. Unique times are few relative to L*N only when looks share a grid.
        index = {int(t): i for i, t in enumerate(uniq)}
        C = np.empty((len(uniq), N_SC), dtype=np.complex128)
        W = np.empty_like(C)
        U = np.empty_like(C)
        for i, t in enumerate(uniq):
            C[i], W[i], U[i] = self.mem[int(t)]
        ix = np.vectorize(index.__getitem__, otypes=[np.int64])(times_ns.astype(np.int64))
        Y[:] = clutter_scale * C[ix] + W[ix] + amp * U[ix]
        return Y

    def unit_and_times(self, times_ns: np.ndarray) -> np.ndarray:
        flat = np.unique(np.asarray(times_ns, dtype=np.int64))
        for t in flat:
            self._one(int(t))
        index = {int(t): self.mem[int(t)][2] for t in flat}
        N = times_ns.shape[-1] if times_ns.ndim == 1 else times_ns.shape[1]
        if times_ns.ndim == 1:
            return np.stack([index[int(t)] for t in times_ns], axis=0)
        return np.stack([[index[int(t)] for t in row] for row in times_ns], axis=0)


def doppler_grid(times_s: np.ndarray) -> np.ndarray:
    T = float(np.max(times_s) - np.min(times_s))
    T = max(T, 1e-3)
    df = 0.5 / T
    fmax = max(40.0, 2.0 / T)
    n = int(min(16, max(2, math.floor(fmax / df))))
    return np.linspace(-n * df, n * df, 2 * n + 1)


def _masked_center(Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[:, :, None]
    denom = np.maximum(mask.sum(axis=1), 1.0)[:, None, None]
    mean = (Y * m).sum(axis=1, keepdims=True) / denom
    return (Y - mean) * m


def _steering(times_s: np.ndarray, mask: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phase = 2 * np.pi * freqs[None, :, None] * times_s[:, None, :]
    s = np.exp(1j * phase) * mask[:, None, :]
    nv = np.maximum(mask.sum(axis=1), 1.0)
    s_mean = s.sum(axis=-1) / nv[:, None]
    u = (s - s_mean[:, :, None]) * mask[:, None, :]
    nrm = np.sqrt(np.sum(np.abs(u) ** 2, axis=-1, keepdims=True))
    usable = (nrm[..., 0] > 1e-6) & (nv[:, None] >= 4)
    u = np.divide(u, np.maximum(nrm, 1e-12))
    u *= usable[:, :, None]
    return u, usable


def _F_from_Q(Q: np.ndarray, E0: np.ndarray, n_valid: np.ndarray, rank: int) -> np.ndarray:
    """Real-valued F equivalent. Q, E0 are sums of |projection|^2 over subcarriers."""
    K = N_SC
    dfn = K * rank
    resid = n_valid - 1 - rank
    ok = resid >= 1
    dfd = np.maximum(K * resid, 1)
    if Q.ndim == 1:
        F = np.full(Q.shape, np.nan)
        num = Q / dfn
        den = np.maximum(E0 - Q, 1e-18) / dfd
        F[ok] = (num / den)[ok]
        return F
    F = np.full(Q.shape, np.nan)
    num = Q / dfn
    den = np.maximum(E0[:, None] - Q, 1e-18) / dfd[:, None]
    F[ok] = (num / den)[ok]
    return F


def score_batch(Y: np.ndarray, times_s: np.ndarray, mask: np.ndarray,
                f_known: np.ndarray | None = None,
                f_offset: float = 0.0) -> dict[str, np.ndarray]:
    """Score every look. Y is (L, N, K), mask (L, N), times in seconds."""
    L, N, _K = Y.shape
    out = {name: np.full(L, np.nan) for name in DETS}
    if L == 0:
        return out
    n_valid = mask.sum(axis=1)
    # Differential energy uses successive acquired samples, not zero-filled holes.
    energy = np.full(L, np.nan)
    rate = np.full(L, np.nan)
    frozen = np.full(L, np.nan)
    full = bool(np.all(mask == 1))
    if full and N >= 2:
        dY = np.diff(Y, axis=1)
        gap_e = np.mean(np.abs(dY) ** 2, axis=2)
        e = np.mean(gap_e, axis=1)
        dt = np.diff(times_s, axis=1)
        energy = e / (2.0 * SIGMA2)
        rate = np.mean((gap_e - 2.0 * SIGMA2) / np.maximum(dt, 1e-6) ** 2, axis=1)
        z = np.clip(np.log((e + 1e-12) / (2.0 * SIGMA2)), -20.0, 20.0)
        lp1 = -0.5 * ((z - FROZEN["mu1"]) / FROZEN["sd1"]) ** 2 - math.log(FROZEN["sd1"])
        lp0 = -0.5 * ((z - FROZEN["mu0"]) / FROZEN["sd0"]) ** 2 - math.log(FROZEN["sd0"])
        frozen = np.clip(lp1 - lp0, -8.0, 8.0)
    else:
        for i in range(L):
            cols = np.flatnonzero(mask[i])
            if cols.size < 2:
                continue
            dY = np.diff(Y[i, cols], axis=0)
            dt = np.diff(times_s[i, cols])
            e = float(np.mean(np.abs(dY) ** 2))
            energy[i] = e / (2.0 * SIGMA2)
            rate[i] = float(np.mean((np.mean(np.abs(dY) ** 2, axis=1) - 2.0 * SIGMA2)
                                    / np.maximum(dt, 1e-6) ** 2))
            z = float(np.clip(np.log((e + 1e-12) / (2.0 * SIGMA2)), -20.0, 20.0))
            frozen[i] = log_likelihood_ratio(z, FROZEN)
    out["diff_energy"] = energy
    out["time_aware"] = rate
    out["diff_frozen"] = frozen

    usable_coh = n_valid >= 4
    if not np.any(usable_coh):
        return out
    Yc = _masked_center(Y, mask)
    E0 = np.sum(np.abs(Yc) ** 2, axis=(1, 2))
    duration = float(np.median(times_s.max(axis=1) - times_s.min(axis=1)))
    freqs = doppler_grid(np.array([0.0, max(duration, 1e-3)])) + f_offset
    u, bin_ok = _steering(times_s, mask, freqs)
    proj = np.einsum("lfn,lnk->lfk", np.conj(u), Yc, optimize=True)
    Q = np.sum(np.abs(proj) ** 2, axis=-1)
    Q = np.where(bin_ok, Q, 0.0)
    F = _F_from_Q(Q, E0, n_valid, rank=1)
    F = np.where(bin_ok, F, np.nan)
    q_sigma = np.where(bin_ok, Q / SIGMA2, np.nan)
    out["glrt"] = _nanmax(F, axis=1)
    out["coherent_ndft"] = _nanmax(q_sigma, axis=1)
    if f_known is not None:
        fk = np.asarray(f_known, dtype=float).reshape(L)
        known = np.full(L, np.nan)
        # Group identical frequencies so the steering is shared.
        # Event batches are small; idle batches share one frequency.
        for fval in np.unique(np.round(fk, 6)):
            idx = np.flatnonzero(np.abs(fk - fval) < 5e-6)
            u1, ok1 = _steering(times_s[idx], mask[idx], np.array([fval]))
            proj1 = np.einsum("lfn,lnk->lfk", np.conj(u1), Yc[idx], optimize=True)
            Q1 = np.sum(np.abs(proj1) ** 2, axis=-1)[:, 0]
            Q1 = np.where(ok1[:, 0], Q1, 0.0)
            F1 = _F_from_Q(Q1, E0[idx], n_valid[idx], rank=1)
            known[idx] = F1
        out["known_doppler_glrt"] = known

    # Polynomial subspace, orders 1 and 2, on the acquired times.
    B = _poly_basis(times_s, mask)
    proj_b = np.einsum("lnr,lnk->lrk", np.conj(B), Yc, optimize=True)
    Qb = np.sum(np.abs(proj_b) ** 2, axis=(1, 2))
    out["msd"] = _F_from_Q(Qb, E0, n_valid, rank=2)

    spec = np.fft.fft(Yc, axis=1)
    power = np.sum(np.abs(spec) ** 2, axis=-1)
    power[:, 0] = 0.0
    fb = power.max(axis=1) / SIGMA2
    fb[n_valid < 4] = np.nan
    out["filterbank_zerofill"] = fb
    return out


def _nanmax(a: np.ndarray, axis: int) -> np.ndarray:
    finite = np.isfinite(a)
    filled = np.where(finite, a, -np.inf)
    out = np.max(filled, axis=axis)
    out[np.all(~finite, axis=axis)] = np.nan
    return out


def _poly_basis(times_s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    L, N = mask.shape
    nv = np.maximum(mask.sum(axis=1), 1.0)
    t_mean = (times_s * mask).sum(axis=1) / nv
    tc = (times_s - t_mean[:, None]) * mask
    v1 = tc.copy()
    n1 = np.sqrt(np.sum(np.abs(v1) ** 2, axis=1, keepdims=True))
    v1 = np.divide(v1, np.maximum(n1, 1e-12))
    v2 = (tc ** 2) * mask
    coef = np.sum(np.conj(v1) * v2, axis=1, keepdims=True)
    v2 = v2 - coef * v1
    v2 = v2 * mask
    n2 = np.sqrt(np.sum(np.abs(v2) ** 2, axis=1, keepdims=True))
    v2 = np.divide(v2, np.maximum(n2, 1e-12))
    dead = (~n_valid_ok(mask, 4)) | (n1[:, 0] < 1e-8)
    v1[dead] = 0.0
    dead2 = dead | (n2[:, 0] < 1e-8)
    v2[dead2] = 0.0
    return np.stack([v1, v2], axis=-1)


def n_valid_ok(mask: np.ndarray, need: int) -> np.ndarray:
    return mask.sum(axis=1) >= need


def noncentrality(unit: np.ndarray, times_s: np.ndarray, mask: np.ndarray,
                  snr_db: float, f_hz: float) -> float:
    """λ of the real noncentral F for the known-Doppler GLRT. unit is (N, K)."""
    amp = 10 ** (snr_db / 20.0)
    m = mask.astype(bool)
    if m.sum() < 4:
        return 0.0
    y = amp * unit
    y = y.copy()
    y[~m] = 0.0
    mean = y[m].mean(axis=0)
    yc = y - mean
    yc[~m] = 0.0
    Y = yc[None, :, :]
    ts = times_s[None, :]
    mk = mask[None, :].astype(float)
    u, ok = _steering(ts, mk, np.array([f_hz]))
    if not ok[0, 0]:
        return 0.0
    proj = np.einsum("lfn,lnk->lfk", np.conj(u), Y, optimize=True)
    q = float(np.sum(np.abs(proj) ** 2))
    # 2|proj|^2/σ^2 is the chi-square noncentrality, σ^2 = 1.
    return 2.0 * q


def predicted_pd(lam: float, threshold: float, n_samples: int, rank: int = 1) -> float:
    dfn = 2 * N_SC * rank
    dfd = 2 * N_SC * (n_samples - 1 - rank)
    if dfd < 1 or not np.isfinite(threshold):
        return float("nan")
    return float(ncf.sf(threshold, dfn, dfd, lam))


def look_times(t0: int, n_symbols: int, spacing_slots: int) -> np.ndarray:
    return t0 + np.arange(n_symbols, dtype=np.int64) * spacing_slots * SLOT_NS


def schedule_times(t0: int, n_symbols: int, duration_ns: int, kind: str) -> np.ndarray:
    if n_symbols < 2 or duration_ns <= 0:
        return np.array([t0, t0 + SLOT_NS], dtype=np.int64)
    if kind == "uniform":
        step = duration_ns / (n_symbols - 1)
        return np.array([int(round(t0 + i * step)) for i in range(n_symbols)], dtype=np.int64)
    # Two clusters at the ends. Same sample count, same aperture, longer baseline.
    n1 = n_symbols // 2
    n2 = n_symbols - n1
    a = [t0 + i * SLOT_NS for i in range(n1)]
    b = [t0 + duration_ns - (n2 - 1 - i) * SLOT_NS for i in range(n2)]
    return np.array(a + b, dtype=np.int64)


def idle_starts(intervals, n_symbols: int, spacing_slots: int) -> np.ndarray:
    span = span_ns(n_symbols, spacing_slots)
    starts = []
    t = WARMUP_NS
    while t + span < DURATION_NS:
        t1 = t + span
        if not any(t < b and t1 > a for a, b in intervals):
            starts.append(t)
        t += span + SLOT_NS
    return np.asarray(starts, dtype=np.int64)


def merge_idle_seconds(intervals) -> float:
    total = (DURATION_NS - WARMUP_NS) / NS_PER_S
    segs = []
    for a, b in intervals:
        a = max(a, WARMUP_NS)
        b = min(b, DURATION_NS)
        if b > a:
            segs.append((a, b))
    segs.sort()
    acc = 0
    cur_a = cur_b = None
    for a, b in segs:
        if cur_a is None:
            cur_a, cur_b = a, b
        elif a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            acc += cur_b - cur_a
            cur_a, cur_b = a, b
    if cur_a is not None:
        acc += cur_b - cur_a
    return total - acc / NS_PER_S


def busy_mask(world, times: np.ndarray) -> np.ndarray:
    slots = np.clip(times // world.slot_duration_ns, 0, len(world.opportunities) - 1)
    return ~world.opportunities[slots]


def apply_grant(world, times: np.ndarray, grant: str, base_mask: np.ndarray | None = None) -> np.ndarray:
    """times is (L, N). Returns a boolean mask."""
    L, N = times.shape
    if grant == "full":
        return np.ones((L, N), dtype=bool)
    if grant == "budget_0.05":
        # Isolated-look admission. The kept indices do not depend on absolute time.
        # spacing is recovered from the first look; callers pass native grids.
        return np.broadcast_to(base_mask, (L, N)).copy()
    if grant == "busy":
        slots = np.clip(times // world.slot_duration_ns, 0, len(world.opportunities) - 1)
        return ~world.opportunities[slots]
    if grant.startswith("drop_"):
        p = float(grant.split("_")[1])
        rng = np.random.default_rng(world.seed + 7919)
        # One draw per absolute timestamp so detectors and SNRs share the mask.
        uniq = np.unique(times)
        drop = {int(t): rng.random() < p for t in uniq}
        mask = np.array([[not drop[int(t)] for t in row] for row in times], dtype=bool)
        return mask
    raise KeyError(grant)


def stack_looks(starts: np.ndarray, n_symbols: int, spacing_slots: int) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros((0, n_symbols), dtype=np.int64)
    offs = np.arange(n_symbols, dtype=np.int64) * spacing_slots * SLOT_NS
    return starts[:, None] + offs[None, :]


def _score_native(cache, world, times, grant, token, snrs, f_known=None):
    mask = apply_grant(world, times, grant, token)
    acc = {name: [] for name in DETS}
    for snr in snrs:
        Y = cache.cube(times, snr)
        sc = score_batch(Y, times / NS_PER_S, mask.astype(float), f_known=f_known)
        for name in DETS:
            acc[name].append(sc[name])
    return {name: np.stack(cols, axis=1) for name, cols in acc.items()}, mask


def run_world(seed: int, snrs: tuple[float, ...], out_dir: str,
              native: bool = True, spacing: bool = True) -> dict:
    if seed in FORBIDDEN:
        raise RuntimeError(f"refusing holdout seed {seed}")
    t_wall = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    world = generate_world(seed, cfg)
    link = RadioLink(RadioConfig.from_cfg(cfg), world.rng_seeds["channel"])
    cache = RadioParts(link, world)
    tx, rx = link.cfg.tx, link.cfg.rx
    events = [e for e in world.events
              if e["onset_ns"] >= WARMUP_NS and e["end_ns"] <= DURATION_NS]
    intervals = [(e["onset_ns"], e["end_ns"]) for e in events]
    idle_s = merge_idle_seconds(intervals)
    payload = {"seed": seed, "n_events": len(events), "idle_s": idle_s}
    arrays = {}

    if native:
        for ai, (target, n_sym, spacing_slots) in enumerate(APERTURES):
            token = token_mask(n_sym, spacing_slots, 0.05)
            starts = idle_starts(intervals, n_sym, spacing_slots)
            times = stack_looks(starts, n_sym, spacing_slots)
            t_s = starts / NS_PER_S if len(starts) else np.zeros(0)
            arrays[f"idle_t_{ai}"] = t_s
            for gi, grant in enumerate(GRANTS):
                scored, mask = _score_native(cache, world, times, grant, token, snrs,
                                              f_known=np.full(len(starts), 5.0) if len(starts) else None)
                blob = np.stack([scored[name] for name in DETS], axis=-1)  # (L, S, D)
                arrays[f"idle_{ai}_{gi}"] = blob.astype(np.float32)
                arrays[f"idle_n_{ai}_{gi}"] = mask.sum(axis=1).astype(np.int16) if len(starts) else np.zeros(0, np.int16)
            # Event looks: onset, chain, and the 5 ms delay grid. Full, busy, budget.
            if not events:
                arrays[f"ev_{ai}"] = np.zeros((0, len(GRANTS), len(snrs), len(DETS)), np.float32)
                arrays[f"chain_{ai}"] = np.zeros((0, len(GRANTS), len(snrs), len(DETS)), np.float32)
                arrays[f"delay_{ai}"] = np.zeros((0, len(DELAYS_MS), len(snrs), len(DETS)), np.float32)
                arrays[f"dopp_{ai}"] = np.zeros(0, np.float32)
                arrays[f"lam_{ai}"] = np.zeros((0, len(snrs)), np.float32)
                if target == 66:
                    idle66 = stack_looks(starts, n_sym, spacing_slots)
                    empty = np.zeros((0, n_sym), dtype=np.int64)
                    arrays.update(_dropout_block(cache, world, empty, idle66, snrs,
                                                 np.zeros(0), starts))
                    arrays.update(_clutter_block(cache, world, empty, idle66, (10.0, 20.0),
                                                 np.zeros(0), starts, snrs))
                    if len(starts):
                        scored, _m = _score_native(
                            cache, world, idle66, "full", token, snrs,
                            f_known=np.full(len(starts), 15.0))
                        arrays["mismatch_idle"] = scored["known_doppler_glrt"].astype(np.float32)
                    arrays["mismatch_event"] = np.zeros((0, len(snrs)), np.float32)
                    arrays["neardc_event"] = np.zeros((0, len(snrs)), np.float32)
                continue
            span = span_ns(n_sym, spacing_slots)
            onset = np.array([e["onset_ns"] for e in events], dtype=np.int64)
            ev_times = stack_looks(onset, n_sym, spacing_slots)
            dop = np.array([doppler_hz(world, int(t), int(t + span), tx, rx) for t in onset], dtype=np.float64)
            arrays[f"dopp_{ai}"] = dop.astype(np.float32)
            ev = np.full((len(events), len(GRANTS), len(snrs), len(DETS)), np.nan, np.float32)
            for gi, grant in enumerate(GRANTS):
                scored, mask = _score_native(cache, world, ev_times, grant, token, snrs, f_known=dop)
                for di, name in enumerate(DETS):
                    ev[:, gi, :, di] = scored[name]
            arrays[f"ev_{ai}"] = ev
            # Analytic noncentrality on the full-sample echo, known Doppler.
            unit = cache.unit_and_times(ev_times)
            lams = np.zeros((len(events), len(snrs)), np.float32)
            full = np.ones(n_sym, dtype=float)
            for ei in range(len(events)):
                ts = ev_times[ei] / NS_PER_S
                for si, snr in enumerate(snrs):
                    lams[ei, si] = noncentrality(unit[ei], ts.astype(float), full, snr, float(dop[ei]))
            arrays[f"lam_{ai}"] = lams
            # Chain of looks that finish by the deadline, full grant only is not enough:
            # store the max over the chain for every grant.
            chain = np.full_like(ev, np.nan)
            gap = span + 4 * SLOT_NS
            max_links = max(1, int(DEADLINE_NS // max(gap, 1)))
            for link_i in range(max_links):
                st = onset + link_i * gap
                if np.all(st + span + PROC_NS > onset + DEADLINE_NS):
                    break
                keep = st + span + PROC_NS <= onset + DEADLINE_NS
                if not np.any(keep):
                    break
                lt = stack_looks(st, n_sym, spacing_slots)
                fd = np.array([doppler_hz(world, int(a), int(a + span), tx, rx) for a in st])
                for gi, grant in enumerate(GRANTS):
                    scored, _mask = _score_native(cache, world, lt, grant, token, snrs, f_known=fd)
                    for di, name in enumerate(DETS):
                        col = scored[name]
                        col = np.where(keep[:, None], col, np.nan)
                        chain[:, gi, :, di] = np.fmax(chain[:, gi, :, di], col)
            arrays[f"chain_{ai}"] = chain
            # Delay grid, full samples, every detector. This is the placement reference.
            delay_stats = np.full((len(events), len(DELAYS_MS), len(snrs), len(DETS)), np.nan, np.float32)
            for di_delay, delay_ms in enumerate(DELAYS_MS):
                st = onset + int(delay_ms * NS_PER_MS)
                keep = st + span + PROC_NS <= onset + DEADLINE_NS
                if not np.any(keep):
                    continue
                lt = stack_looks(st, n_sym, spacing_slots)
                fd = np.array([doppler_hz(world, int(a), int(a + span), tx, rx) for a in st])
                scored, _mask = _score_native(cache, world, lt, "full", token, snrs, f_known=fd)
                for di, name in enumerate(DETS):
                    col = np.where(keep[:, None], scored[name], np.nan)
                    delay_stats[:, di_delay, :, di] = col
            arrays[f"delay_{ai}"] = delay_stats
            # Mismatch and dropout live on the 66 ms aperture only.
            if target == 66:
                # Wrong Doppler: true mean plus 10 Hz, full samples.
                wrong = dop + 10.0
                scored, _m = _score_native(cache, world, ev_times, "full", token, snrs, f_known=wrong)
                arrays["mismatch_event"] = scored["known_doppler_glrt"].astype(np.float32)
                near = np.full(len(events), 0.3)
                scored, _m = _score_native(cache, world, ev_times, "full", token, snrs, f_known=near)
                arrays["neardc_event"] = scored["known_doppler_glrt"].astype(np.float32)
                idle66 = stack_looks(starts, n_sym, spacing_slots)
                if len(starts):
                    scored, _m = _score_native(cache, world, idle66, "full", token, snrs,
                                               f_known=np.full(len(starts), 5.0))
                    # known_doppler on idle is already in the native cube at 5 Hz.
                    # A +10 Hz idle null confirms invariance. Store it.
                    scored, _m = _score_native(cache, world, idle66, "full", token, snrs,
                                               f_known=np.full(len(starts), 15.0))
                    arrays["mismatch_idle"] = scored["known_doppler_glrt"].astype(np.float32)
                for pdrop, tag in ((0.2, "drop_0.2"), (0.4, "drop_0.4")):
                    # Rebuild masks from the world seed inside apply_grant; the RNG
                    # there consumes uniqueness in call order, so call event then idle
                    # in a fixed order and do not interleave.
                    pass
                # Dropout masks are drawn inside apply_grant from a fresh Generator
                # seeded by the world, so each call repeats the same sequence only if
                # it sees the same timestamps first. Draw explicitly once.
                arrays.update(_dropout_block(cache, world, ev_times, idle66, snrs, dop, starts))
                arrays.update(_clutter_block(cache, world, ev_times, idle66, (10.0, 20.0), dop, starts, snrs))

    if spacing:
        arrays.update(_spacing_block(cache, world, intervals, events, tx, rx, snrs))

    path = Path(out_dir) / f"world_{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    payload["path"] = str(path)
    payload["seconds"] = time.perf_counter() - t_wall
    payload["n_cached"] = len(cache.mem)
    return payload


def _dropout_block(cache, world, ev_times, idle_times, snrs, dop, starts):
    out = {}
    for pdrop in (0.2, 0.4):
        tag = f"drop{int(pdrop * 100)}"
        rng = np.random.default_rng(world.seed + int(pdrop * 1000))
        def mask_for(times):
            if len(times) == 0:
                return np.zeros((0, times.shape[1] if times.ndim == 2 else 0), dtype=bool)
            uniq = np.unique(times)
            keep = {int(t): rng.random() >= pdrop for t in uniq}
            return np.array([[keep[int(t)] for t in row] for row in times], dtype=bool)
        em = mask_for(ev_times)
        im = mask_for(idle_times) if len(idle_times) else np.zeros((0, ev_times.shape[1]), dtype=bool)
        ev = np.full((len(ev_times), len(snrs), len(DETS)), np.nan, np.float32)
        idle = np.full((len(idle_times), len(snrs), len(DETS)), np.nan, np.float32)
        for si, snr in enumerate(snrs):
            if len(ev_times):
                Y = cache.cube(ev_times, snr)
                sc = score_batch(Y, ev_times / NS_PER_S, em.astype(float), f_known=dop)
                for di, name in enumerate(DETS):
                    ev[:, si, di] = sc[name]
            if len(idle_times):
                Y = cache.cube(idle_times, snr)
                sc = score_batch(Y, idle_times / NS_PER_S, im.astype(float),
                                 f_known=np.full(len(idle_times), 5.0))
                for di, name in enumerate(DETS):
                    idle[:, si, di] = sc[name]
        out[f"{tag}_event"] = ev
        out[f"{tag}_idle"] = idle
        out[f"{tag}_idle_t"] = (starts / NS_PER_S) if len(starts) else np.zeros(0)
        out[f"{tag}_n_event"] = em.sum(axis=1).astype(np.int16)
    return out


def _clutter_block(cache, world, ev_times, idle_times, extra_snrs, dop, starts, snrs):
    """Clutter scales 0 and 4, at 10 and 20 dB. Scale 1 is the native run."""
    out = {}
    # Map requested SNRs onto the study grid so the parent can align them.
    for scale in (0.0, 4.0):
        ev = np.full((len(ev_times), len(snrs), 2), np.nan, np.float32)  # diff, glrt
        idle = np.full((len(idle_times), len(snrs), 2), np.nan, np.float32)
        mask = np.ones(ev_times.shape, dtype=float) if len(ev_times) else np.zeros((0, 1))
        im = np.ones(idle_times.shape, dtype=float) if len(idle_times) else np.zeros((0, 1))
        for si, snr in enumerate(snrs):
            if snr not in extra_snrs:
                continue
            if len(ev_times):
                Y = cache.cube(ev_times, snr, clutter_scale=scale)
                sc = score_batch(Y, ev_times / NS_PER_S, mask, f_known=dop)
                ev[:, si, 0] = sc["diff_energy"]
                ev[:, si, 1] = sc["glrt"]
            if len(idle_times):
                Y = cache.cube(idle_times, snr, clutter_scale=scale)
                sc = score_batch(Y, idle_times / NS_PER_S, im, f_known=np.full(len(idle_times), 5.0))
                idle[:, si, 0] = sc["diff_energy"]
                idle[:, si, 1] = sc["glrt"]
        tag = f"clutter{int(scale)}"
        out[f"{tag}_event"] = ev
        out[f"{tag}_idle"] = idle
        out[f"{tag}_idle_t"] = (starts / NS_PER_S) if len(starts) else np.zeros(0)
    return out


def _spacing_block(cache, world, intervals, events, tx, rx, snrs):
    out = {}
    onsets = np.array([e["onset_ns"] for e in events], dtype=np.int64)
    for di, dur_ms in enumerate(SPACE_DURATION_MS):
        dur_ns = int(dur_ms * NS_PER_MS)
        for ni, n_sym in enumerate(SPACE_N):
            for ki, kind in enumerate(SPACE_KIND):
                key = f"sp_{di}_{ni}_{ki}"
                starts = []
                t = WARMUP_NS
                while t + dur_ns < DURATION_NS:
                    if not any(t < b and t + dur_ns > a for a, b in intervals):
                        starts.append(t)
                    t += dur_ns + SLOT_NS
                starts = np.asarray(starts, dtype=np.int64)
                if len(starts):
                    times = np.stack([schedule_times(int(s), n_sym, dur_ns, kind) for s in starts])
                else:
                    times = np.zeros((0, n_sym), dtype=np.int64)
                mask = np.ones(times.shape, dtype=float) if len(starts) else np.zeros((0, n_sym))
                blob = np.full((len(starts), len(snrs), len(DETS)), np.nan, np.float32)
                for si, snr in enumerate(snrs):
                    if len(starts) == 0:
                        break
                    Y = cache.cube(times, snr)
                    sc = score_batch(Y, times / NS_PER_S, mask, f_known=np.full(len(starts), 5.0))
                    for dti, name in enumerate(DETS):
                        blob[:, si, dti] = sc[name]
                out[f"{key}_idle"] = blob
                out[f"{key}_t"] = starts / NS_PER_S if len(starts) else np.zeros(0)
                ev = np.full((len(events), len(snrs), len(DETS)), np.nan, np.float32)
                if len(events):
                    et = np.stack([schedule_times(int(s), n_sym, dur_ns, kind) for s in onsets])
                    keep = onsets + dur_ns + PROC_NS <= onsets + DEADLINE_NS
                    dop = np.array([doppler_hz(world, int(a), int(a + dur_ns), tx, rx) for a in onsets])
                    em = np.ones(et.shape, dtype=float)
                    for si, snr in enumerate(snrs):
                        Y = cache.cube(et, snr)
                        sc = score_batch(Y, et / NS_PER_S, em, f_known=dop)
                        for dti, name in enumerate(DETS):
                            col = sc[name]
                            col = np.where(keep, col, np.nan)
                            ev[:, si, dti] = col
                out[f"{key}_event"] = ev
    return out


def count_alarms(times: np.ndarray, stats: np.ndarray, threshold: float) -> int:
    if len(stats) == 0 or not np.isfinite(threshold):
        return 0
    t = np.asarray(times, float)
    s = np.asarray(stats, float)
    hit = t[np.isfinite(s) & (s >= threshold)]
    if hit.size == 0:
        return 0
    hit.sort()
    alarms = 0
    while hit.size:
        alarms += 1
        hit = hit[hit >= hit[0] + REFRACTORY_S]
    return alarms


def fit_threshold(chunks: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Lowest threshold whose refractory alarm rate on calibration idle is <= 1/min."""
    stats = np.concatenate([s for _t, s in chunks if len(s)]) if chunks else np.zeros(0)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float("inf")
    idle_s = fit_threshold.idle_s
    candidates = np.quantile(stats, np.linspace(0.0, 1.0, 1001))
    candidates = np.unique(candidates)
    lo, hi = 0, len(candidates) - 1
    best = None
    # Rate is nonincreasing in the threshold. Find the smallest candidate that complies.
    while lo <= hi:
        mid = (lo + hi) // 2
        thr = float(candidates[mid])
        alarms = sum(count_alarms(t, s, thr) for t, s in chunks)
        rate = alarms / (idle_s / 60.0) if idle_s > 0 else float("inf")
        if rate <= FA_PER_MIN:
            best = thr
            hi = mid - 1
        else:
            lo = mid + 1
    if best is None:
        return float("inf")
    return best


def self_test() -> None:
    rng = np.random.default_rng(0)
    L, N, K = 200, 12, N_SC
    times = np.broadcast_to(np.arange(N) * 0.006, (L, N)).copy()
    mask = np.ones((L, N), dtype=float)
    noise = (rng.normal(size=(L, N, K)) + 1j * rng.normal(size=(L, N, K))) / np.sqrt(2)
    sc = score_batch(noise, times, mask, f_known=np.full(L, 5.0))
    # One-sided energy under H0 concentrates near 1.
    assert abs(np.nanmean(sc["diff_energy"]) - 1.0) < 0.05, np.nanmean(sc["diff_energy"])
    dfn, dfd = 2 * K, 2 * K * (N - 2)
    thr = float(ncf.ppf(0.99, dfn, dfd, 0.0))
    frac = np.mean(sc["known_doppler_glrt"] >= thr)
    assert 0.0 < frac < 0.05, frac
    # A loud cisoid must move the GLRT and barely move differential energy.
    f = 5.0
    amp = 10 ** (10 / 20)
    phase = 2 * np.pi * f * times
    tone = amp * np.exp(1j * phase)[:, :, None]
    clutter = 6.0 * np.ones((L, N, K))
    Y = clutter + tone + noise
    sc1 = score_batch(Y, times, mask, f_known=np.full(L, f))
    assert np.nanmean(sc1["glrt"]) > np.nanmean(sc["glrt"]) * 5
    assert np.nanmean(sc1["diff_energy"]) < 1.5
    # Frozen two-sided tail: a quiet score saturates.
    assert log_likelihood_ratio(-0.5, FROZEN) == 8.0 or log_likelihood_ratio(-0.5, FROZEN) > 7.9
    print("self_test ok", flush=True)


def verify_radio() -> None:
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    world = generate_world(4200, cfg)
    c10 = load_config(ROOT / "configs" / "confirmatory.yaml")
    c20 = json.loads(json.dumps(c10))
    # RadioConfig reads snr from the mapping; build two links on the same seed.
    cfg10 = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg20 = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg20["radio"]["snr_db"] = 20.0
    link10 = RadioLink(RadioConfig.from_cfg(cfg10), world.rng_seeds["channel"])
    link20 = RadioLink(RadioConfig.from_cfg(cfg20), world.rng_seeds["channel"])
    parts = RadioParts(link10, world)
    t = 2_500_000_000
    y20 = np.asarray(link20.sample(t, world), dtype=np.complex128)
    recon = parts.cube(np.array([[t]]), 20.0)[0, 0]
    err = float(np.max(np.abs(recon - y20)))
    if err > 1e-3:
        raise RuntimeError(f"SNR synthesis does not match RadioLink, max abs {err}")
    print(f"radio synthesis max abs error at 20 dB: {err:.3e}", flush=True)


class _Bag:
    """Eager copy of one world file. np.load is lazy and would re-decompress every lookup."""

    def __init__(self, path: str):
        z = np.load(path)
        self.d = {k: np.array(z[k]) for k in z.files}
        z.close()

    def __getitem__(self, key):
        return self.d[key]

    def __contains__(self, key):
        return key in self.d


_OPEN: dict = {}


def _load(path: str):
    z = _OPEN.get(path)
    if z is None:
        z = _Bag(path)
        _OPEN[path] = z
    return z


def reduce(metas: list[dict], snrs: tuple[float, ...], label: str) -> dict:
    idle_s = float(sum(m["idle_s"] for m in metas))
    n_events = int(sum(m["n_events"] for m in metas))
    fit_threshold.idle_s = idle_s
    rows = []
    thresholds = {}

    def chunks_for(getter):
        out = []
        for m in metas:
            z = _load(m["path"])
            times, stats = getter(z)
            out.append((np.asarray(times, float), np.asarray(stats, float)))
            pass
        return out

    # Native grid.
    for ai, (target, n_sym, sp) in enumerate(APERTURES):
        span_ms = span_ns(n_sym, sp) / NS_PER_MS
        for gi, grant in enumerate(GRANTS):
            for si, snr in enumerate(snrs):
                for di, det in enumerate(DETS):
                    def getter(z, ai=ai, gi=gi, si=si, di=di):
                        stats = np.asarray(z[f"idle_{ai}_{gi}"][:, si, di], np.float64)
                        times = np.asarray(z[f"idle_t_{ai}"], np.float64)
                        return times, stats
                    ch = chunks_for(getter)
                    if det in FROZEN_DETS:
                        thr = 8.0
                        source = "frozen_A8"
                    elif det in BOUNDS or det in CALIBRATED:
                        thr = fit_threshold(ch)
                        source = "calibration_idle"
                    else:
                        thr = fit_threshold(ch)
                        source = "calibration_idle"
                    thresholds[(det, target, grant, snr, "native")] = thr
                    alarms = sum(count_alarms(t, s, thr) for t, s in ch)
                    finite = np.concatenate([s[np.isfinite(s)] for _t, s in ch]) if ch else np.zeros(0)
                    # Events.
                    det_flags = []
                    chain_flags = []
                    lams = []
                    dopps = []
                    for m in metas:
                        z = _load(m["path"])
                        ev = np.asarray(z[f"ev_{ai}"][:, gi, si, di], np.float64)
                        chn = np.asarray(z[f"chain_{ai}"][:, gi, si, di], np.float64)
                        det_flags.append(np.isfinite(ev) & (ev >= thr))
                        chain_flags.append(np.isfinite(chn) & (chn >= thr))
                        if gi == 0 and di == DETS.index("known_doppler_glrt"):
                            lams.append(np.asarray(z[f"lam_{ai}"][:, si], np.float64))
                            dopps.append(np.asarray(z[f"dopp_{ai}"], np.float64))
                        pass
                    hits = np.concatenate(det_flags) if det_flags else np.zeros(0, dtype=bool)
                    chits = np.concatenate(chain_flags) if chain_flags else np.zeros(0, dtype=bool)
                    n = int(hits.size)
                    k = int(hits.sum())
                    kc = int(chits.sum())
                    p, lo, hi = wilson(k, n)
                    pc, loc, hic = wilson(kc, n)
                    completion = span_ms + PROC_NS / NS_PER_MS
                    structural = completion > 200.0
                    row = {
                        "partition": label, "family": "native", "detector": det,
                        "bound_class": "oracle_doppler" if det in BOUNDS else (
                            "frozen_reference" if det in FROZEN_DETS else "calibrated"),
                        "target_duration_ms": target, "span_ms": span_ms,
                        "n_symbols": n_sym, "spacing_ms": sp * 0.5, "grant": grant,
                        "snr_db": snr, "schedule": "onset",
                        "n_events": n, "n_detect": k, "p_detect": p,
                        "p_low": lo, "p_high": hi,
                        "p_deadline_fail": (1.0 - p) if n else float("nan"),
                        "structural_deadline_miss": bool(structural),
                        "completion_ms": completion,
                        "n_detect_chain": kc, "p_detect_chain": pc,
                        "p_chain_low": loc, "p_chain_high": hic,
                        "false_alarms": alarms, "idle_s": idle_s,
                        "fa_per_min": alarms / (idle_s / 60.0) if idle_s else float("nan"),
                        "fa_upper95_per_min": fa_upper_per_min(alarms, idle_s),
                        "threshold": thr, "threshold_source": source,
                        "n_idle_finite": int(finite.size),
                        "idle_mean": float(np.mean(finite)) if finite.size else float("nan"),
                        "idle_std": float(np.std(finite)) if finite.size else float("nan"),
                    }
                    if lams:
                        lam = np.concatenate(lams)
                        row["mean_lambda"] = float(np.mean(lam)) if lam.size else float("nan")
                        if det == "known_doppler_glrt" and np.isfinite(thr) and n_sym >= 4:
                            preds = [predicted_pd(float(v), thr, n_sym, 1) for v in lam]
                            row["analytic_pd"] = float(np.mean(preds)) if preds else float("nan")
                    if dopps and det == "diff_energy" and grant == "full":
                        d = np.concatenate(dopps)
                        row["doppler_median_hz"] = float(np.median(d)) if d.size else float("nan")
                    rows.append(row)
                    # Chain as its own schedule row, same FA accounting.
                    chain_row = dict(row)
                    chain_row["schedule"] = "chain_200"
                    chain_row["n_detect"] = kc
                    chain_row["p_detect"] = pc
                    chain_row["p_low"] = loc
                    chain_row["p_high"] = hic
                    chain_row["p_deadline_fail"] = (1.0 - pc) if n else float("nan")
                    rows.append(chain_row)

        # Placement grid on full grant, delay 0 is already the onset row.
        if label == "calibration":
            continue
        # Open-loop delay is filled after both partitions exist. Store per-delay
        # counts so the parent can choose the delay on calibration data.
    # Per-delay detection counts for the full-grant native grid.
    delay_counts = {}
    for ai, (target, n_sym, sp) in enumerate(APERTURES):
        for si, snr in enumerate(snrs):
            for di, det in enumerate(DETS):
                thr = thresholds[(det, target, "full", snr, "native")]
                counts = np.zeros(len(DELAYS_MS), dtype=int)
                total = 0
                genie = 0
                for m in metas:
                    z = _load(m["path"])
                    cube = np.asarray(z[f"delay_{ai}"][:, :, si, di], np.float64)
                    pass
                    total += cube.shape[0]
                    hit = np.isfinite(cube) & (cube >= thr)
                    counts += hit.sum(axis=0)
                    genie += int(np.any(hit, axis=1).sum())
                delay_counts[(det, target, snr)] = {
                    "counts": counts, "total": total, "genie": genie, "threshold": thr,
                }
    return {"rows": rows, "thresholds": {str(k): v for k, v in thresholds.items()},
            "delay_counts": delay_counts, "idle_s": idle_s, "n_events": n_events,
            "snrs": snrs}


def attach_delays(cal: dict, ev: dict) -> list[dict]:
    """Choose a single delay on calibration, then score it on evaluation."""
    rows = []
    for det in DETS:
        for target, n_sym, sp in APERTURES:
            span_ms = span_ns(n_sym, sp) / NS_PER_MS
            for snr in ev["snrs"]:
                key = (det, target, snr)
                if key not in cal["delay_counts"] or key not in ev["delay_counts"]:
                    continue
                cc = cal["delay_counts"][key]
                # Predeclared rule: among delays whose look finishes by 200 ms,
                # maximize calibration detections. Ties take the earliest delay.
                best_i = int(np.argmax(cc["counts"])) if cc["total"] else 0
                ec = ev["delay_counts"][key]
                k = int(ec["counts"][best_i])
                n = int(ec["total"])
                p, lo, hi = wilson(k, n)
                kg, ng = int(ec["genie"]), n
                pg, log, hig = wilson(kg, ng)
                common = {
                    "partition": "evaluation", "family": "placement", "detector": det,
                    "bound_class": "grid_reference",
                    "target_duration_ms": target, "span_ms": span_ms,
                    "n_symbols": n_sym, "spacing_ms": sp * 0.5, "grant": "full",
                    "snr_db": snr, "n_events": n,
                    "false_alarms": None, "idle_s": ev["idle_s"],
                    "threshold": ec["threshold"],
                    "threshold_source": "per_look_from_continuous_idle",
                    "structural_deadline_miss": span_ms + 1.5 > 200,
                    "completion_ms": span_ms + 1.5,
                }
                rows.append({
                    **common, "schedule": "openloop_delay",
                    "delay_ms": DELAYS_MS[best_i],
                    "n_detect": k, "p_detect": p, "p_low": lo, "p_high": hi,
                    "p_deadline_fail": (1.0 - p) if n else float("nan"),
                    "cal_p_detect": cc["counts"][best_i] / cc["total"] if cc["total"] else float("nan"),
                })
                rows.append({
                    **common, "schedule": "genie_delay",
                    "bound_class": "oracle_placement",
                    "delay_ms": None,
                    "n_detect": kg, "p_detect": pg, "p_low": log, "p_high": hig,
                    "p_deadline_fail": (1.0 - pg) if n else float("nan"),
                })
    return rows


def reduce_extra(metas: list[dict], snrs, label: str, thresholds: dict) -> list[dict]:
    """Dropout, clutter, spacing. Thresholds for new masks are fit when label is calibration
    and applied when label is evaluation. This function only gathers arrays; fitting is outside."""
    rows = []
    idle_s = float(sum(m["idle_s"] for m in metas))
    # Spacing grid.
    for di, dur in enumerate(SPACE_DURATION_MS):
        for ni, n_sym in enumerate(SPACE_N):
            for ki, kind in enumerate(SPACE_KIND):
                key = f"sp_{di}_{ni}_{ki}"
                for si, snr in enumerate(snrs):
                    for dti, det in enumerate(DETS):
                        chunks = []
                        flags = []
                        for m in metas:
                            z = _load(m["path"])
                            if f"{key}_idle" not in z:
                                pass
                                continue
                            chunks.append((np.asarray(z[f"{key}_t"], float),
                                           np.asarray(z[f"{key}_idle"][:, si, dti], float)))
                            flags.append(np.asarray(z[f"{key}_event"][:, si, dti], float))
                            pass
                        if not chunks:
                            continue
                        ident = ("space", det, dur, n_sym, kind, snr)
                        if label == "calibration":
                            if det in FROZEN_DETS:
                                thr = 8.0
                            else:
                                fit_threshold.idle_s = idle_s
                                thr = fit_threshold(chunks)
                            thresholds[ident] = thr
                        else:
                            thr = thresholds.get(ident, float("inf"))
                        alarms = sum(count_alarms(t, s, thr) for t, s in chunks)
                        ev = np.concatenate(flags) if flags else np.zeros(0)
                        hit = np.isfinite(ev) & (ev >= thr)
                        n, k = int(hit.size), int(hit.sum())
                        p, lo, hi = wilson(k, n)
                        rows.append({
                            "partition": label, "family": "spacing", "detector": det,
                            "bound_class": "grid_reference",
                            "target_duration_ms": dur, "span_ms": dur,
                            "n_symbols": n_sym, "spacing_ms": dur / max(n_sym - 1, 1),
                            "schedule_kind": kind, "grant": "full", "snr_db": snr,
                            "schedule": "onset", "n_events": n, "n_detect": k,
                            "p_detect": p, "p_low": lo, "p_high": hi,
                            "p_deadline_fail": (1.0 - p) if n else float("nan"),
                            "false_alarms": alarms, "idle_s": idle_s,
                            "fa_per_min": alarms / (idle_s / 60.0) if idle_s else float("nan"),
                            "fa_upper95_per_min": fa_upper_per_min(alarms, idle_s),
                            "threshold": thr,
                            "resource_samples": n_sym,
                        })
    # Dropout and clutter are recorded on evaluation after calibration thresholds exist.
    return rows


def _present(metas, key: str):
    kept = []
    for m in metas:
        z = _load(m["path"])
        if key in z:
            kept.append(m)
    return kept


def reduce_dropout_clutter(cal_metas, ev_metas, snrs) -> list[dict]:
    rows = []

    def idle_of(metas):
        return float(sum(m["idle_s"] for m in metas))

    for tag, kind in (("drop20", "drop_0.20"), ("drop40", "drop_0.40")):
        cal_use = _present(cal_metas, f"{tag}_idle")
        ev_use = _present(ev_metas, f"{tag}_event")
        for dti, det in enumerate(DETS):
            for si, snr in enumerate(snrs):
                chunks = []
                for m in cal_use:
                    z = _load(m["path"])
                    chunks.append((np.asarray(z[f"{tag}_idle_t"], float),
                                   np.asarray(z[f"{tag}_idle"][:, si, dti], float)))
                fit_threshold.idle_s = idle_of(cal_use)
                thr = 8.0 if det in FROZEN_DETS else fit_threshold(chunks)
                echunks, flags, n_samp = [], [], []
                for m in ev_use:
                    z = _load(m["path"])
                    echunks.append((np.asarray(z[f"{tag}_idle_t"], float),
                                    np.asarray(z[f"{tag}_idle"][:, si, dti], float)))
                    flags.append(np.asarray(z[f"{tag}_event"][:, si, dti], float))
                    n_samp.append(np.asarray(z[f"{tag}_n_event"], float))
                alarms = sum(count_alarms(t, s, thr) for t, s in echunks)
                ev = np.concatenate(flags) if flags else np.zeros(0)
                hit = np.isfinite(ev) & (ev >= thr)
                n, k = int(hit.size), int(hit.sum())
                p, lo, hi = wilson(k, n)
                samples = np.concatenate(n_samp) if n_samp else np.zeros(0)
                rows.append({
                    "partition": "evaluation", "family": "missing", "detector": det,
                    "bound_class": "calibrated", "target_duration_ms": 66,
                    "span_ms": 66.0, "n_symbols": 12, "grant": kind, "snr_db": snr,
                    "schedule": "onset", "n_events": n, "n_detect": k,
                    "p_detect": p, "p_low": lo, "p_high": hi,
                    "p_deadline_fail": (1.0 - p) if n else float("nan"),
                    "false_alarms": alarms, "idle_s": idle_of(ev_use),
                    "fa_per_min": alarms / (idle_of(ev_use) / 60.0) if ev_use else float("nan"),
                    "fa_upper95_per_min": fa_upper_per_min(alarms, idle_of(ev_use)),
                    "threshold": thr,
                    "mean_samples": float(np.mean(samples)) if samples.size else float("nan"),
                })
    for scale, tag in ((0.0, "clutter0"), (4.0, "clutter4")):
        cal_use = _present(cal_metas, f"{tag}_idle")
        ev_use = _present(ev_metas, f"{tag}_event")
        for j, det in enumerate(("diff_energy", "glrt")):
            for si, snr in enumerate(snrs):
                if snr not in (10.0, 20.0):
                    continue
                chunks = [(np.asarray(_load(m["path"])[f"{tag}_idle_t"], float),
                           np.asarray(_load(m["path"])[f"{tag}_idle"][:, si, j], float))
                          for m in cal_use]
                fit_threshold.idle_s = idle_of(cal_use)
                thr = fit_threshold(chunks)
                echunks = [(np.asarray(_load(m["path"])[f"{tag}_idle_t"], float),
                            np.asarray(_load(m["path"])[f"{tag}_idle"][:, si, j], float))
                           for m in ev_use]
                flags = [np.asarray(_load(m["path"])[f"{tag}_event"][:, si, j], float)
                         for m in ev_use]
                alarms = sum(count_alarms(t, s, thr) for t, s in echunks)
                ev = np.concatenate(flags) if flags else np.zeros(0)
                hit = np.isfinite(ev) & (ev >= thr)
                n, k = int(hit.size), int(hit.sum())
                p, lo, hi = wilson(k, n)
                rows.append({
                    "partition": "evaluation", "family": "clutter", "detector": det,
                    "bound_class": "calibrated", "clutter_scale": scale,
                    "threshold_match": "matched", "target_duration_ms": 66,
                    "span_ms": 66.0, "grant": "full", "snr_db": snr,
                    "schedule": "onset", "n_events": n, "n_detect": k,
                    "p_detect": p, "p_low": lo, "p_high": hi,
                    "false_alarms": alarms, "idle_s": idle_of(ev_use),
                    "fa_per_min": alarms / (idle_of(ev_use) / 60.0) if ev_use else float("nan"),
                    "fa_upper95_per_min": fa_upper_per_min(alarms, idle_of(ev_use)),
                    "threshold": thr,
                })
    return rows


def mismatch_rows(ev_metas, snrs, thresholds) -> list[dict]:
    rows = []
    idle_s = float(sum(m["idle_s"] for m in ev_metas))
    # The known-Doppler threshold at each SNR, native 66 ms full.
    for si, snr in enumerate(snrs):
        thr = thresholds.get(str(("known_doppler_glrt", 66, "full", snr, "native")))
        if thr is None:
            # keys were stringified as the tuple's str form.
            thr = None
        # Recover from the dict written by reduce: keys are str(tuple).
        if thr is None:
            for k, v in thresholds.items():
                if k == str(("known_doppler_glrt", 66, "full", snr, "native")):
                    thr = v
        if thr is None:
            continue
        for tag, note in (("mismatch_event", "true_doppler_plus_10hz"),
                          ("neardc_event", "forced_0.3hz")):
            flags = []
            for m in ev_metas:
                z = _load(m["path"])
                if tag not in z:
                    pass
                    continue
                flags.append(np.asarray(z[tag][:, si], float))
                pass
            if not flags:
                continue
            ev = np.concatenate(flags)
            hit = np.isfinite(ev) & (ev >= thr)
            n, k = int(hit.size), int(hit.sum())
            p, lo, hi = wilson(k, n)
            rows.append({
                "partition": "evaluation", "family": "doppler_mismatch",
                "detector": "known_doppler_glrt", "bound_class": "sensitivity",
                "mismatch": note, "target_duration_ms": 66, "span_ms": 66.0,
                "grant": "full", "snr_db": snr, "schedule": "onset",
                "n_events": n, "n_detect": k, "p_detect": p, "p_low": lo, "p_high": hi,
                "p_deadline_fail": (1.0 - p) if n else float("nan"),
                "threshold": thr, "idle_s": idle_s,
                "note": "threshold is the single-bin null calibrated at 5 Hz",
            })
    return rows


def timing_row() -> dict:
    rng = np.random.default_rng(1)
    L, N = 64, 12
    Y = (rng.normal(size=(L, N, N_SC)) + 1j * rng.normal(size=(L, N, N_SC))) / np.sqrt(2)
    times = np.broadcast_to(np.arange(N) * 0.006, (L, N)).copy()
    mask = np.ones((L, N))
    # Warm the einsum path.
    score_batch(Y[:2], times[:2], mask[:2], f_known=np.full(2, 5.0))
    t0 = time.perf_counter()
    nrep = 4
    for _ in range(nrep):
        score_batch(Y, times, mask, f_known=np.full(L, 5.0))
    elapsed = time.perf_counter() - t0
    per = elapsed / (nrep * L)
    # Leading-term complex multiplies, one look, F bins, K subcarriers.
    T = 0.066
    n_bins = len(doppler_grid(np.array([0.0, T])))
    flops = {
        "diff_energy": f"O(N K) = {N * N_SC} complex differences",
        "time_aware": f"O(N K) = {N * N_SC}",
        "coherent_ndft": f"O(F N K) = {n_bins * N * N_SC}",
        "glrt": f"O(F N K) = {n_bins * N * N_SC}",
        "msd": f"O(R N K) = {2 * N * N_SC}",
        "filterbank_zerofill": f"O(K N log N) FFT, N={N}, K={N_SC}",
        "known_doppler_glrt": f"O(N K) = {N * N_SC}",
    }
    return {"us_per_look_all_detectors": per * 1e6, "batch": L, "n_bins_66ms": n_bins,
            "leading_terms": flops}


def write_csv(rows: list[dict], path: Path) -> None:
    keys = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, "")
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    vals.append("")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")


def plot_all(rows: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    okabe = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442"]
    native = [r for r in rows if r.get("family") == "native" and r.get("partition") == "evaluation"
              and r.get("schedule") == "onset" and r.get("grant") == "full"]
    show = [d for d in DETS if d != "diff_frozen"]

    def series(det, target):
        pts = [r for r in native if r["detector"] == det and r["target_duration_ms"] == target]
        pts.sort(key=lambda r: r["snr_db"])
        return pts

    with plt.style.context({
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "figure.facecolor": "white",
    }):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), layout="constrained", sharey=True)
        panels = [(66, "66 ms, 12 symbols, 6 ms spacing"),
                  (50, "48 ms span, 9 symbols, 6 ms spacing"),
                  (150, "150 ms span, 26 symbols, 6 ms spacing"),
                  (33, "36 ms span, 7 symbols, 6 ms spacing")]
        for ax, (target, title) in zip(axes.ravel(), panels):
            for color, det in zip(okabe, show):
                pts = series(det, target)
                if not pts:
                    continue
                x = [p["snr_db"] for p in pts]
                y = [p["p_detect"] for p in pts]
                lo = [max(0.0, p["p_detect"] - p["p_low"]) for p in pts]
                hi = [max(0.0, p["p_high"] - p["p_detect"]) for p in pts]
                ax.errorbar(x, y, yerr=[lo, hi], color=color, marker="o", ms=3, lw=1.0,
                            elinewidth=0.6, capsize=1.5, label=det)
            ax.set_title(title)
            ax.set_xlabel("Configured echo SNR (dB)")
            ax.set_ylim(-0.05, 1.05)
            ax.axhline(0.5, color="0.7", lw=0.4)
        axes[0, 0].set_ylabel("Probability of detection by 200 ms")
        axes[1, 0].set_ylabel("Probability of detection by 200 ms")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        fig.suptitle("Onset-aligned full look, evaluation seeds. Bars are Wilson 95% intervals.\n"
                     "known_doppler_glrt uses the true path Doppler and is a reference, not a scheduler.")
        fig.savefig(out_dir / "detection_vs_snr.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained", sharey=True)
        for ax, snr in zip(axes, (10, 20)):
            for color, det in zip(okabe, show):
                pts = [r for r in native if r["detector"] == det and r["snr_db"] == snr]
                pts.sort(key=lambda r: r["span_ms"])
                ax.plot([p["span_ms"] for p in pts], [p["p_detect"] for p in pts],
                        color=color, marker="o", ms=3.5, lw=1.0, label=det)
            ax.set_title(f"{snr} dB echo SNR")
            ax.set_xlabel("Aperture span (ms)")
            ax.set_ylim(-0.05, 1.05)
        axes[0].set_ylabel("Probability of detection by 200 ms")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        fig.suptitle("Full grant, 6 ms symbol step, onset aligned. Evaluation seeds.")
        fig.savefig(out_dir / "detection_vs_aperture.pdf")
        plt.close(fig)

        # Heatmap: rows detectors, columns SNR, panels apertures, full grant.
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm
        targets = [a[0] for a in APERTURES]
        fig, axes = plt.subplots(2, 4, figsize=(11.0, 6.2), layout="constrained")
        norm = Normalize(0, 1)
        cmap = plt.get_cmap("viridis")
        last_im = None
        for ax, target in zip(axes.ravel(), targets):
            span = next(span_ns(n, s) / NS_PER_MS for t, n, s in APERTURES if t == target)
            grid = np.full((len(show), len(SNRS)), np.nan)
            hatch = np.zeros_like(grid, dtype=bool)
            for i, det in enumerate(show):
                for j, snr in enumerate(SNRS):
                    hit = [r for r in native if r["detector"] == det
                           and r["target_duration_ms"] == target and r["snr_db"] == snr]
                    if not hit:
                        continue
                    r = hit[0]
                    grid[i, j] = r["p_detect"]
                    hatch[i, j] = r.get("fa_upper95_per_min", 0) > 1.0
            last_im = ax.imshow(grid, vmin=0, vmax=1, cmap=cmap, aspect="auto",
                                interpolation="nearest")
            ax.set_xticks(range(len(SNRS)))
            ax.set_xticklabels([str(s) for s in SNRS], rotation=90, fontsize=6)
            ax.set_yticks(range(len(show)))
            ax.set_yticklabels(show, fontsize=6)
            ax.set_title(f"{target} ms target, {span:.0f} ms span", fontsize=8)
            for i in range(len(show)):
                for j in range(len(SNRS)):
                    if not np.isfinite(grid[i, j]):
                        continue
                    shade = grid[i, j]
                    color = "black" if shade >= 0.72 else "white"
                    ax.text(j, i, f"{100 * shade:.0f}", ha="center", va="center",
                            color=color, fontsize=5.5)
                    if hatch[i, j]:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                                   hatch="///", edgecolor="0.2", lw=0.0))
        axes.ravel()[-1].axis("off")
        fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01,
                     label="Timely detection (proportion of events)")
        fig.suptitle("Full grant, onset aligned, evaluation partition.\n"
                     "Hatched cells have a one-sided 95% false-alarm upper bound above 1 per idle minute.\n"
                     "Numbers are percentages. known_doppler_glrt is an oracle-frequency reference.")
        fig.savefig(out_dir / "detector_feasibility_heatmap.pdf")
        plt.close(fig)


def minimums(rows: list[dict]) -> dict:
    targets = (0.50, 0.80, 0.90, 0.95, 0.99)
    out = []
    native = [r for r in rows if r.get("family") == "native" and r.get("partition") == "evaluation"
              and r.get("schedule") == "onset"]
    for det in DETS:
        for grant in GRANTS:
            for rel in targets:
                cands = [r for r in native if r["detector"] == det and r["grant"] == grant
                         and r["p_detect"] >= rel and r.get("fa_upper95_per_min", 9) <= 1.0
                         and not r.get("structural_deadline_miss")]
                if not cands:
                    out.append({"detector": det, "grant": grant, "reliability": rel,
                                "min_snr_db": None, "min_span_ms": None})
                    continue
                best_snr = min(cands, key=lambda r: (r["snr_db"], r["span_ms"]))
                best_span = min(cands, key=lambda r: (r["span_ms"], r["snr_db"]))
                out.append({
                    "detector": det, "grant": grant, "reliability": rel,
                    "min_snr_db": best_snr["snr_db"], "min_snr_span_ms": best_snr["span_ms"],
                    "min_snr_p": best_snr["p_detect"], "min_snr_p_low": best_snr["p_low"],
                    "min_span_ms": best_span["span_ms"], "min_span_snr_db": best_span["snr_db"],
                    "min_span_p": best_span["p_detect"], "min_span_p_low": best_span["p_low"],
                    "wilson_meets": best_snr["p_low"] >= rel,
                })
    return {"targets": out}


def select_spacing(rows: list[dict]) -> dict:
    """Predeclared rule: on calibration, at 10 dB, maximize Pd among FA-feasible cells.
    The reported number is that cell's evaluation result, not the best evaluation cell."""
    chosen = {}
    cal = [r for r in rows if r.get("family") == "spacing" and r.get("partition") == "calibration"
           and r.get("snr_db") == 10 and r["detector"] in CALIBRATED]
    ev = [r for r in rows if r.get("family") == "spacing" and r.get("partition") == "evaluation"
          and r["detector"] in CALIBRATED]
    for det in CALIBRATED:
        pool = [r for r in cal if r["detector"] == det and r.get("fa_upper95_per_min", 9) <= 1.0]
        if not pool:
            chosen[det] = None
            continue
        best = max(pool, key=lambda r: (r["p_detect"], -r["n_symbols"], -r["span_ms"]))
        match = [r for r in ev if r["detector"] == det and r["snr_db"] == 10
                 and r["span_ms"] == best["span_ms"] and r["n_symbols"] == best["n_symbols"]
                 and r.get("schedule_kind") == best.get("schedule_kind")]
        chosen[det] = {"calibration": {k: best[k] for k in
                       ("span_ms", "n_symbols", "schedule_kind", "p_detect", "fa_upper95_per_min")},
                       "evaluation": match[0] if match else None}
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reduce-only", action="store_true")
    args = ap.parse_args()
    self_test()
    verify_radio()
    if args.smoke:
        cal, ev = (4200, 4201), (4300, 4301)
        snrs = (10, 30)
        out = ROOT / "artifacts" / "detector-feasibility-smoke"
        spacing = False
    else:
        cal, ev = CAL_SEEDS, EVAL_SEEDS
        snrs = SNRS
        out = ROOT / "artifacts" / "detector-feasibility"
        spacing = True
    for s in list(cal) + list(ev):
        if s in FORBIDDEN:
            raise SystemExit(f"seed {s} is reserved")
    out.mkdir(parents=True, exist_ok=True)
    world_dir = out / "worlds"
    world_dir.mkdir(exist_ok=True)

    def meta_from_disk(seed: int) -> dict:
        cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
        world = generate_world(seed, cfg)
        events = [e for e in world.events if e["onset_ns"] >= WARMUP_NS and e["end_ns"] <= DURATION_NS]
        intervals = [(e["onset_ns"], e["end_ns"]) for e in events]
        return {"seed": seed, "n_events": len(events), "idle_s": merge_idle_seconds(intervals),
                "path": str(world_dir / f"world_{seed}.npz"), "seconds": 0.0, "n_cached": 0}

    def run_all(seeds):
        if args.reduce_only:
            return [meta_from_disk(s) for s in seeds]
        metas = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_world, s, snrs, str(world_dir), True, spacing): s for s in seeds}
            for fut in as_completed(futs):
                meta = fut.result()
                metas.append(meta)
                print(f"seed {meta['seed']} events {meta['n_events']} "
                      f"{meta['seconds']:.1f}s cache {meta['n_cached']}", flush=True)
        return metas

    print("calibration", flush=True)
    cal_meta = run_all(cal)
    print("evaluation", flush=True)
    ev_meta = run_all(ev)
    print("reducing", flush=True)
    cal_red = reduce(cal_meta, snrs, "calibration")
    ev_rows = apply_cal_thresholds(ev_meta, cal_red, snrs)
    delay_rows = attach_delays(cal_red, ev_red_delays(ev_meta, cal_red, snrs))
    space_thr: dict = {}
    space_cal = reduce_extra(cal_meta, snrs, "calibration", space_thr)
    space_ev = reduce_extra(ev_meta, snrs, "evaluation", space_thr)
    drop_rows = reduce_dropout_clutter(cal_meta, ev_meta, snrs)
    mis_rows = mismatch_rows(ev_meta, snrs, {str(k): v for k, v in cal_red["thresholds"].items()})
    # mismatch_rows looks up stringified keys. cal_red thresholds are already str keys
    # from reduce(). Pass them through.
    mis_rows = mismatch_rows(ev_meta, snrs, cal_red["thresholds"])
    rows = ev_rows + delay_rows + space_cal + space_ev + drop_rows + mis_rows
    # Also keep calibration native rows from cal_red for the record, clearly labeled.
    rows.extend(cal_red["rows"])
    write_csv(rows, out / "detector_comparison.csv")
    write_csv(rows, ROOT / "detector_comparison.csv")
    summary = {
        "calibration_seeds": list(cal),
        "evaluation_seeds": list(ev),
        "n_events_evaluation": ev_red["n_events"] if False else sum(m["n_events"] for m in ev_meta),
        "idle_s_evaluation": sum(m["idle_s"] for m in ev_meta),
        "n_events_calibration": sum(m["n_events"] for m in cal_meta),
        "idle_s_calibration": sum(m["idle_s"] for m in cal_meta),
        "timing": timing_row(),
        "minimums": minimums(ev_rows),
        "spacing_selection": select_spacing(space_cal + space_ev),
        "snr_definition": {
            "echo_snr_db": "10 log10(E|echo|^2 / E|noise|^2) per subcarrier, clutter excluded",
            "noise_floor": 1.0,
            "clutter_amplitude": 6.0,
            "scr_db_at_echo_snr": "echo_snr_db - 20 log10(6) = echo_snr_db - 15.56",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    plot_all(ev_rows, ROOT)
    plot_all(ev_rows, out)
    for name in ("detection_vs_snr.pdf", "detection_vs_aperture.pdf", "detector_feasibility_heatmap.pdf"):
        # plot_all writes into out_dir; the ROOT call already placed them at the root.
        pass
    print("done", summary["n_events_evaluation"], "events", flush=True)


def apply_cal_thresholds(ev_meta, cal_red, snrs) -> list[dict]:
    """Rebuild evaluation native rows using calibration thresholds."""
    # Reuse reduce() machinery by temporarily pointing fit at calibration thresholds.
    saved = {}
    # Build a fake by calling reduce on eval then overwriting the decision with cal thresholds.
    # Cleaner: call the same counting loops here.
    idle_s = float(sum(m["idle_s"] for m in ev_meta))
    rows = []
    thr_map = cal_red["thresholds"]
    for ai, (target, n_sym, sp) in enumerate(APERTURES):
        span_ms = span_ns(n_sym, sp) / NS_PER_MS
        for gi, grant in enumerate(GRANTS):
            for si, snr in enumerate(snrs):
                for di, det in enumerate(DETS):
                    thr = thr_map[str((det, target, grant, snr, "native"))]
                    alarms = 0
                    finite_n = 0
                    idle_sum = 0.0
                    idle_sq = 0.0
                    hits = []
                    chits = []
                    lams = []
                    for m in ev_meta:
                        z = _load(m["path"])
                        times = np.asarray(z[f"idle_t_{ai}"], float)
                        stats = np.asarray(z[f"idle_{ai}_{gi}"][:, si, di], float)
                        alarms += count_alarms(times, stats, thr)
                        fin = stats[np.isfinite(stats)]
                        finite_n += int(fin.size)
                        idle_sum += float(np.sum(fin)) if fin.size else 0.0
                        idle_sq += float(np.sum(fin ** 2)) if fin.size else 0.0
                        ev = np.asarray(z[f"ev_{ai}"][:, gi, si, di], float)
                        chn = np.asarray(z[f"chain_{ai}"][:, gi, si, di], float)
                        hits.append(np.isfinite(ev) & (ev >= thr))
                        chits.append(np.isfinite(chn) & (chn >= thr))
                        if det == "known_doppler_glrt" and gi == 0:
                            lams.append(np.asarray(z[f"lam_{ai}"][:, si], float))
                        pass
                    hv = np.concatenate(hits) if hits else np.zeros(0, dtype=bool)
                    cv = np.concatenate(chits) if chits else np.zeros(0, dtype=bool)
                    n, k, kc = int(hv.size), int(hv.sum()), int(cv.sum())
                    p, lo, hi = wilson(k, n)
                    pc, loc, hic = wilson(kc, n)
                    mu = idle_sum / finite_n if finite_n else float("nan")
                    var = idle_sq / finite_n - mu ** 2 if finite_n else float("nan")
                    completion = span_ms + PROC_NS / NS_PER_MS
                    base = {
                        "partition": "evaluation", "family": "native", "detector": det,
                        "bound_class": "oracle_doppler" if det in BOUNDS else (
                            "frozen_reference" if det in FROZEN_DETS else "calibrated"),
                        "target_duration_ms": target, "span_ms": span_ms,
                        "n_symbols": n_sym, "spacing_ms": sp * 0.5, "grant": grant,
                        "snr_db": snr, "n_events": n,
                        "false_alarms": alarms, "idle_s": idle_s,
                        "fa_per_min": alarms / (idle_s / 60.0) if idle_s else float("nan"),
                        "fa_upper95_per_min": fa_upper_per_min(alarms, idle_s),
                        "threshold": thr,
                        "threshold_source": "frozen_A8" if det in FROZEN_DETS else "calibration_idle",
                        "n_idle_finite": finite_n,
                        "idle_mean": mu,
                        "idle_std": math.sqrt(var) if isinstance(var, float) and var > 0 else float("nan"),
                        "structural_deadline_miss": completion > 200,
                        "completion_ms": completion,
                    }
                    if lams:
                        lam = np.concatenate(lams)
                        base["mean_lambda"] = float(np.mean(lam))
                        if n_sym >= 4 and np.isfinite(thr):
                            base["analytic_pd"] = float(np.mean([
                                predicted_pd(float(v), thr, n_sym, 1) for v in lam]))
                    onset = dict(base, schedule="onset", n_detect=k, p_detect=p,
                                 p_low=lo, p_high=hi,
                                 p_deadline_fail=(1.0 - p) if n else float("nan"),
                                 n_detect_chain=kc, p_detect_chain=pc)
                    chain = dict(base, schedule="chain_200", n_detect=kc, p_detect=pc,
                                 p_low=loc, p_high=hic,
                                 p_deadline_fail=(1.0 - pc) if n else float("nan"))
                    rows.append(onset)
                    rows.append(chain)
    return rows


def ev_red_delays(ev_meta, cal_red, snrs) -> dict:
    """Delay counts on evaluation using calibration thresholds."""
    delay_counts = {}
    thr_map = cal_red["thresholds"]
    for ai, (target, _n, _sp) in enumerate(APERTURES):
        for si, snr in enumerate(snrs):
            for di, det in enumerate(DETS):
                thr = thr_map[str((det, target, "full", snr, "native"))]
                counts = np.zeros(len(DELAYS_MS), dtype=int)
                total = 0
                genie = 0
                for m in ev_meta:
                    z = _load(m["path"])
                    cube = np.asarray(z[f"delay_{ai}"][:, :, si, di], float)
                    pass
                    total += cube.shape[0]
                    hit = np.isfinite(cube) & (cube >= thr)
                    counts += hit.sum(axis=0)
                    genie += int(np.any(hit, axis=1).sum()) if cube.size else 0
                delay_counts[(det, target, snr)] = {
                    "counts": counts, "total": total, "genie": genie, "threshold": thr,
                }
    return {"delay_counts": delay_counts, "idle_s": float(sum(m["idle_s"] for m in ev_meta)),
            "snrs": snrs}


if __name__ == "__main__":
    main()
