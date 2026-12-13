"""Analytic bistatic radio, SRS-like sampling, motion score and replay contract.

Only the analytic single-reflector path is implemented natively.  Sionna RT and
the NVIDIA Aerial SDK are optional external branches and are never imputed.
Bistatic geometry is used throughout: range is the sum of tx-target and
target-rx path lengths and no monostatic factor of two is applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import rng
from .constants import NS_PER_S, SPEED_OF_LIGHT


def path_length(pos: np.ndarray, tx: Sequence[float], rx: Sequence[float]) -> float:
    p = np.asarray(pos, dtype=float)
    tx = np.asarray(tx, dtype=float)
    rx = np.asarray(rx, dtype=float)
    return float(np.linalg.norm(p - tx) + np.linalg.norm(p - rx))


def doppler_hz(t_s: np.ndarray, path_m: np.ndarray, fc: float) -> np.ndarray:
    """Signed Doppler = -(d path/dt)/lambda.  Approaching (decreasing path) is positive."""
    lam = SPEED_OF_LIGHT / fc
    return -np.gradient(path_m, t_s) / lam


def range_doppler_map(t_s: np.ndarray, path_m: np.ndarray, fc: float, bandwidth: float,
                      n_sub: int = 128, n_fft: int | None = None,
                      direct_path_m: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noiseless delay-Doppler map for a single specular path.

    Returns (range_bins_m, doppler_bins_hz, magnitude).  Delay is absolute unless
    direct_path_m is supplied, in which case the excess path is used.
    """
    t_s = np.asarray(t_s, dtype=float)
    path_m = np.asarray(path_m, dtype=float)
    d = path_m - (direct_path_m if direct_path_m is not None else 0.0)
    f = np.linspace(-bandwidth / 2, bandwidth / 2, n_sub, endpoint=False)
    phase = 2 * np.pi * fc / SPEED_OF_LIGHT * d  # [n_slow]
    spat = np.exp(-1j * 2 * np.pi * np.outer(f, d) / SPEED_OF_LIGHT)  # [n_sub, n_slow]
    sig = np.exp(1j * phase)[None, :] * spat
    nfft = n_fft or 8 * len(t_s)
    n_rng = 8 * n_sub
    spec = np.fft.fftshift(np.fft.fft(sig, n=n_rng, axis=0), axes=0)
    spec = np.fft.fftshift(np.fft.fft(spec, n=nfft, axis=1), axes=1)
    dop = -np.fft.fftshift(np.fft.fftfreq(nfft, d=(t_s[1] - t_s[0])))
    rng_bins = -np.fft.fftshift(np.fft.fftfreq(n_rng, d=(f[1] - f[0]))) * SPEED_OF_LIGHT
    return rng_bins, dop, np.abs(spec)


def bin_widths(t_s: np.ndarray, bandwidth: float) -> tuple[float, float]:
    """Bistatic delay resolution c/B and Doppler resolution 1/T."""
    t_s = np.asarray(t_s)
    return SPEED_OF_LIGHT / bandwidth, 1.0 / (t_s[-1] - t_s[0] + (t_s[1] - t_s[0]))


@dataclass
class RadioConfig:
    fc_hz: float
    bandwidth_hz: float
    subcarriers: int
    snr_db: float
    clutter_amplitude: float
    noise_floor: float
    tx: np.ndarray
    rx: np.ndarray
    target_start: np.ndarray
    drift_hz: float = 0.0
    # "legacy": `drift_hz` rotates the clutter only, and an exact 0 falls back to a random
    #           N(0, 0.02 Hz) default (every result before Phase 2 used this);
    # "clutter_rotation": the same clutter-only rotation, but the configured value is used
    #           exactly, so 0 is 0;
    # "common_lo": a receiver oscillator offset that multiplies clutter AND echo, exactly.
    drift_model: str = "legacy"

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> "RadioConfig":
        r = cfg["radio"]
        return cls(
            fc_hz=float(r["fc_hz"]), bandwidth_hz=float(r["bandwidth_hz"]),
            subcarriers=int(r["subcarriers"]), snr_db=float(r["snr_db"]),
            clutter_amplitude=float(r["clutter_amplitude"]),
            noise_floor=float(r["noise_floor"]),
            tx=np.asarray(r["tx_position_m"], dtype=float),
            rx=np.asarray(r["rx_position_m"], dtype=float),
            target_start=np.asarray(r["target_start_m"], dtype=float),
            drift_hz=float(r.get("drift_hz", 0.0)),
            drift_model=str(r.get("drift_model", "legacy")),
        )


class RadioLink:
    """Keyed, policy-independent receiver samples."""

    def __init__(self, cfg: RadioConfig, seed: int, link_key: str = "tx0-rx0"):
        self.cfg = cfg
        self.seed = int(seed)
        self.link_key = link_key
        self.d0 = path_length(cfg.target_start, cfg.tx, cfg.rx)
        g = rng(seed, "channel")
        self.clutter_phase = g.uniform(0, 2 * np.pi, size=cfg.subcarriers)
        self.clutter_amp = cfg.clutter_amplitude * (1.0 + 0.05 * g.normal(size=cfg.subcarriers))
        legacy_default = float(g.normal(0, 0.02))   # always drawn, so the stream never shifts
        if cfg.drift_model == "legacy":
            self.drift_hz = cfg.drift_hz or legacy_default
        elif cfg.drift_model in ("clutter_rotation", "common_lo"):
            self.drift_hz = float(cfg.drift_hz)
        else:
            raise ValueError(f"unknown radio.drift_model {cfg.drift_model!r}")
        self.sigma = cfg.noise_floor
        self.echo_amp = self.sigma * 10 ** (cfg.snr_db / 20.0)
        f = np.arange(cfg.subcarriers) * (cfg.bandwidth_hz / cfg.subcarriers) - cfg.bandwidth_hz / 2
        self.freqs = f

    def sample(self, t_ns: int, world, kind: str = "measured") -> np.ndarray:
        if kind == "sentinel":
            g = rng(self.seed, "sentinel", int(t_ns))
            return (g.normal(size=self.cfg.subcarriers) +
                    1j * g.normal(size=self.cfg.subcarriers)).astype(np.complex64)
        p = world.position_at_ns(t_ns)
        d = path_length(p, self.cfg.tx, self.cfg.rx)
        excess = d - self.d0
        phase = 2 * np.pi * self.cfg.fc_hz / SPEED_OF_LIGHT * excess
        t_s = t_ns / NS_PER_S
        echo = self.echo_amp * np.exp(1j * (phase - 2 * np.pi * self.freqs * excess / SPEED_OF_LIGHT))
        drift = np.exp(1j * 2 * np.pi * self.drift_hz * t_s)
        clutter = self.clutter_amp * np.exp(1j * self.clutter_phase) * drift
        if self.cfg.drift_model == "common_lo":
            echo = echo * drift          # one oscillator rotates every received path
        g = rng(self.seed, "radio_noise", int(t_ns // 1))
        noise = self.sigma * (g.normal(size=self.cfg.subcarriers) +
                              1j * g.normal(size=self.cfg.subcarriers)) / np.sqrt(2)
        return (clutter + echo + noise).astype(np.complex64)

    def static_sample(self, t_ns: int) -> np.ndarray:
        g = rng(self.seed, "static", int(t_ns))
        noise = self.sigma * (g.normal(size=self.cfg.subcarriers) +
                              1j * g.normal(size=self.cfg.subcarriers)) / np.sqrt(2)
        return (self.clutter_amp * np.exp(1j * self.clutter_phase) + noise).astype(np.complex64)


def motion_score(samples: Sequence[np.ndarray], times_ns: Sequence[int],
                 sigma2: float = 1.0, min_samples: int = 2) -> float | None:
    """Scalar causal motion score from consecutive acquired complex CSI.

    Static clutter cancels in the temporal difference; the expected score under
    noise alone is 1.  A log-ratio is returned, clipped for numerical safety.
    """
    if len(samples) < min_samples or len(samples) != len(times_ns):
        return None
    y = np.asarray(samples)
    order = np.argsort(np.asarray(times_ns))
    y = y[order]
    d = np.diff(y, axis=0)
    energy = float(np.mean(np.abs(d) ** 2))
    z = np.log((energy + 1e-12) / (2.0 * sigma2))
    return float(np.clip(z, -20.0, 20.0))


def fit_score_densities(z_pos: np.ndarray, z_neg: np.ndarray) -> dict[str, float]:
    """Regularized Gaussian densities on training scores -> log-likelihood ratio."""
    z_pos = np.asarray(z_pos, dtype=float)
    z_neg = np.asarray(z_neg, dtype=float)
    z_pos = z_pos[np.isfinite(z_pos)]
    z_neg = z_neg[np.isfinite(z_neg)]
    if z_pos.size == 0:
        mu1, sd1 = 1.0, 1.0
    else:
        mu1, sd1 = float(np.mean(z_pos)), float(np.std(z_pos))
    if z_neg.size == 0:
        mu0, sd0 = 0.0, 1.0
    else:
        mu0, sd0 = float(np.mean(z_neg)), float(np.std(z_neg))
    # tail regularization
    prior_sd = 1.0
    n1, n0 = max(z_pos.size, 1), max(z_neg.size, 1)
    var1 = (n1 * sd1 ** 2 + 4 * prior_sd ** 2) / (n1 + 4)
    var0 = (n0 * sd0 ** 2 + 4 * prior_sd ** 2) / (n0 + 4)
    return {"mu1": mu1, "sd1": float(np.sqrt(var1)), "mu0": mu0,
            "sd0": float(np.sqrt(var0)), "n1": int(z_pos.size), "n0": int(z_neg.size)}


def log_likelihood_ratio(z: float, dens: Mapping[str, float]) -> float:
    lp1 = -0.5 * ((z - dens["mu1"]) / dens["sd1"]) ** 2 - np.log(dens["sd1"])
    lp0 = -0.5 * ((z - dens["mu0"]) / dens["sd0"]) ** 2 - np.log(dens["sd0"])
    return float(np.clip(lp1 - lp0, -8.0, 8.0))


class ReplayReader:
    """Reads a replay fixture; unselected frames are replaced by sentinel noise.

    A gap keeps its true elapsed time: acquisition timestamps are never
    renumbered or compressed.
    """

    def __init__(self, iq: np.ndarray, acquisition_ns: np.ndarray, dims: list[str]):
        if iq.ndim != len(dims):
            raise ValueError("wrong axis count")
        self.iq = iq
        self.acquisition_ns = np.asarray(acquisition_ns, dtype=np.int64)
        self.dims = dims
        self.selected = np.ones(len(acquisition_ns), dtype=bool)

    @classmethod
    def from_npz(cls, path: str | Path) -> "ReplayReader":
        z = np.load(path)
        return cls(z["iq"], z["acquisition_ns"], list(z["dims"]))

    def select(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        out = self.iq.copy()
        out[~mask] = 0.0
        return out

    def selected_view(self, mask: np.ndarray, sentinel: np.ndarray | None = None) -> "ReplayReader":
        mask = np.asarray(mask, dtype=bool)
        iq = self.iq.copy()
        if sentinel is None:
            g = rng(0, "replay-sentinel")
            sentinel = (g.normal(size=self.iq.shape[1:]) +
                        1j * g.normal(size=self.iq.shape[1:])).astype(np.complex64)
        iq[~mask] = sentinel
        r = ReplayReader(iq, self.acquisition_ns.copy(), self.dims)
        r.selected = mask
        return r

    def processed_fraction(self) -> float:
        return float(np.mean(self.selected)) if len(self.selected) else 0.0


def validate_neural_mti_input(shape: Sequence[int], required: Sequence[int]) -> None:
    if tuple(shape) != tuple(required):
        raise ValueError(f"NeuralMTI incompatible input shape {tuple(shape)} != {tuple(required)}")
