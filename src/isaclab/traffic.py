"""Communication-side features, LSH representation and calibrated onset forecasts.

Only observations whose available_ns <= decision time contribute.  Payloads and
persistent identities are never used.  Device identity confidence is not treated
as a motion probability; a separate onset predictor is trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .config import rng
from .constants import NS_PER_MS, NS_PER_S


def window_features(packets: Sequence[Mapping[str, Any]], t_ns: int,
                    windows_ms: Sequence[int]) -> tuple[np.ndarray, dict[str, float]]:
    """Trailing metadata features using only packets available at t_ns."""
    avail = np.asarray([p["available_ns"] for p in packets], dtype=np.int64) if packets else np.array([], dtype=np.int64)
    observed = np.asarray([p["observed_ns"] for p in packets], dtype=np.int64) if packets else np.array([], dtype=np.int64)
    ready = np.asarray([p.get("feature_ready_ns", p["available_ns"]) for p in packets], dtype=np.int64) if packets else np.array([], dtype=np.int64)
    lengths = np.asarray([p["length_bytes"] for p in packets], dtype=float) if packets else np.array([], dtype=float)
    is_ul = np.asarray([p.get("direction") == "ul" for p in packets], dtype=float) if packets else np.array([], dtype=float)
    mask = (ready <= t_ns) & (observed <= t_ns) & (avail <= t_ns)
    feats: list[float] = []
    names: list[str] = []
    last_age = (t_ns - float(np.max(avail[mask]))) / NS_PER_S if mask.any() else 10.0
    for wms in windows_ms:
        lo = t_ns - int(wms * NS_PER_MS)
        m = mask & (observed >= lo) & (observed <= t_ns)
        idx = np.where(m)[0]
        cnt = float(idx.size)
        feats += [cnt, float(lengths[idx].sum()), float(is_ul[idx].mean()) if cnt else 0.0,
                  float(np.std(lengths[idx])) if cnt else 0.0]
        names += [f"count_{wms}", f"bytes_{wms}", f"ul_ratio_{wms}", f"bytes_std_{wms}"]
        if idx.size >= 2:
            ia = np.diff(np.sort(avail[idx])) / NS_PER_S
            feats += [float(np.mean(ia)), float(np.std(ia))]
        else:
            feats += [0.0, 0.0]
        names += [f"iat_mean_{wms}", f"iat_std_{wms}"]
        # burst rate: maximum 10 ms bin count inside window
        if idx.size:
            rel = (avail[idx] - lo) / (10 * NS_PER_MS)
            bins = np.floor(rel).astype(int)
            _, counts = np.unique(bins, return_counts=True)
            burst = float(counts.max())
        else:
            burst = 0.0
        feats += [burst, 1.0 if cnt == 0 else 0.0]
        names += [f"burst_{wms}", f"empty_{wms}"]
    feats += [last_age, float(mask.sum())]
    names += ["last_age_s", "total_available"]
    meta = {"zero_vector": float(np.linalg.norm(feats) == 0.0),
            "n_available": float(mask.sum()), "last_age_s": last_age}
    return np.asarray(feats, dtype=np.float64), meta


class LSHRepresentation:
    """64 random hyperplane bits on standardized vectors + prototype similarity."""

    def __init__(self, n_bits: int = 64, seed: int = 20261211, n_prototypes: int = 16):
        self.n_bits = n_bits
        self.seed = int(seed)
        self.n_prototypes = n_prototypes
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.hyperplanes: np.ndarray | None = None
        self.prototypes: np.ndarray | None = None

    def fit(self, X: np.ndarray, positive_mask: np.ndarray | None = None) -> "LSHRepresentation":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self.mean = X.mean(axis=0)
        self.scale = X.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.0
        Xs = (X - self.mean) / self.scale
        g = rng(self.seed, "lsh", "hyperplanes")
        self.hyperplanes = g.normal(size=(self.n_bits, X.shape[1]))
        P = Xs if positive_mask is None else Xs[positive_mask]
        if P.shape[0] == 0:
            P = Xs
        if P.shape[0] > self.n_prototypes:
            keep = np.linspace(0, P.shape[0] - 1, self.n_prototypes).astype(int)
            P = P[keep]
        self.prototypes = self.bits(P)
        return self

    def bits(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xs = (X - self.mean) / self.scale
        return (Xs @ self.hyperplanes.T >= 0).astype(np.uint8)

    def similarity(self, X: np.ndarray) -> np.ndarray:
        """Mean Hamming similarity in [0,1]; zero vectors are handled explicitly."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        zero = np.linalg.norm(X, axis=1) == 0
        b = self.bits(X)
        sims = 1.0 - np.mean(b[:, None, :] != self.prototypes[None, :, :], axis=2)
        out = sims.mean(axis=1)
        out[zero] = 0.0
        return out

    @property
    def n_features(self) -> int:
        return 1


@dataclass
class ForecastModel:
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float
    lsh: LSHRepresentation
    feature_names: list[str]
    calibrated: bool = False
    platt_a: float = 1.0
    platt_b: float = 0.0

    def raw_logit(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xs = (X - self.scaler_mean) / self.scaler_scale
        lsh_sim = self.lsh.similarity(X)[:, None]
        Z = np.hstack([Xs, lsh_sim])
        return Z @ self.coef + self.intercept

    def predict(self, X: np.ndarray) -> np.ndarray:
        logit = self.raw_logit(X)
        if self.calibrated:
            logit = self.platt_a * logit + self.platt_b
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))


def _build_design(X: np.ndarray, lsh: LSHRepresentation) -> np.ndarray:
    return np.hstack([X, lsh.similarity(X)[:, None]])


def sample_ticks(world, tick_ns: int, horizon_ns: int, min_time_ns: int | None = None):
    """Eligible causal decision ticks and binary onset-in-horizon labels."""
    t0 = min_time_ns if min_time_ns is not None else 0
    ticks = np.arange(t0, world.duration_ns, tick_ns, dtype=np.int64)
    onsets = np.asarray([e["onset_ns"] for e in world.events], dtype=np.int64)
    labels = np.zeros(len(ticks), dtype=np.int8)
    for i, t in enumerate(ticks):
        labels[i] = int(np.any((onsets > t) & (onsets <= t + horizon_ns)))
    return ticks, labels


def collect_dataset(worlds, cfg: Mapping[str, Any], windows_ms: Sequence[int],
                    tick_ns: int | None = None) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    tr = cfg["traffic"]
    tick_ns = tick_ns or int(20 * NS_PER_MS)
    horizon_ns = int(tr["forecast_horizon_ms"] * NS_PER_MS)
    Xs, ys = [], []
    names: list[str] = []
    for w in worlds:
        ticks, labels = sample_ticks(w, tick_ns, horizon_ns,
                                     min_time_ns=int(cfg["study"]["warmup_s"] * NS_PER_S))
        for t, y in zip(ticks, labels):
            x, _ = window_features(w.packets, int(t), windows_ms)
            Xs.append(x)
            ys.append(int(y))
            if not names:
                _, _ = window_features(w.packets, int(t), windows_ms)
                names = [f"f{i}" for i in range(len(x))]
    return np.asarray(Xs, dtype=float), np.asarray(ys, dtype=np.int8), names, {
        "n_ticks": len(ys), "positive_rate": float(np.mean(ys)) if ys else 0.0,
        "horizon_ms": tr["forecast_horizon_ms"], "tick_ms": tick_ns / NS_PER_MS,
    }


def fit_forecast_model(X: np.ndarray, y: np.ndarray, cfg: Mapping[str, Any],
                       feature_names: list[str], calibrate_on: tuple[np.ndarray, np.ndarray] | None = None) -> ForecastModel:
    from sklearn.linear_model import LogisticRegression
    tr = cfg["traffic"]
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    lsh = LSHRepresentation(tr["lsh_bits"], tr["lsh_seed"], tr["lsh_prototypes"])
    pos = y.astype(bool)
    lsh.fit(X, positive_mask=pos)
    Z = np.hstack([(X - mean) / scale, lsh.similarity(X)[:, None]])
    if len(np.unique(y)) < 2:
        coef = np.zeros(Z.shape[1])
        intercept = -20.0 if (len(y) and y.mean() == 0) else 20.0
    else:
        clf = LogisticRegression(C=tr["logistic_C"], max_iter=2000, solver="lbfgs")
        clf.fit(Z, y)
        coef, intercept = clf.coef_.ravel(), float(clf.intercept_[0])
    model = ForecastModel(mean, scale, coef, intercept, lsh, feature_names)
    if calibrate_on is not None:
        Xv, yv = calibrate_on
        lsh_sim = lsh.similarity(Xv)[:, None]
        Zv = np.hstack([(Xv - mean) / scale, lsh_sim])
        raw = 1.0 / (1.0 + np.exp(-np.clip(Zv @ coef + intercept, -30, 30)))
        # Platt scaling on held-out validation sessions only
        from sklearn.linear_model import LogisticRegression as LR
        if len(np.unique(yv)) >= 2:
            platt = LR(C=1.0, max_iter=1000)
            platt.fit(raw.reshape(-1, 1), yv)
            model.platt_a = float(platt.coef_.ravel()[0])
            model.platt_b = float(platt.intercept_[0])
            model.calibrated = True
    return model


def calibrate_probabilities(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    reliability = []
    for b in range(n_bins):
        m = idx == b
        reliability.append({
            "bin": b, "lo": float(bins[b]), "hi": float(bins[b + 1]),
            "n": int(m.sum()),
            "mean_pred": float(probs[m].mean()) if m.any() else None,
            "empirical": float(y[m].mean()) if m.any() else None,
        })
    brier = float(np.mean((probs - y) ** 2)) if len(y) else float("nan")
    eps = 1e-12
    logloss = float(-np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))) if len(y) else float("nan")
    return {"brier": brier, "log_loss": logloss, "reliability": reliability,
            "n": int(len(y)), "positive_rate": float(y.mean()) if len(y) else None}


def prior_only_control(y_train: np.ndarray, y_eval: np.ndarray) -> dict[str, Any]:
    p = float(np.mean(y_train)) if len(y_train) else 0.0
    probs = np.full(len(y_eval), p)
    return {"prior": p, **calibrate_probabilities(probs, y_eval)}


def forecast_at(world, forecast: ForecastModel, t_ns: int,
                windows_ms: Sequence[int]) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Causal prediction at t_ns.  Returns probability, metadata flags, features."""
    x, meta = window_features(world.packets, t_ns, windows_ms)
    p = float(forecast.predict(x[None, :])[0])
    if not np.isfinite(p):
        p = float(np.clip(p, 0.0, 1.0)) if np.isfinite(p) else 0.5
    if meta["zero_vector"]:
        p = min(p, 0.999)
    meta["probability"] = p
    return p, meta, {"x": x}


def permute_identities(packets: Sequence[Mapping[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Permute device keys and filenames; metadata features must not change."""
    g = rng(seed, "identity-permutation")
    keys = sorted({p.get("device_key", "") for p in packets})
    mapping = {k: f"anon-{i:03d}" for i, k in enumerate(g.permutation(keys))}
    out = []
    for p in packets:
        q = dict(p)
        q["device_key"] = mapping.get(q.get("device_key", ""), "anon")
        q.pop("payload", None)
        q.pop("filename", None)
        out.append(q)
    return out
