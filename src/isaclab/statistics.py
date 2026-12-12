"""Paired cluster bootstrap.  Windows and frames are never treated as independent."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def paired_cluster_bootstrap(a: Sequence[float], b: Sequence[float], groups: Sequence[Any],
                             n_resamples: int = 10000, confidence: float = 0.95,
                             seed: int = 12345) -> dict[str, Any]:
    """Bootstrap the paired mean difference a-b by resampling whole clusters.

    a and b must be aligned by the same cluster.  Policies stay together.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have equal shape")
    if len(a) == 0:
        return {"n": 0, "difference": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n_resamples": 0}
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        valid = np.isfinite(a) & np.isfinite(b)
        a, b = a[valid], b[valid]
        groups = np.asarray(groups)[valid]
    groups = np.asarray(groups)
    uniq = list(dict.fromkeys(groups.tolist()))
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    diffs = a - b
    stats = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = []
        for g in pick:
            vals.append(diffs[idx_by_group[g]])
        stats[i] = float(np.mean(np.concatenate(vals)))
    alpha = 1.0 - confidence
    return {
        "n": int(len(diffs)), "n_clusters": len(uniq),
        "difference": float(np.mean(diffs)),
        "ci_low": float(np.percentile(stats, 100 * alpha / 2)),
        "ci_high": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "n_resamples": int(n_resamples),
        "p_two_sided_approx": float(2 * min(np.mean(stats <= 0), np.mean(stats >= 0))),
    }


def sign_consistency(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    d = d[np.isfinite(d)]
    return {"positive": int((d > 0).sum()), "negative": int((d < 0).sum()),
            "zero": int((d == 0).sum()), "n": int(len(d))}
