"""Independent reader, scorer and statistics for the Phase 4 audit.

Standard library plus numpy/scipy only. Nothing here imports `isaclab`. The scoring rules were re-implemented from
the written rules in `metrics.py` (alarm refractory, timely/late matching, post-event exposure mask) and are checked
against the stored alarms, stored scores and saved per-event CSVs by `audit.py extract`.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
REFRACTORY_NS = NS_PER_S
POST_EVENT_NS = 100 * NS_PER_MS
BOOT_B = 10_000


# --------------------------------------------------------------------------------------------- reading

def read_json_gz(path: str | Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(fields) if fields else list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        if np.isnan(v):
            return "nan"
        return f"{v:.10g}"
    if isinstance(v, (np.floating,)):
        return _fmt(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, sort_keys=True)
    return v


# --------------------------------------------------------------------------------------------- arms and scoring

def arm_group(arm_id: str) -> str:
    """Threshold group of an arm, from its id (sensing-only grid arms carry their own geometry; every other arm uses
    the default 6-sample, 180 ms-gap geometry)."""
    m = re.fullmatch(r"N(\d+)_G(\d+)", arm_id)
    if m:
        return f"uniform_n{m.group(1)}_g{m.group(2)}"
    m = re.fullmatch(r"P(\d+)", arm_id)
    if m:
        return f"uniform_n6_g{m.group(1)}"
    return "uniform_n6_g180"


def alarm_times(looks: Sequence[Sequence[Any]], threshold: float, refractory_ns: int = REFRACTORY_NS) -> list[int]:
    out: list[int] = []
    reset = 0
    for look in looks:
        t, z = int(look[0]), look[1]
        if z is None or t < reset:
            continue
        if float(z) >= threshold:
            out.append(t)
            reset = t + refractory_ns
    return out


def score(events: Sequence[dict[str, int]], alarms: Iterable[int], duration_ns: int, deadline_ms: float = 200.0,
          warmup_s: float = 2.0) -> dict[str, Any]:
    """Per-event outcome ('timely' | 'late' | 'missed'), false alarms and valid idle seconds for one world."""
    deadline_ns = int(deadline_ms * NS_PER_MS)
    warm = int(warmup_s * NS_PER_S)
    ev = [e for e in events if warm <= e["onset_ns"] and e["end_ns"] <= duration_ns]
    al = sorted(int(a) for a in alarms if warm <= int(a) <= duration_ns)
    used: set[int] = set()
    cls = ["missed"] * len(ev)
    fa = 0
    for a in al:
        cand = [i for i, e in enumerate(ev) if i not in used and e["onset_ns"] <= a <= e["onset_ns"] + deadline_ns]
        if cand:
            i = min(cand, key=lambda j: ev[j]["onset_ns"])
            used.add(i)
            cls[i] = "timely"
            continue
        late = [i for i, e in enumerate(ev) if i not in used and e["onset_ns"] + deadline_ns < a <= e["end_ns"] + POST_EVENT_NS]
        if late:
            i = min(late, key=lambda j: ev[j]["onset_ns"])
            used.add(i)
            cls[i] = "late"
            continue
        early = [i for i, e in enumerate(ev) if a < e["onset_ns"] and e["onset_ns"] - a <= 1000 * NS_PER_MS]
        inside = [i for i, e in enumerate(ev) if e["onset_ns"] <= a <= e["end_ns"] + POST_EVENT_NS]
        if early or not inside:
            fa += 1
    idle, t = 0, warm
    for e in sorted(ev, key=lambda x: x["onset_ns"]):
        lo = max(t, e["onset_ns"])
        idle += max(0, lo - t)
        t = max(t, e["end_ns"] + POST_EVENT_NS)
    idle += max(0, duration_ns - t)
    return {"classes": cls, "false_alarms": fa, "idle_s": idle / NS_PER_S, "n": len(ev),
            "timely": cls.count("timely"), "late": cls.count("late"), "missed": cls.count("missed")}


def poisson_ub(k: int, minutes: float, conf: float = 0.95) -> float:
    from scipy.stats import chi2
    return float(0.5 * chi2.ppf(conf, 2 * (k + 1)) / minutes)


# --------------------------------------------------------------------------------------------- statistics

def boot_index(n_worlds: int, seed: int, b: int = BOOT_B) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_worlds, size=(b, n_worlds))


def check_unique_events(world_idx: np.ndarray, event_idx: np.ndarray) -> None:
    """Every (world, event) may occur once: a repeated event would be counted twice and shrink every interval."""
    keys = set(zip(map(int, world_idx), map(int, event_idx)))
    if len(keys) != len(world_idx):
        raise ValueError(f"repeated events: {len(world_idx) - len(keys)} duplicate (world, event) rows")


def require_complete(rows: Sequence[dict[str, Any]], seeds: Sequence[int], arm: str) -> None:
    """Every world must carry a record for the arm; a silent gap would bias any paired contrast."""
    got = sorted(int(r["seed"]) for r in rows if r["arm"] == arm)
    missing = sorted(set(map(int, seeds)) - set(got))
    if missing or len(got) != len(set(got)):
        raise ValueError(f"arm {arm}: {len(missing)} missing and {len(got) - len(set(got))} duplicated world records")


class EventTable:
    """Flat per-event table with a failure indicator per arm (1 = late or missed)."""

    def __init__(self, world_idx: np.ndarray, event_idx: np.ndarray, onset_ms: np.ndarray, fail: dict[str, np.ndarray],
                 n_worlds: int, seeds: Sequence[int]):
        self.w, self.e, self.onset_ms, self.fail = world_idx, event_idx, onset_ms, fail
        self.W, self.seeds = n_worlds, list(seeds)
        check_unique_events(world_idx, event_idx)
        for a, f in fail.items():
            if len(f) != len(world_idx):
                raise ValueError(f"arm {a}: {len(f)} outcomes for {len(world_idx)} events (missing pair)")

    def first_event_mask(self) -> np.ndarray:
        """Deterministic one-event-per-world sensitivity: the earliest eligible event of each event-bearing world."""
        keep = np.zeros(len(self.w), bool)
        seen: set[int] = set()
        for j in np.lexsort((self.onset_ms, self.w)):
            if int(self.w[j]) not in seen:
                seen.add(int(self.w[j]))
                keep[j] = True
        return keep

    def hash_event_mask(self) -> np.ndarray:
        """The original package's rule (smallest sha256 of 'seed:event'), reproduced only for reconciliation."""
        keep = np.zeros(len(self.w), bool)
        best: dict[int, tuple[str, int]] = {}
        for j, (w, e) in enumerate(zip(self.w, self.e)):
            h = hashlib.sha256(f"{self.seeds[w]}:{e}".encode()).hexdigest()
            if int(w) not in best or h < best[int(w)][0]:
                best[int(w)] = (h, j)
        for _, j in best.values():
            keep[j] = True
        return keep


def paired(tab: EventTable, comp: str, cand: str, idx: np.ndarray, mode: str = "event",
           mask: np.ndarray | None = None) -> dict[str, Any]:
    """V = 100 (fail_comp - fail_cand), paired by event; world-cluster bootstrap on `idx` (B x W world draws)."""
    m = np.ones(len(tab.w), bool) if mask is None else mask
    if not m.any():
        raise ValueError("no eligible events: the contrast is undefined")
    fc, fb = tab.fail[comp].astype(float), tab.fail[cand].astype(float)
    W = tab.W
    num = np.bincount(tab.w[m], weights=(fc - fb)[m], minlength=W)
    den = np.bincount(tab.w[m], minlength=W).astype(float)
    if mode == "event":
        est = 100.0 * num.sum() / den.sum()
        d = den[idx].sum(1)
        empty = int((d == 0).sum())
        boot = 100.0 * num[idx].sum(1) / np.where(d == 0, np.nan, d)
    else:
        has = den > 0
        dw = np.where(has, num / np.maximum(den, 1.0), 0.0)
        est = 100.0 * dw[has].mean()
        h = has[idx].sum(1).astype(float)
        empty = int((h == 0).sum())
        boot = 100.0 * (dw * has)[idx].sum(1) / np.where(h == 0, np.nan, h)
    b = boot[np.isfinite(boot)]
    wins = int(((fc == 1) & (fb == 0) & m).sum())
    losses = int(((fc == 0) & (fb == 1) & m).sum())
    both_ok = int(((fc == 0) & (fb == 0) & m).sum())
    both_fail = int(((fc == 1) & (fb == 1) & m).sum())
    n = int(m.sum())
    if mode == "event":
        assert abs(est - 100.0 * (wins - losses) / n) < 1e-9, "V != 100 (wins - losses) / events"
    # original-style two-sided p (percentile bootstrap distribution tails around zero) and checks that construct a null
    p_orig = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    cen = b - b.mean()
    p_centered = float((np.abs(cen) >= abs(est)).mean())
    out = {"events": n, "event_bearing_worlds": int((den > 0).sum()), "fail_comparator": int(fc[m].sum()),
           "fail_candidate": int(fb[m].sum()), "wins": wins, "losses": losses, "net": wins - losses,
           "joint_success": both_ok, "joint_failure": both_fail, "V_pp": float(est),
           "boot_mean": float(b.mean()), "boot_sd": float(b.std(ddof=1)),
           "ci95_low": float(np.quantile(b, 0.025)), "ci95_high": float(np.quantile(b, 0.975)),
           "p_orig_style": p_orig, "p_centered_boot": p_centered, "empty_resamples": empty, "weighting": mode}
    return out


def mcnemar_exact(wins: int, losses: int) -> float:
    from scipy.stats import binomtest
    n = wins + losses
    return 1.0 if n == 0 else float(binomtest(wins, n, 0.5).pvalue)


def signflip_p(tab: EventTable, comp: str, cand: str, seed: int, b: int = BOOT_B, mask: np.ndarray | None = None) -> float:
    """World-level sign-flip randomization of the per-world net wins (respects event clustering)."""
    m = np.ones(len(tab.w), bool) if mask is None else mask
    d = (tab.fail[comp].astype(float) - tab.fail[cand].astype(float))
    net = np.bincount(tab.w[m], weights=d[m], minlength=tab.W)
    net = net[net != 0]
    if net.size == 0:
        return 1.0
    obs = abs(net.sum())
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(b, net.size))
    return float(((np.abs((sg * net).sum(1)) >= obs - 1e-12).mean()))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def joint_boot(tab: EventTable, pairs: Sequence[tuple[str, str]], idx: np.ndarray) -> np.ndarray:
    """Bootstrap matrix (B x len(pairs)) of V for several contrasts on the same draws (for sums and identities)."""
    cols = []
    for comp, cand in pairs:
        d = tab.fail[comp].astype(float) - tab.fail[cand].astype(float)
        num = np.bincount(tab.w, weights=d, minlength=tab.W)
        den = np.bincount(tab.w, minlength=tab.W).astype(float)
        cols.append(100.0 * num[idx].sum(1) / np.where(den[idx].sum(1) == 0, np.nan, den[idx].sum(1)))
    return np.stack(cols, axis=1)


def ci(b: np.ndarray) -> tuple[float, float]:
    b = b[np.isfinite(b)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
