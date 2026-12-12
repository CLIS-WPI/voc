"""Detector parity: the production kernel against the audit's reference rows.

Scores the audit's historical evaluation worlds (4300-4419) with
`isaclab.glrt.score_glrt` on samples from the production `RadioLink`, then
compares with the committed rows of `detector_comparison.csv` from the audit
branch (commit ce13af5) and, when the audit's raw per-look arrays are mounted
read-only, with the audit's own scores look by look.

These seeds are diagnostics only. Nothing here fits a threshold: the audit's
frozen thresholds are applied as they are. The numbers are regression
references, never optimization targets.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .constants import NS_PER_MS, NS_PER_S
from .events import generate_world
from .glrt import score_glrt
from .metrics import poisson_upper_rate
from .radio import RadioConfig, RadioLink, motion_score

SLOT_NS = 500_000
WARMUP_NS = 2 * NS_PER_S
DURATION_NS = 40 * NS_PER_S
REFRACTORY_S = 1.0
EVAL_SEEDS = tuple(range(4300, 4420))
# geometry key -> (audit aperture index, symbols, spacing slots) or endpoint spec
GEOMETRIES = {
    "u12_66ms": {"kind": "uniform", "n": 12, "spacing_slots": 12, "native_ai": 4},
    "u17_96ms": {"kind": "uniform", "n": 17, "spacing_slots": 12, "native_ai": 5},
    "e8_66ms": {"kind": "endpoint", "n": 8, "duration_ns": 66 * NS_PER_MS,
                "sp_key": "sp_1_1_1"},
}
GLRT_DET_INDEX = 3  # position of "glrt" in the audit's DETS tuple
SNR_INDEX_10DB = 4
REFERENCE_FILE = "evidence/integration-20261212/parity/audit_reference_rows.csv"


def _span_ns(g: dict) -> int:
    if g["kind"] == "endpoint":
        return int(g["duration_ns"])
    return (g["n"] - 1) * g["spacing_slots"] * SLOT_NS


def _look_times(t0: int, g: dict) -> np.ndarray:
    if g["kind"] == "uniform":
        return t0 + np.arange(g["n"], dtype=np.int64) * g["spacing_slots"] * SLOT_NS
    n1 = g["n"] // 2
    n2 = g["n"] - n1
    dur = int(g["duration_ns"])
    a = [t0 + i * SLOT_NS for i in range(n1)]
    b = [t0 + dur - (n2 - 1 - i) * SLOT_NS for i in range(n2)]
    return np.asarray(a + b, dtype=np.int64)


def _idle_starts(intervals: list[tuple[int, int]], g: dict) -> np.ndarray:
    span = _span_ns(g)
    out = []
    t = WARMUP_NS
    while t + span < DURATION_NS:
        t1 = t + span
        if not any(t < b and t1 > a for a, b in intervals):
            out.append(t)
        t += span + SLOT_NS
    return np.asarray(out, dtype=np.int64)


def _idle_seconds(intervals: list[tuple[int, int]]) -> float:
    total = (DURATION_NS - WARMUP_NS) / NS_PER_S
    segs = sorted((max(a, WARMUP_NS), min(b, DURATION_NS)) for a, b in intervals
                  if min(b, DURATION_NS) > max(a, WARMUP_NS))
    covered = 0
    cur = None
    for a, b in segs:
        if cur is None:
            cur = [a, b]
        elif a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            covered += cur[1] - cur[0]
            cur = [a, b]
    if cur is not None:
        covered += cur[1] - cur[0]
    return total - covered / NS_PER_S


def _score_looks(link: RadioLink, world, times: np.ndarray, cache: dict) -> np.ndarray:
    out = np.full(times.shape[0], np.nan)
    for i, row in enumerate(times):
        y = []
        for t in row:
            key = int(t)
            if key not in cache:
                cache[key] = np.asarray(link.sample(key, world), dtype=np.complex128)
            y.append(cache[key])
        ts = row.astype(np.float64) / NS_PER_S
        sc = score_glrt(np.stack(y), ts, bank_span_s=float(ts.max() - ts.min()))
        if sc.value is not None:
            out[i] = sc.value
    return out


def _energy_looks(link: RadioLink, world, times: np.ndarray, cache: dict) -> np.ndarray:
    out = np.full(times.shape[0], np.nan)
    for i, row in enumerate(times):
        y = [cache[int(t)] for t in row]
        z = motion_score(y, [int(t) for t in row], sigma2=1.0, min_samples=2)
        out[i] = math.exp(z) if z is not None else np.nan
    return out


def _world(seed: int, root: str) -> dict[str, Any]:
    cfg = load_config(Path(root) / "configs" / "confirmatory.yaml")
    world = generate_world(int(seed), cfg)
    link = RadioLink(RadioConfig.from_cfg(cfg), world.rng_seeds["channel"])
    events = [e for e in world.events if e["onset_ns"] >= WARMUP_NS and e["end_ns"] <= DURATION_NS]
    intervals = [(int(e["onset_ns"]), int(e["end_ns"])) for e in events]
    cache: dict[int, np.ndarray] = {}
    out: dict[str, Any] = {"seed": int(seed), "n_events": len(events),
                           "idle_s": _idle_seconds(intervals)}
    for name, g in GEOMETRIES.items():
        starts = _idle_starts(intervals, g)
        idle_times = (np.stack([_look_times(int(s), g) for s in starts])
                      if len(starts) else np.zeros((0, g["n"]), dtype=np.int64))
        ev_times = (np.stack([_look_times(int(e[0]), g) for e in intervals])
                    if intervals else np.zeros((0, g["n"]), dtype=np.int64))
        out[f"{name}_idle_t"] = starts / NS_PER_S
        out[f"{name}_idle_F"] = _score_looks(link, world, idle_times, cache)
        out[f"{name}_event_F"] = _score_looks(link, world, ev_times, cache)
        if name == "u12_66ms":
            out["energy_idle"] = _energy_looks(link, world, idle_times, cache)
            out["energy_event"] = _energy_looks(link, world, ev_times, cache)
    return out


def _alarms(times: np.ndarray, stats: np.ndarray, threshold: float) -> int:
    hit = np.sort(times[np.isfinite(stats) & (stats >= threshold)])
    n = 0
    while hit.size:
        n += 1
        hit = hit[hit >= hit[0] + REFRACTORY_S]
    return n


def _reference_rows(root: Path) -> list[dict]:
    with (root / REFERENCE_FILE).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _audit_lookup(rows: list[dict], name: str) -> dict:
    for r in rows:
        if name == "u12_66ms" and r["family"] == "native" and r["detector"] == "glrt" \
                and r["target_duration_ms"] == "66":
            return r
        if name == "u17_96ms" and r["family"] == "native" and r["detector"] == "glrt" \
                and r["target_duration_ms"] == "100":
            return r
        if name == "e8_66ms" and r["family"] == "spacing":
            return r
        if name == "energy_66ms" and r["detector"] == "diff_energy":
            return r
    raise KeyError(name)


def _lookwise(ref_dir: Path, results: list[dict]) -> dict[str, Any]:
    """Compare against the audit's own stored 10 dB GLRT scores, look by look."""
    keys = {
        "u12_66ms": ("idle_4_0", "idle_t_4", "ev_4"),
        "u17_96ms": ("idle_5_0", "idle_t_5", "ev_5"),
        "e8_66ms": ("sp_1_1_1_idle", "sp_1_1_1_t", "sp_1_1_1_event"),
    }
    out: dict[str, Any] = {}
    for name, (idle_key, t_key, ev_key) in keys.items():
        max_abs = 0.0
        max_rel = 0.0
        n = 0
        mismatch_lengths = 0
        for res in results:
            path = ref_dir / f"world_{res['seed']}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            ref_idle = z[idle_key]
            ref = ref_idle[:, SNR_INDEX_10DB, GLRT_DET_INDEX] if ref_idle.ndim == 3 else \
                ref_idle[:, SNR_INDEX_10DB]
            mine = res[f"{name}_idle_F"]
            if ref.shape[0] != mine.shape[0]:
                mismatch_lengths += 1
                continue
            ok = np.isfinite(ref) & np.isfinite(mine)
            if ok.any():
                d = np.abs(ref[ok].astype(np.float64) - mine[ok])
                max_abs = max(max_abs, float(d.max()))
                max_rel = max(max_rel, float((d / np.maximum(np.abs(mine[ok]), 1e-12)).max()))
                n += int(ok.sum())
            ref_ev = z[ev_key]
            if name == "u12_66ms":
                ref_e = ref_ev[:, 0, SNR_INDEX_10DB, GLRT_DET_INDEX]
            elif name == "u17_96ms":
                ref_e = ref_ev[:, 0, SNR_INDEX_10DB, GLRT_DET_INDEX]
            else:
                ref_e = ref_ev[:, SNR_INDEX_10DB, GLRT_DET_INDEX]
            mine_e = res[f"{name}_event_F"]
            if ref_e.shape[0] == mine_e.shape[0] and mine_e.size:
                ok = np.isfinite(ref_e) & np.isfinite(mine_e)
                if ok.any():
                    d = np.abs(ref_e[ok].astype(np.float64) - mine_e[ok])
                    max_abs = max(max_abs, float(d.max()))
                    max_rel = max(max_rel, float((d / np.maximum(np.abs(mine_e[ok]), 1e-12)).max()))
                    n += int(ok.sum())
        out[name] = {"looks_compared": n, "max_abs_diff": max_abs, "max_rel_diff": max_rel,
                     "worlds_with_length_mismatch": mismatch_lengths}
    return out


def _timing(root: Path, reps: int = 400) -> dict[str, float]:
    """Median wall time of one look score, single thread, in microseconds."""
    cfg = load_config(Path(root) / "configs" / "confirmatory.yaml")
    world = generate_world(4300, cfg)
    link = RadioLink(RadioConfig.from_cfg(cfg), world.rng_seeds["channel"])
    out: dict[str, float] = {}
    for name, g in GEOMETRIES.items():
        t = _look_times(WARMUP_NS + 1_000_000_000, g)
        y = np.stack([np.asarray(link.sample(int(x), world), dtype=np.complex128) for x in t])
        ts = t.astype(np.float64) / NS_PER_S
        runs = []
        for _ in range(reps):
            s = time.perf_counter()
            score_glrt(y, ts, bank_span_s=float(ts.max() - ts.min()))
            runs.append(time.perf_counter() - s)
        out[f"glrt_{name}"] = float(np.median(runs) * 1e6)
        if name == "u12_66ms":
            runs = []
            for _ in range(reps):
                s = time.perf_counter()
                motion_score(list(y), [int(x) for x in t], sigma2=1.0, min_samples=2)
                runs.append(time.perf_counter() - s)
            out["energy_u12_66ms"] = float(np.median(runs) * 1e6)
    return out


def run_parity(root: str | Path, workers: int = 16) -> dict[str, Any]:
    root = Path(root)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_world, EVAL_SEEDS, [str(root)] * len(EVAL_SEEDS)))
    rows = _reference_rows(root)
    summary: dict[str, Any] = {
        "seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "worlds": len(results),
        "note": ("Audit seeds are historical diagnostics. Thresholds are the audit's frozen "
                 "values and are not refitted here."),
        "geometries": {},
    }
    idle_s = sum(r["idle_s"] for r in results)
    for name in GEOMETRIES:
        ref = _audit_lookup(rows, name)
        th = float(ref["threshold"])
        ev = np.concatenate([r[f"{name}_event_F"] for r in results])
        idle_F = np.concatenate([r[f"{name}_idle_F"] for r in results])
        fa = sum(_alarms(r[f"{name}_idle_t"], r[f"{name}_idle_F"], th) for r in results)
        n_ev = int(sum(r["n_events"] for r in results))
        det = int(np.sum(np.isfinite(ev) & (ev >= th)))
        summary["geometries"][name] = {
            "threshold_from_audit": th,
            "events": n_ev, "detections": det, "audit_detections": int(ref["n_detect"]),
            "false_alarms": int(fa), "audit_false_alarms": int(ref["false_alarms"]),
            "idle_s": idle_s, "audit_idle_s": float(ref["idle_s"]),
            "fa_per_min": fa / (idle_s / 60.0),
            "fa_upper95_per_min": poisson_upper_rate(int(fa), idle_s / 60.0),
            "audit_fa_upper95_per_min": float(ref["fa_upper95_per_min"]),
            "idle_looks": int(np.isfinite(idle_F).sum()),
            "audit_idle_looks": int(float(ref["n_idle_finite"])) if ref["n_idle_finite"] else None,
            "idle_mean": float(np.nanmean(idle_F)), "idle_std": float(np.nanstd(idle_F)),
        }
    ref = _audit_lookup(rows, "energy_66ms")
    th = float(ref["threshold"])
    ev = np.concatenate([r["energy_event"] for r in results])
    fa = sum(_alarms(r["u12_66ms_idle_t"], r["energy_idle"], th) for r in results)
    summary["energy_66ms"] = {
        "threshold_from_audit": th,
        "detections": int(np.sum(np.isfinite(ev) & (ev >= th))),
        "audit_detections": int(ref["n_detect"]),
        "false_alarms": int(fa), "audit_false_alarms": int(ref["false_alarms"]),
        "statistic": "exp(motion_score) equals the audit's e/(2 sigma^2)",
    }
    ref_dir = Path(os.environ.get("ISAC_AUDIT_REF", "/audit_ref"))
    summary["lookwise"] = _lookwise(ref_dir, results) if ref_dir.is_dir() else \
        {"status": "audit raw arrays not mounted"}
    summary["timing_us_per_look"] = _timing(root)
    summary["elapsed_s"] = time.time() - t0
    out = root / "evidence" / "integration-20261212" / "parity"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "detector_parity.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out / "detector_parity.json")
    return summary
