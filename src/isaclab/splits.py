"""Split construction and leakage checks.

Splits are assigned by robot/session/day/environment before windowing.  Overlapping
windows, repeated paths and derived augmentations share one group.  The manifest is
hashed and frozen; training artifacts must not change when test data changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .provenance import atomic_write_json, sha256_json, utc_now


@dataclass
class Group:
    group_id: str
    session_id: str
    robot_id: str
    day: str
    environment: str
    split: str
    asset_hash: str
    windows: list[dict[str, Any]] = field(default_factory=list)


def assign_splits(groups: Iterable[dict[str, Any]], fractions=(0.6, 0.2, 0.2),
                  seed: int = 0) -> list[dict[str, Any]]:
    import numpy as np
    rows = sorted(groups, key=lambda g: g["group_id"])
    n = len(rows)
    if n == 0:
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    if n >= 3:
        n_train, n_val = max(1, n_train), max(1, n_val)
    split = ["train"] * n
    for i in order[n_train:n_train + n_val]:
        split[i] = "validation"
    for i in order[n_train + n_val:]:
        split[i] = "test"
    for r, s in zip(rows, split):
        r = dict(r)
        r["split"] = s
        yield r


def window_ancestry(session_id: str, start_ns: int, end_ns: int, source_hash: str,
                    window_id: str) -> dict[str, Any]:
    return {
        "window_id": window_id,
        "session_id": session_id,
        "start_ns": int(start_ns),
        "end_ns": int(end_ns),
        "ancestry_hash": sha256_json({"session": session_id, "start": start_ns,
                                       "end": end_ns, "source": source_hash}),
        "asset_hash": source_hash,
    }


def build_split_manifest(groups: list[dict[str, Any]], seed: int = 0) -> dict[str, Any]:
    rows = list(assign_splits(groups, seed=seed))
    df = pd.DataFrame(rows)
    # A group may not appear in more than one split.
    bad = df.groupby("group_id")["split"].nunique()
    if (bad > 1).any():
        raise ValueError(f"group leakage: {list(bad[bad > 1].index)}")
    manifest = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "seed": seed,
        "groups": rows,
        "split_hash": None,
    }
    manifest["split_hash"] = sha256_json(
        [{k: r[k] for k in ("group_id", "session_id", "split", "asset_hash")} for r in rows])
    return manifest


def verify_no_overlap(manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    errors = []
    for r in manifest["groups"]:
        if r["group_id"] in by_split.get(r["split"], set()):
            errors.append(f"duplicate {r['group_id']} in {r['split']}")
        by_split.setdefault(r["split"], set()).add(r["group_id"])
    for a in ("train", "validation", "test"):
        for b in ("train", "validation", "test"):
            if a < b:
                inter = by_split[a] & by_split[b]
                if inter:
                    errors.append(f"overlap {a}/{b}: {sorted(inter)}")
    return not errors, errors


def verify_window_ancestry(rows: Iterable[dict[str, Any]]) -> tuple[bool, list[str]]:
    seen: dict[str, str] = {}
    errors = []
    for r in rows:
        if r["ancestry_hash"] in seen and seen[r["ancestry_hash"]] != r["split"]:
            errors.append(f"window ancestry crosses splits: {r['window_id']}")
        seen[r["ancestry_hash"]] = r["split"]
    return not errors, errors


def freeze_split(manifest: dict[str, Any], path: str | Path) -> str:
    manifest = dict(manifest)
    manifest["frozen_utc"] = utc_now()
    manifest["frozen_hash"] = sha256_json(manifest)
    atomic_write_json(path, manifest)
    return manifest["frozen_hash"]


def load_frozen_split(path: str | Path) -> dict[str, Any]:
    import json
    with open(path) as f:
        m = json.load(f)
    if "frozen_hash" not in m:
        raise ValueError("split manifest is not frozen")
    check = dict(m)
    frozen = check.pop("frozen_hash")
    check.pop("frozen_utc", None)
    if sha256_json(check) != frozen:
        raise ValueError("frozen split manifest hash mismatch")
    return m
