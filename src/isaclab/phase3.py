"""Phase 3 driver: data roles, seed manifest, and shared helpers.

Everything is development evidence on simulated worlds. No simulator, scheduler or detector is
added here: Phase 3 configures `integration_study.run_cohort` (production engine and GLRT) and
reduces its stored records with the Phase 2 reduction helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from . import integration_study as S
from . import phase2 as P

EVID = Path("evidence/phase3-20261212")
RAW = Path("artifacts/phase3-20261212")
PROTOCOL_VERSION = "phase3-v1"

# Data roles. Every range is a block of whole worlds (the world seed is the parent scenario).
# Nothing here overlaps a previous cohort, the test seeds, or the reserved confirmatory range.
SEEDS: dict[str, tuple[int, int]] = {
    "smoke": (50000, 50003),
    "train": (51000, 52999),            # Gate P training (2000 worlds); response tables if the gate passes
    "tune": (53000, 53599),             # every choice: features, regularisation, baselines, horizons, arms (600 worlds)
    "screen": (54000, 54899),           # one-use Gate P screening cohort (900 worlds)
    "screen_repair": (55000, 55899),    # only if a leakage or timestamp defect is repaired after screening
    "final": (56000, 56699),            # final independent development evaluation (700 worlds, opened once)
    "final_reserve": (56700, 56999),    # only if the outcome-blind eligible-event count is < 500
    "calibration": (57000, 57399),      # fresh detector-threshold calibration, with events
    "calibration_stationary": (57400, 57519),
    "clock_diagnostic": (58000, 58399),  # Gate P clock-origin diagnostic (randomised task lattice)
    "secondary": (59000, 59599),        # limited secondary checks after the primary is locked
}
RESERVED_CONFIRMATORY = (30000, 31599)
FORBIDDEN_EXTRA = ((10000, 11499),)
TEST_SEEDS = (24500, 24999)


def seeds(name: str) -> list[int]:
    a, b = SEEDS[name]
    return list(range(a, b + 1))


def _prior_registry(root: Path) -> dict[int, str]:
    """Every previously used or reserved world seed, with its owner."""
    owner: dict[int, str] = {}
    for name, (a, b) in S.SEED_PLAN["excluded"].items():
        for s in range(int(a), int(b) + 1):
            owner[s] = "phase0-1:" + name
    for name in S.FRESH:
        for s in S.seeds_of(name):
            owner[s] = "integration:" + name
    for name, (a, b) in P.SEEDS.items():
        for s in range(a, b + 1):
            owner[s] = "phase2:" + name
    for tag, (a, b) in (("reserved_confirmatory", RESERVED_CONFIRMATORY), ("tests", TEST_SEEDS)) + tuple(
            (f"forbidden_{i}", r) for i, r in enumerate(FORBIDDEN_EXTRA)):
        for s in range(a, b + 1):
            owner[s] = tag
    return owner


def scan_artifacts(root: Path) -> dict[str, Any]:
    """Seeds found on disk: `seed_<n>.json.gz` names in artifacts and ranges in committed freeze files."""
    found: dict[int, set[str]] = {}
    pat = re.compile(r"seed_(\d+)\.")
    n_files = 0
    art = root / "artifacts"
    if art.exists():
        for dirpath, _dirs, files in os.walk(art):
            for f in files:
                m = pat.match(f)
                if m:
                    n_files += 1
                    found.setdefault(int(m.group(1)), set()).add(Path(dirpath).relative_to(art).parts[0])
    ranges: list[dict[str, Any]] = []
    for p in sorted((root / "evidence").rglob("*freeze*.json")) + sorted((root / "evidence").rglob("*manifest*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        coh = d.get("cohorts") if isinstance(d, dict) else None
        if isinstance(coh, dict):
            ranges.append({"file": str(p.relative_to(root)), "cohorts": {k: v for k, v in coh.items()}})
    return {"seed_files": n_files, "distinct_seeds_on_disk": len(found), "min": min(found) if found else None,
            "max": max(found) if found else None, "dirs": sorted({d for v in found.values() for d in v}),
            "freeze_files_with_cohorts": ranges, "found": found}


def assert_fresh(root: Path | None = None) -> dict[str, Any]:
    """Phase-3 cohorts are disjoint from each other and from every prior registry and artifact."""
    owner = _prior_registry(root or Path("."))
    seen: dict[int, str] = {}
    for name, (a, b) in SEEDS.items():
        for s in range(a, b + 1):
            if s in owner:
                raise RuntimeError(f"phase-3 seed {s} ({name}) collides with {owner[s]}")
            if s in seen:
                raise RuntimeError(f"phase-3 seed {s} in both {name} and {seen[s]}")
            seen[s] = name
    disk = {}
    if root is not None:
        sc = scan_artifacts(root)
        clash = sorted(s for s in sc["found"] if s in seen and not sc["found"][s] <= {"phase3-20261212"})
        if clash:
            raise RuntimeError(f"phase-3 seeds already present in earlier artifacts: {clash[:5]}")
        disk = {k: v for k, v in sc.items() if k != "found"}
    return {"prior_registry_seeds": len(owner), "phase3_seeds": len(seen), "disk_scan": disk}


def sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def write_manifest(root: Path) -> dict[str, Any]:
    chk = assert_fresh(root)
    man = {"protocol": PROTOCOL_VERSION, "base_commit": os.environ.get("ISAC_SOURCE_SHA", ""),
           "image_id": os.environ.get("ISAC_IMAGE_ID", ""),
           "roles": {k: {"range": list(v), "worlds": v[1] - v[0] + 1,
                         "sha256_of_seed_list": sha_json(seeds(k))} for k, v in SEEDS.items()},
           "split_unit": "entire world (the world seed is the parent scenario); no packet-, event- or look-level split",
           "reserved_closed": [list(RESERVED_CONFIRMATORY), [10000, 11499]],
           "study_never_run": "study-68b55a0ec461da283d6b",
           "excluded_prior_registry": {"seeds": chk["prior_registry_seeds"]},
           "disk_scan": chk["disk_scan"]}
    man["manifest_sha256"] = sha_json({k: v for k, v in man.items() if k != "manifest_sha256"})
    S._write(root / EVID / "seed_manifest.json", man)
    return man


def stage_manifest(root: Path, workers: int = 0) -> dict[str, Any]:
    return write_manifest(root)


def dispatch(root: Path, stage: str, workers: int = 0) -> Any:
    import importlib
    for mod in ("phase3", "phase3_audit", "phase3_gate", "phase3_eval"):
        try:
            m = importlib.import_module(f"isaclab.{mod}")
        except ModuleNotFoundError:
            continue
        fn = getattr(m, "stage_" + stage, None)
        if fn is not None:
            return fn(root, workers=workers)
    raise SystemExit(f"unknown phase-3 stage: {stage}")


def csv_out(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    S._csv(path, rows)
