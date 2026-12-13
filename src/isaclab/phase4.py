"""Phase 4 driver: data roles, seed registry, baseline recount and shared helpers.

Phase 4 asks one narrow question: does reading the age of each forecast beat a fixed delay tuned to exactly the
same network conditions? It reuses the production generator, engine, GLRT, scheduler, ledger, scoring and the
Phase 2/3 reductions; it adds versioned options only (generator `task_process`, engine `scheduler.forecast_queue`,
policy `detector.age_correction`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from . import integration_study as S
from . import phase3 as P3

EVID = Path("evidence/phase4-20261213")
RAW = Path("artifacts/phase4-20261213")
PROTOCOL_VERSION = "phase4-v1"
BASE_COMMIT = "771d8f83c4fee9f8e1bf7acdd198164fbc29c559"

# Data roles (whole worlds). Disjoint from every earlier registry, Phase 3 (50000-59599), the test seeds and the
# reserved confirmatory block.
SEEDS: dict[str, tuple[int, int]] = {
    "smoke": (60000, 60003),
    "gen_pilot": (60100, 60499),        # generator-only workload pilot (intensity choice) and the fallback diagnostic
    "pilot": (60500, 60699),            # falsification pilot: constant 0/50/100 ms equivalence and fixed-delay controls
    "tune": (61000, 61599),             # every choice: fixed horizon under the jitter law, shuffled-age stream, arms
    "final": (62000, 62699),            # one-use independent development evaluation (opened once)
    "final_reserve": (62700, 62999),    # only if the outcome-blind eligible-event count is below 500
    "secondary": (64000, 64399),        # matched-mean correlated two-state, zero and constant 100 ms (separate worlds)
}


def seeds(name: str) -> list[int]:
    a, b = SEEDS[name]
    return list(range(a, b + 1))


def prior_registry(root: Path) -> dict[int, str]:
    owner = dict(P3._prior_registry(root))
    for name, (a, b) in P3.SEEDS.items():
        for s in range(a, b + 1):
            owner[s] = "phase3:" + name
    return owner


def assert_fresh(root: Path | None = None) -> dict[str, Any]:
    owner = prior_registry(root or Path("."))
    seen: dict[int, str] = {}
    for name, (a, b) in SEEDS.items():
        for s in range(a, b + 1):
            if s in owner:
                raise RuntimeError(f"phase-4 seed {s} ({name}) collides with {owner[s]}")
            if s in seen:
                raise RuntimeError(f"phase-4 seed {s} in both {name} and {seen[s]}")
            seen[s] = name
    disk: dict[str, Any] = {}
    if root is not None:
        sc = P3.scan_artifacts(root)
        clash = sorted(s for s in sc["found"] if s in seen and not sc["found"][s] <= {"phase4-20261213"})
        if clash:
            raise RuntimeError(f"phase-4 seeds already present in earlier artifacts: {clash[:5]}")
        disk = {k: v for k, v in sc.items() if k != "found"}
    return {"prior_registry_seeds": len(owner), "phase4_seeds": len(seen), "disk_scan": disk}


def sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def csv_out(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    S._csv(path, rows)


def write_manifest(root: Path) -> dict[str, Any]:
    chk = assert_fresh(root)
    man = {"protocol": PROTOCOL_VERSION, "base_commit": BASE_COMMIT,
           "source_sha": os.environ.get("ISAC_SOURCE_SHA", ""), "tree_hash": os.environ.get("ISAC_TREE_HASH", ""),
           "image_id": os.environ.get("ISAC_IMAGE_ID", ""),
           "roles": {k: {"range": list(v), "worlds": v[1] - v[0] + 1, "sha256_of_seed_list": sha_json(seeds(k))}
                     for k, v in SEEDS.items()},
           "split_unit": "entire world (the world seed is the parent scenario); no packet-, event- or look-level split",
           "reserved_closed": [list(P3.RESERVED_CONFIRMATORY), [10000, 11499]],
           "study_never_run": "study-68b55a0ec461da283d6b",
           "excluded_prior_registry": {"seeds": chk["prior_registry_seeds"]}, "disk_scan": chk["disk_scan"]}
    man["manifest_sha256"] = sha_json({k: v for k, v in man.items() if k != "manifest_sha256"})
    S._write(root / EVID / "seed_manifest.json", man)
    return man


def stage_manifest(root: Path, workers: int = 0) -> dict[str, Any]:
    return write_manifest(root)


# ------------------------------------------------------------------------------------ baseline recount

def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _v(rows: list[dict], comp: str, cand: str) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r[comp] != "timely" and r[cand] == "timely")
    loss = sum(1 for r in rows if r[comp] == "timely" and r[cand] != "timely")
    return {"events": n, "comparator_timely": sum(r[comp] == "timely" for r in rows),
            "candidate_timely": sum(r[cand] == "timely" for r in rows), "wins": wins, "losses": loss,
            "V_pp": 100.0 * (wins - loss) / n if n else None}


def stage_baseline(root: Path, workers: int = 0) -> dict[str, Any]:
    """Recount the Phase 3 locked comparison and the two secondary cells from the saved per-event records."""
    p3 = root / P3.EVID / "eval"
    out: dict[str, Any] = {"protocol": PROTOCOL_VERSION, "base_commit": BASE_COMMIT}
    out["final_primary_H316_vs_A"] = _v(_read(p3 / "final" / "per_event_final.csv"), "A", "H316")
    sec = p3 / "secondary"
    out["secondary_nominal_H316_vs_A"] = _v(_read(sec / "per_event_nominal.csv"), "A", "H316")
    out["secondary_queue100_H316_vs_A"] = _v(_read(sec / "per_event_queued_forecast_delay_100ms.csv"), "A", "H316")
    exp = {"final_primary_H316_vs_A": (620, 129, 78, 8.2258), "secondary_nominal_H316_vs_A": (None, None, None, 4.73),
           "secondary_queue100_H316_vs_A": (None, None, None, -16.17)}
    out["checks"] = {}
    for k, (n, w, l, v) in exp.items():
        r = out[k]
        ok = abs(round(r["V_pp"], 2) - round(v, 2)) <= 0.01 and (n is None or (r["events"], r["wins"], r["losses"]) == (n, w, l))
        out["checks"][k] = bool(ok)
    out["note"] = ("The +8.23 pp primary (700 final worlds) and the +4.73 / -16.17 pp secondary cells (the same 600 secondary worlds, "
                   "nominal and a +100 ms forecast queue delay) come from different cohorts; the primary and the -16.17 pp cell "
                   "must not be read as a paired delay effect. The delay effect is the difference of the two secondary cells.")
    # paired delay effect on the same secondary worlds, per event
    nom = {(r["seed"], r["event"]): r for r in _read(sec / "per_event_nominal.csv")}
    que = {(r["seed"], r["event"]): r for r in _read(sec / "per_event_queued_forecast_delay_100ms.csv")}
    same = sorted(set(nom) & set(que))
    out["secondary_same_event_overlap"] = {"nominal_events": len(nom), "queue100_events": len(que), "shared": len(same)}
    out["all_checks_pass"] = all(out["checks"].values())
    S._write(root / EVID / "baseline" / "historical_recount.json", out)
    return out


def dispatch(root: Path, stage: str, workers: int = 0) -> Any:
    import importlib
    for mod in ("phase4", "phase4_gen", "phase4_clock", "phase4_eval", "phase4_report"):
        try:
            m = importlib.import_module(f"isaclab.{mod}")
        except ModuleNotFoundError:
            continue
        fn = getattr(m, "stage_" + stage, None)
        if fn is not None:
            return fn(root, workers=workers)
    raise SystemExit(f"unknown phase-4 stage: {stage}")
