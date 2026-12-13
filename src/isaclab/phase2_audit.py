"""Phase 2, steps 0 and 1: recompute the previous 5% tables and audit the lead statistic.

Two separate things are checked, and the outputs say which is which:

* TABLE CHECKS read only committed evidence CSVs (per_world, per_event, cue_effect,
  paired_results, arm_summary) and recompute counts and contrasts from them;
* SIMULATION REPLAY reads the git-ignored raw per-world files, regenerates each world from its
  seed with the stored configuration, verifies the exogenous hash against the stored one, and
  attaches the offline cue provenance that the historical statistic did not use.

Nothing here changes a threshold, an arm or a historical file; outputs go to a new directory.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import lead_audit as LA

PRIOR_TAGS = {"controlled_cue_50pm": ("CONTROLLED_CUE", "controlled_cue_50pm_2e16dfdaf349"),
              "task_driven_50pm": ("TASK_DRIVEN", "task_driven_50pm_2e16dfdaf349")}
ASSISTED = {"B": False, "D": False, "S": True}        # arm -> sham?
EVIDENCE = Path("evidence/integration-20261212")
RAW = Path("artifacts/integration-20261212")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x: str) -> float | None:
    return None if x in ("", "None", "nan") else float(x)


def recompute_tables(root: Path, tag: str) -> dict[str, Any]:
    """Table checks: committed CSVs only."""
    ev = root / EVIDENCE / tag
    pw = _read_csv(ev / "per_world.csv")
    pe = _read_csv(ev / "per_event.csv")
    paired = {r["contrast"]: r for r in _read_csv(ev / "paired_results.csv")}
    cue = {r["pair"]: r for r in _read_csv(ev / "cue_effect.csv")}
    arms = sorted({k.split("_eligible")[0] for k in pw[0] if k.endswith("_eligible")})
    out: dict[str, Any] = {"tag": tag, "worlds": len(pw), "arms": {}}
    for a in arms:
        el = np.array([float(r[f"{a}_eligible"]) for r in pw])
        ti = np.array([float(r[f"{a}_timely"]) for r in pw])
        ev_a = [r for r in pe if r["arm"] == a]
        lat = [float(r["latency_ms"]) for r in ev_a
               if r["class"] == "timely" and _f(r["latency_ms"]) is not None]
        late = [float(r["latency_ms"]) for r in ev_a
                if r["class"] in ("timely", "late") and _f(r["latency_ms"]) is not None]
        bearing = el > 0
        out["arms"][a] = {
            "eligible_from_per_world": int(el.sum()), "timely_from_per_world": int(ti.sum()),
            "eligible_from_per_event": len(ev_a),
            "timely_from_per_event": sum(1 for r in ev_a if r["class"] == "timely"),
            "p_fail_pooled": float(1 - ti.sum() / el.sum()),
            "p_fail_event_bearing_world_mean": float(np.mean(1 - ti[bearing] / el[bearing])),
            "event_bearing_worlds": int(bearing.sum()),
            "latency_median_ms_timely_only": float(np.median(lat)) if lat else None,
            "latency_median_ms_timely_and_late": float(np.median(late)) if late else None,
        }

    def pooled(a: str, b: str) -> float:
        return 100.0 * (out["arms"][a]["p_fail_pooled"] - out["arms"][b]["p_fail_pooled"])

    out["contrasts"] = {}
    for c in ("B-A", "D-C", "D-B", "B-P0", "D-S"):
        l, r = c.split("-")
        if l in out["arms"] and r in out["arms"] and c in paired:
            p = paired[c]
            out["contrasts"][c] = {
                "recomputed_pooled_pp": pooled(l, r),
                "stored_point_pp": float(p["difference_pp"]),
                "stored_bootstrap_mean_pp": float(p["bootstrap_mean_pp"]),
                "recompute_minus_stored_point_pp": pooled(l, r) - float(p["difference_pp"]),
                "stored_minus_bootstrap_mean_pp": float(p["difference_pp"]) - float(p["bootstrap_mean_pp"]),
                "V_pp_assisted_better_positive": -pooled(l, r) if l in ("B", "D") else None,
            }
    out["stored_cue_effect"] = {
        k: {"covered_assisted": int(v["covered_assisted"]),
            "covered_disabled": int(v["covered_disabled"]),
            "gained": int(v["gained_by_cue"]), "lost": int(v["lost_with_cue"]),
            "triggered_placements": int(v["triggered_placements"]),
            "effective_lead_n": int(v["effective_lead_n"]),
            "effective_lead_ms_median": _f(v["effective_lead_ms_median"])}
        for k, v in cue.items()}
    return out


def audit_history(root: Path, tag: str, out_dir: Path) -> dict[str, Any]:
    """Simulation replay: regenerate worlds, attach provenance, apply the new audit."""
    from .events import generate_world
    mode, raw_name = PRIOR_TAGS[tag]
    raw = root / RAW / raw_name / "evaluation"
    files = sorted(raw.glob("seed_*.json.gz"))
    cfg = S.arm_config(root, S.Arm("A", "glrt_uniform", False), mode, None, 0.05)
    rows = [S._read_gz(f) for f in files]
    ev_rows: list[dict] = []
    streams: list[dict] = []
    hist: dict[str, dict[str, int]] = {a: {} for a in ASSISTED}
    hash_ok = 0
    for r in rows:
        w = generate_world(int(r["seed"]), cfg, "useful")
        hash_ok += int(w.exogenous_hash() == r["exogenous_hash"])
        wr = LA.world_cue_rows(w, int(r["warmup_ns"]))
        fb = LA.false_burst_ready(w)
        assert len(wr) == len(r["events"]), (r["seed"], len(wr), len(r["events"]))
        for a, sham in ASSISTED.items():
            if a not in r["arms"]:
                continue
            er, st = LA.arm_event_rows(wr, fb, a, True, sham, r["arms"][a], int(r["deadline_ns"]),
                                       int(r["seed"]))
            ev_rows += er
            streams += st
            h = LA.historical_join_audit(wr, er, st, r["arms"][a], int(r["deadline_ns"]))
            for k, v in h.items():
                hist[a][k] = hist[a].get(k, 0) + v
        for a in ("A", "C"):
            if a in r["arms"]:
                er, _ = LA.arm_event_rows(wr, fb, a, False, False, r["arms"][a],
                                          int(r["deadline_ns"]), int(r["seed"]))
                ev_rows += er
    out_dir.mkdir(parents=True, exist_ok=True)

    def flat(rs):
        return [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rs]

    S._csv(out_dir / f"per_event_lead_audit_{tag}.csv", flat(ev_rows))
    S._csv(out_dir / f"cue_stream_triggers_{tag}.csv", flat(streams))
    avail, paths, joins = [], [], []
    for a in sorted({r["arm"] for r in ev_rows}):
        sub = [r for r in ev_rows if r["arm"] == a]
        paths.append({"tag": tag, "arm": a, **LA.path_counts(sub)})
        if a in ASSISTED:
            for key in ("input_lead_ns", "actionable_lead_ns", "placement_lead_ns"):
                avail += [{"tag": tag, "arm": a, **x} for x in LA.lead_availability(sub, key)]
    for a, h in hist.items():
        joins.append({"tag": tag, "arm": a, **h})
    S._csv(out_dir / f"lead_availability_{tag}.csv", avail)
    S._csv(out_dir / f"funnel_counts_{tag}.csv", paths)
    S._csv(out_dir / f"historical_join_audit_{tag}.csv", joins)
    return {"tag": tag, "worlds": len(rows), "exogenous_hash_matches": hash_ok,
            "historical_join": hist, "funnel": paths}


def run(root: str | Path, out: str) -> dict[str, Any]:
    root = Path(root)
    out_dir = root / out
    res: dict[str, Any] = {"table_checks": {}, "simulation_replay": {}}
    for tag in PRIOR_TAGS:
        res["table_checks"][tag] = recompute_tables(root, tag)
        res["simulation_replay"][tag] = audit_history(root, tag, out_dir)
    S._write(out_dir / "prior_recompute_and_join_audit.json", res)
    return res
