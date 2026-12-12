"""Bounded development comparison. Thresholds are frozen before evaluation."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .engine import run_episode
from .events import generate_world
from .experiment import fit_assets
from .metrics import poisson_upper_rate, score_episode

EVIDENCE_REL = Path("evidence/integration-20261212")

SEED_PLAN = {
    "excluded": {
        "historical_train": [1000, 1029],
        "historical_validation": [2000, 2009],
        "historical_pilot": [3000, 3009],
        "prior_audit": [4000, 4119],
        "detector_audit_calibration": [4200, 4239],
        "detector_audit_evaluation": [4300, 4419],
        "historical_test": [5000, 5029],
        "sensitivity": [7000, 7002],
        "stress": [9000, 9002],
        "reserved_confirmatory": [10000, 11499],
        "recovery_development": [20000, 20149],
    },
    "forecast_train": [21200, 21219],
    "forecast_validation": [21220, 21229],
    "detector_calibration": [21000, 21029],
    "pilot": [21980, 21982],
    "development_evaluation": [22000, 22139],
}

ARMS = (
    ("A", "glrt_uniform", False, False),
    ("B", "glrt_uniform", True, False),
    ("C", "glrt_endpoint", False, False),
    ("D", "glrt_endpoint", True, False),
    ("S", "glrt_endpoint", True, True),
)
GEOMETRY = {a[0]: ("uniform" if "uniform" in a[1] else "endpoint") for a in ARMS}


def _seeds(name: str) -> list[int]:
    a, b = SEED_PLAN[name]
    return list(range(int(a), int(b) + 1))


def assert_disjoint() -> None:
    owner: dict[int, str] = {}
    for name, pair in SEED_PLAN["excluded"].items():
        for s in range(int(pair[0]), int(pair[1]) + 1):
            owner[s] = "excluded:" + name
    for name in ("forecast_train", "forecast_validation", "detector_calibration",
                 "pilot", "development_evaluation"):
        for s in _seeds(name):
            if s in owner:
                raise RuntimeError(f"seed {s} collides with {owner[s]}")
            owner[s] = name


def arm_config(geometry_threshold: float | None, sham: bool) -> dict[str, Any]:
    return load_config(overrides={
        "detector": {
            "kind": "glrt",
            "threshold": geometry_threshold,
            "samples": 6,
            "aperture_slots": 132,
            "min_samples": 4,
            "sham": sham,
            "fmax_hz": 40.0,
            "bank_cap": 16,
        },
        "study": {"mode": "development", "simulation_mode": "CONTROLLED_CUE"},
    })


def _alarms(looks: list, threshold: float) -> list[int]:
    alarms: list[int] = []
    reset = 0
    for row in looks:
        t_ns, z = int(row[0]), row[1]
        if z is None or t_ns < reset:
            continue
        if float(z) >= threshold:
            alarms.append(t_ns)
            reset = t_ns + 1_000_000_000
    return alarms


def _execute(seed: int, model, thresholds: dict[str, float | None],
             arms: tuple[str, ...], budget: float = 0.05) -> dict[str, Any]:
    probe = arm_config(None, False)
    world = generate_world(int(seed), probe, "useful")
    events = [{"onset_ns": int(e["onset_ns"]), "end_ns": int(e["end_ns"])} for e in world.events]
    packed = {}
    for arm, policy, comms, sham in ARMS:
        if arm not in arms:
            continue
        th = thresholds.get(GEOMETRY[arm])
        cfg = arm_config(th, sham)
        result = run_episode(world, cfg, policy, densities=None, model=model,
                             comms_enabled=comms, seed=int(seed),
                             budget_fraction=float(budget))
        looks = [[int(r["time_ns"]), None if r["z"] is None else float(r["z"]),
                  int(r["n_samples"]), str(r.get("score_reason", ""))]
                 for r in result.detector_updates]
        scored = score_episode(world, result.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
        packed[arm] = {
            "classifications": scored.classifications,
            "policy": result.policy,
            "alarms_ns": [int(a) for a in result.alarms_ns],
            "looks": looks,
            "score": scored.to_dict(),
            "scheduler": result.scheduler,
            "placements": result.diagnostics.get("placement_log", []),
            "counters": {
                "attempted": result.diagnostics.get("n_detector_attempted"),
                "invalid": result.diagnostics.get("n_detector_invalid"),
                "scored": result.diagnostics.get("n_detector_scored"),
                "alarms": len(result.alarms_ns),
                "infeasible": result.diagnostics.get("n_infeasible_proposals"),
                "refractory_suppressed": result.diagnostics.get("n_refractory_suppressed"),
            },
        }
    return {"seed": int(seed), "events": events,
            "exogenous_hash": world.exogenous_hash(), "arms": packed}


def _job(payload: tuple) -> dict[str, Any]:
    seed, model, thresholds, arms, budget = payload
    return _execute(seed, model, thresholds, arms, budget)


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def _load_done(directory: Path) -> dict[int, dict]:
    done = {}
    if not directory.is_dir():
        return done
    for path in directory.glob("seed_*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        done[int(row["seed"])] = row
    return done


def _pool(seeds: list[int], model, thresholds, arms: tuple[str, ...],
          out_dir: Path, workers: int, budget: float) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_dir)
    pending = [s for s in seeds if s not in done]
    if pending:
        payloads = [(s, model, thresholds, arms, budget) for s in pending]
        if workers <= 1:
            rows = [_job(p) for p in payloads]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_job, payloads))
        for row in rows:
            _write(out_dir / f"seed_{row['seed']}.json", row)
            done[int(row["seed"])] = row
    return [done[s] for s in seeds]


def _fit_threshold(rows: list[dict], arm: str, deadline_ms: float, warmup_s: float) -> dict:
    grouped: dict[int, list] = {}
    worlds = {}
    probe = arm_config(None, False)
    for row in rows:
        seed = int(row["seed"])
        grouped[seed] = row["arms"][arm]["looks"]
        worlds[seed] = generate_world(seed, probe, "useful")
    finite = [float(look[1]) for looks in grouped.values() for look in looks if look[1] is not None]
    if not finite:
        return {"threshold": None, "reason": "no_finite_scores", "false_alarms": 0, "idle_s": 0.0}
    candidates = np.unique(np.quantile(np.asarray(finite), np.linspace(0.0, 1.0, 401)))
    chosen = None
    last = None
    for th in candidates:
        fa = 0
        idle = 0.0
        eligible = 0
        for seed, looks in grouped.items():
            sc = score_episode(worlds[seed], _alarms(looks, float(th)), deadline_ms, warmup_s)
            fa += sc.false_alarms
            idle += sc.idle_s
            eligible += sc.n_eligible
        rate = fa / (idle / 60.0) if idle > 0 else float("inf")
        last = {"threshold": float(th), "false_alarms": int(fa), "idle_s": float(idle),
                "fa_per_min": float(rate), "eligible_events": int(eligible)}
        if rate <= 1.0:
            chosen = last
            break
    if chosen is None:
        return {"threshold": None, "reason": "no_threshold_meets_1_per_min", "highest": last}
    chosen["reason"] = "calibration_upper_rate_at_most_1_per_min"
    chosen["fa_upper95_per_min"] = poisson_upper_rate(chosen["false_alarms"], chosen["idle_s"] / 60.0)
    return chosen


def _model(root: Path):
    cfg = arm_config(None, False)
    assets = fit_assets(cfg, _seeds("forecast_train"), _seeds("forecast_validation"), "useful")
    meta = {"model_hash": assets.model_hash, "densities_unused_for_glrt": assets.densities,
            "forecast_train": _seeds("forecast_train"),
            "forecast_validation": _seeds("forecast_validation")}
    _write(root / EVIDENCE_REL / "forecast_model.json", meta)
    return assets.model


def run_study(root: Path, mode: str, workers: int = 4, budget: float = 0.05,
              evidence_rel: str = str(EVIDENCE_REL)) -> dict[str, Any]:
    assert_disjoint()
    root = Path(root)
    evidence = root / evidence_rel
    evidence.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed_plan": SEED_PLAN,
        "arms": [{"id": a, "policy": p, "comms": c, "sham": s, "geometry": GEOMETRY[a]}
                 for a, p, c, s in ARMS],
        "aperture_slots": 132,
        "requested_samples": 6,
        "snr_db": 10.0,
        "deadline_ms": 200.0,
        "budget_fraction": float(budget),
        "source_sha": os.environ.get("ISAC_SOURCE_SHA", ""),
        "source_tree": os.environ.get("ISAC_TREE_HASH", ""),
        "mode": mode,
    }
    existing = evidence / "seed_manifest.json"
    if existing.exists():
        prior = json.loads(existing.read_text(encoding="utf-8"))
        if prior.get("seed_plan") != manifest["seed_plan"]:
            raise RuntimeError("seed manifest already frozen and does not match")
    else:
        _write(existing, manifest)
    t0 = time.time()
    model = _model(root)
    cal_seeds = _seeds("pilot") if mode == "pilot" else _seeds("detector_calibration")
    eval_seeds = _seeds("pilot") if mode == "pilot" else _seeds("development_evaluation")
    cal_arms = ("A", "B", "C", "D")
    cal_rows = _pool(cal_seeds, model, {"uniform": None, "endpoint": None}, cal_arms,
                     evidence / "calibration", workers, budget)
    cfg0 = arm_config(None, False)
    fitted = {}
    for geometry, members in (("uniform", ("A", "B")), ("endpoint", ("C", "D"))):
        per = {arm: _fit_threshold(cal_rows, arm, cfg0["scheduler"]["deadline_ms"],
                                   cfg0["study"]["warmup_s"]) for arm in members}
        nums = [per[a]["threshold"] for a in members if per[a].get("threshold") is not None]
        shared = None if not nums else float(max(nums))
        fitted[geometry] = {"per_arm": per, "shared_threshold": shared}
    _write(evidence / "calibration_thresholds.json", fitted)
    thresholds = {"uniform": fitted["uniform"]["shared_threshold"],
                  "endpoint": fitted["endpoint"]["shared_threshold"]}
    eval_arms = ("A", "B", "C", "D", "S")
    # Pilot reuses its seeds for a smoke of the frozen threshold. The full
    # study uses a disjoint evaluation range.
    if mode != "pilot":
        overlap = set(cal_seeds) & set(eval_seeds)
        if overlap:
            raise RuntimeError(f"calibration leaked into evaluation: {sorted(overlap)[:5]}")
    rows = _pool(eval_seeds, model, thresholds, eval_arms, evidence / "evaluation", workers, budget)
    summary = reduce_rows(rows, thresholds)
    summary["elapsed_s"] = time.time() - t0
    summary["n_calibration_worlds"] = len(cal_rows)
    summary["n_evaluation_worlds"] = len(rows)
    _write(evidence / "summary.json", summary)
    write_tables(evidence, rows, summary)
    write_figures(evidence, summary)
    write_snippets(evidence, summary)
    return summary


def reduce_rows(rows: list[dict], thresholds: dict) -> dict[str, Any]:
    arms = {}
    per_world = []
    events = []
    for row in rows:
        world_rec = {"seed": row["seed"], "n_events": len(row["events"])}
        for arm, packed in row["arms"].items():
            sc = packed["score"]
            world_rec[f"{arm}_fail"] = sc["p_fail"]
            world_rec[f"{arm}_eligible"] = sc["n_eligible"]
            world_rec[f"{arm}_timely"] = sc["timely"]
            world_rec[f"{arm}_missed"] = sc["missed"] + sc["late"]
            world_rec[f"{arm}_fa"] = sc["false_alarms"]
            world_rec[f"{arm}_idle_s"] = sc["idle_s"]
            world_rec[f"{arm}_granted"] = packed["scheduler"]["granted_fraction"]
            world_rec[f"{arm}_used"] = packed["scheduler"]["realized_fraction"]
            bucket = arms.setdefault(arm, {"eligible": 0, "timely": 0, "late": 0,
                                           "missed": 0, "false_alarms": 0, "idle_s": 0.0,
                                           "granted": [], "used": [], "invalid": 0, "scored": 0})
            bucket["eligible"] += sc["n_eligible"]
            bucket["timely"] += sc["timely"]
            bucket["late"] += sc["late"]
            bucket["missed"] += sc["missed"]
            bucket["false_alarms"] += sc["false_alarms"]
            bucket["idle_s"] += sc["idle_s"]
            bucket["granted"].append(packed["scheduler"]["granted_fraction"])
            bucket["used"].append(packed["scheduler"]["realized_fraction"])
            bucket["invalid"] += int(packed["counters"]["invalid"] or 0)
            bucket["scored"] += int(packed["counters"]["scored"] or 0)
            status = {i: "missed" for i in range(len(row["events"]))}
            alarm_at: dict[int, int] = {}
            for c in packed.get("classifications", []):
                if c.get("class") in ("timely", "late") and "event" in c:
                    status[int(c["event"])] = c["class"]
                    alarm_at[int(c["event"])] = int(c["alarm_ns"])
            for i, ev in enumerate(row["events"]):
                events.append({
                    "seed": row["seed"], "arm": arm, "event_index": i,
                    "onset_ns": int(ev["onset_ns"]), "class": status[i],
                    "alarm_ns": alarm_at.get(i),
                })
        per_world.append(world_rec)
    for arm, bucket in arms.items():
        idle_min = bucket["idle_s"] / 60.0
        bucket["p_detect"] = (bucket["timely"] / bucket["eligible"]) if bucket["eligible"] else None
        bucket["p_fail"] = (1.0 - bucket["p_detect"]) if bucket["p_detect"] is not None else None
        bucket["fa_per_min"] = bucket["false_alarms"] / idle_min if idle_min else None
        bucket["fa_upper95_per_min"] = poisson_upper_rate(bucket["false_alarms"], idle_min) if idle_min else None
        bucket["granted_mean"] = float(np.mean(bucket["granted"])) if bucket["granted"] else None
        bucket["used_mean"] = float(np.mean(bucket["used"])) if bucket["used"] else None
        bucket.pop("granted")
        bucket.pop("used")
    paired = {}
    for left, right, key in (("B", "A", "B_minus_A"), ("D", "C", "D_minus_C")):
        paired[key] = _bootstrap(per_world, left, right)
    inter = _interaction(per_world)
    return {"thresholds": thresholds, "arms": arms, "paired": paired,
            "interaction": inter, "cue_effect": _cue_effect(rows),
            "worlds": per_world, "events": events}


def _cue_effect(rows: list[dict]) -> dict[str, Any]:
    """How often a cue reserves a look the sensing-only arm did not start."""
    slot_ns = 500_000
    out = {}
    for assisted, disabled in (("B", "A"), ("D", "C")):
        eligible = changed = triggered = 0
        for row in rows:
            if assisted not in row["arms"] or disabled not in row["arms"]:
                continue
            triggered += sum(1 for p in row["arms"][assisted]["placements"] if p.get("trigger"))
            disabled_starts = {int(p["start_slot"]) for p in row["arms"][disabled]["placements"]
                               if p.get("start_slot") is not None}
            for ev in row["events"]:
                eligible += 1
                onset = int(ev["onset_ns"])
                lo, hi = onset - 200_000_000, onset + 200_000_000
                for p in row["arms"][assisted]["placements"]:
                    if not p.get("shifted") or p.get("start_slot") is None:
                        continue
                    t = int(p["start_slot"]) * slot_ns
                    if lo <= t <= hi and int(p["start_slot"]) not in disabled_starts:
                        changed += 1
                        break
        out[f"{assisted}_vs_{disabled}"] = {
            "eligible_events": eligible,
            "events_with_a_different_reserved_look": changed,
            "triggered_placements": triggered,
        }
    return out


def _event_row(world_row, arm, index, event, packed) -> dict:
    onset = int(event["onset_ns"])
    deadline = onset + 200_000_000
    alarms = [a for a in packed["alarms_ns"] if onset <= a <= deadline]
    kind = "timely" if alarms else "missed_or_late"
    late = [a for a in packed["alarms_ns"] if deadline < a <= onset + 1_000_000_000]
    if not alarms and late:
        kind = "late"
    return {"seed": world_row["seed"], "arm": arm, "event_index": index,
            "onset_ns": onset, "class": kind,
            "alarm_ns": alarms[0] if alarms else (late[0] if late else None)}


def _bootstrap(worlds: list[dict], left: str, right: str, n: int = 10000) -> dict:
    rng = np.random.default_rng(12345)
    idx = np.arange(len(worlds))
    point = _diff(worlds, idx, left, right)
    boots = []
    empty = 0
    for _ in range(n):
        draw = rng.choice(idx, size=len(idx), replace=True)
        value = _diff(worlds, draw, left, right)
        if value is None:
            empty += 1
        else:
            boots.append(value)
    arr = np.asarray(boots) if boots else np.array([np.nan])
    return {
        "contrast": f"{left}-{right}",
        "event_weighted_failure_difference": point,
        "bootstrap_mean": None if not boots else float(np.mean(arr)),
        "ci95": [None, None] if not boots else [float(np.quantile(arr, 0.025)),
                                                float(np.quantile(arr, 0.975))],
        "n_boot": int(len(boots)),
        "empty_resamples": int(empty),
        "unit": "failure probability, event-weighted",
    }


def _diff(worlds, idx, left, right) -> float | None:
    el = tl = er = tr = 0
    for i in idx:
        w = worlds[int(i)]
        el += w[f"{left}_eligible"]
        tl += w[f"{left}_timely"]
        er += w[f"{right}_eligible"]
        tr += w[f"{right}_timely"]
    if el == 0 and er == 0:
        return None
    # Both arms see the same events, so the denominators match. Keep them
    # separate in case a future mask excludes an arm.
    pl = 1.0 - tl / el if el else np.nan
    pr = 1.0 - tr / er if er else np.nan
    return float(pl - pr)


def _interaction(worlds: list[dict]) -> dict:
    ba = _diff(worlds, range(len(worlds)), "B", "A")
    dc = _diff(worlds, range(len(worlds)), "D", "C")
    return {"D_minus_C": dc, "B_minus_A": ba,
            "interaction": None if ba is None or dc is None else float(dc - ba)}


def write_tables(evidence: Path, rows: list[dict], summary: dict) -> None:
    import csv
    with (evidence / "per_world.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(summary["worlds"][0].keys()) if summary["worlds"] else ["seed"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary["worlds"])
    with (evidence / "per_event.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["seed", "arm", "event_index", "onset_ns", "class", "alarm_ns"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary["events"])
    with (evidence / "arm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["arm", "eligible", "timely", "late", "missed", "p_fail", "false_alarms",
                  "idle_s", "fa_per_min", "fa_upper95_per_min", "granted_mean", "used_mean",
                  "invalid", "scored"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for arm, row in summary["arms"].items():
            w.writerow({"arm": arm, **{k: row.get(k) for k in fields if k != "arm"}})


def write_figures(evidence: Path, summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["A", "B", "C", "D"]
    labels = ["A uniform off", "B uniform on", "C endpoint off", "D endpoint on"]
    fail = [summary["arms"][a]["p_fail"] if summary["arms"].get(a) else np.nan for a in arms]
    cost = [100.0 * (summary["arms"][a]["used_mean"] or np.nan) for a in arms]
    fig, ax = plt.subplots(figsize=(6.2, 4.2), layout="constrained")
    ax.scatter(cost, [100 * f if f is not None else np.nan for f in fail], s=40, c="#0072B2")
    for x, y, lab in zip(cost, fail, labels):
        if y is None:
            continue
        ax.annotate(lab, (x, 100 * y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Realized sensing cost (% of slots)")
    ax.set_ylabel("Deadline failure (%)")
    ax.set_title("Development comparison, echo SNR 10 dB")
    fig.savefig(evidence / "cost_vs_deadline_failure.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    detect = [summary["arms"][a]["timely"] if summary["arms"].get(a) else 0 for a in arms]
    eligible = [summary["arms"][a]["eligible"] if summary["arms"].get(a) else 0 for a in arms]
    ax.bar(labels, [t / e if e else 0 for t, e in zip(detect, eligible)], color="#009E73")
    ax.set_ylabel("Timely detections / eligible events")
    ax.set_ylim(0, 1)
    ax.set_title("Sampling geometry at a common GLRT threshold")
    fig.savefig(evidence / "sampling_geometry.pdf")
    plt.close(fig)


def write_snippets(evidence: Path, summary: dict) -> None:
    arms = summary["arms"]
    def line(arm):
        row = arms.get(arm, {})
        return (f"{arm}: timely {row.get('timely')}/{row.get('eligible')}, "
                f"failure {row.get('p_fail')}, "
                f"false alarms {row.get('false_alarms')} "
                f"({row.get('fa_per_min')} per idle minute, "
                f"upper {row.get('fa_upper95_per_min')}).")
    text = "\n".join(line(a) for a in ("A", "B", "C", "D", "S"))
    (evidence / "RESULTS_SNIPPET.txt").write_text(text + "\n", encoding="utf-8")
    paired = summary.get("paired", {})
    (evidence / "METHODS.tex").write_text(
        "\\section{Methods}\n\n"
        "The development comparison uses one clutter-cancelling GLRT and two feasible "
        "acquisition geometries. Arms A and C ignore the communication forecast and "
        "start a look on the maximum-gap fallback. Arms B and D may reserve the same "
        "geometry to finish at the configured forecast horizon when the forecast "
        "crosses the existing threshold. A sham arm applies that reservation to a "
        "forecast delayed by two seconds. Thresholds were fit on calibration worlds "
        "so that each geometry's false-alarm rate was at most one per idle minute, "
        "then frozen. Evaluation worlds were not used to choose the threshold, the "
        "aperture, or the sample count. The result is synthetic and development-only.\n",
        encoding="utf-8")
    (evidence / "RESULTS.tex").write_text(
        "\\section{Results}\n\n"
        "Counts below are the development evaluation, not a confirmatory result.\n\n"
        + text + "\n\n"
        f"Uniform communication contrast B minus A: {paired.get('B_minus_A')}.\n\n"
        f"Endpoint communication contrast D minus C: {paired.get('D_minus_C')}.\n\n"
        f"Interaction: {summary.get('interaction')}.\n",
        encoding="utf-8")
    (evidence / "LIMITATIONS.tex").write_text(
        "\\section{Limitations}\n\n"
        "The cohort is a development sample. It is not the confirmatory holdout and "
        "it does not authorize a reliability claim at 99 percent. The false-alarm "
        "upper bound treats alarms as Poisson; world clustering is reported separately "
        "when the bound and the paired bootstrap disagree. The eight-sample endpoint "
        "cluster examined after the detector audit remains infeasible under the token "
        "bucket and was not used. Container ray tracing and measured IQ are independent "
        "of these synthetic counts.\n",
        encoding="utf-8")


def reconcile_negative_value(root: Path) -> dict[str, Any]:
    import csv
    path = Path(root) / "evidence/recovery-20261212/negative_value_events.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    def fail(col):
        return sum(1 for r in rows if r[col] in ("missed", "late"))
    fused = fail("fused_class")
    disabled = fail("nocomms_class")
    n = len(rows)
    observed = (fused - disabled) / n
    reported = json.loads((Path(root) / "evidence/recovery-20261212/negative_value_analysis.json").read_text())
    stored = float(reported["fused_vs_nocomms"][0])
    causes: dict[str, int] = {}
    for r in rows:
        if r["negative"] == "True":
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    out = {
        "rows": n,
        "fused_failures": fused,
        "disabled_failures": disabled,
        "observed_difference": observed,
        "reported_first_number": stored,
        "absolute_gap": abs(observed - stored),
        "negative_causes": causes,
        "interpretation": (
            "The CSV difference (53-style failure counts over event rows) is the "
            "observed point estimate. The stored first number is the bootstrap mean "
            "of the world-clustered resample, which is why it is not equal to "
            "(failures_fused - failures_disabled) / n_events."
            if abs(observed - stored) > 1e-6 else
            "The stored number matches the observed event-weighted difference."
        ),
    }
    # Check the bootstrap-mean claim directly.
    by_world: dict[str, list] = {}
    for r in rows:
        by_world.setdefault(r["seed"], []).append(r)
    worlds = list(by_world.values())
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(4000):
        draw = rng.choice(len(worlds), size=len(worlds), replace=True)
        f = d = n_ev = 0
        for i in draw:
            for r in worlds[i]:
                n_ev += 1
                f += int(r["fused_class"] in ("missed", "late"))
                d += int(r["nocomms_class"] in ("missed", "late"))
        if n_ev:
            diffs.append((f - d) / n_ev)
    out["recomputed_bootstrap_mean_4000"] = float(np.mean(diffs))
    out["recomputed_bootstrap_close_to_stored"] = abs(float(np.mean(diffs)) - stored) < 0.01
    _write(Path(root) / EVIDENCE_REL / "negative_value_reconciliation.json", out)
    return out
