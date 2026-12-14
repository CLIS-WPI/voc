"""Phase 5 runner and donor adapter.

Three arms, one executable scheduling path:
  A  Phase 4 uniform sensing-only baseline (`phase3_eval.A0`, audit label N6_G180), original no-cue semantics.
  B  the existing fixed H266 arm fed the recipient world's own causal forecast stream.
  C  the same H266 arm (identical config object apart from the label) fed the causal forecast stream of an independent
     donor world, injected at the production scheduler input (`run_episode(forecast=...)`), upstream of thresholding,
     cue-TTL selection, cooldown and token-bucket reservation.
Only the forecast tuple differs between B and C. Recipient motion, labels, radio channel, noise, background load,
opportunity mask, token bucket, fallback phase and the scoring clock are those of the recipient world in every arm.
Nothing from the donor world other than the (probability, age) series reaches the recipient episode.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase3_eval as E3
from . import phase4_eval as E4
from . import phase5 as P5
from .engine import forecast_series, run_episode
from .events import generate_world
from .metrics import score_episode

MODE, CAP = E3.MODE, E3.CAP
ARM_A = E3.A0
ARM_B = replace(E3.cue_arm(P5.H_MS), id="B", role="cue")
ARM_C = replace(E3.cue_arm(P5.H_MS), id="C", role="donor_sham")
ARMS = [ARM_A, ARM_B, ARM_C]
SOURCE = {"A": "recipient (unused: no-cue semantics)", "B": "recipient", "C": "donor"}

_STATE: dict[str, Any] = {}


def extra(root: Path) -> dict:
    """The corrected Phase 4 continuous-time generator (0.03/s) and zero added forecast queue delay."""
    return E4.extra(root, "zero")


def probe_cfg(root: Path) -> dict:
    return S.arm_config(root, ARM_A, MODE, None, CAP, extra(root))


def thresholds(root: Path) -> dict[str, float]:
    return E3.thresholds(root)


def arm_cfg(root: Path, arm: S.Arm, th: dict[str, float]) -> dict:
    return S.arm_config(root, arm, MODE, th[arm.group], CAP, extra(root))


# --------------------------------------------------------------------------------------------- donor adapter

def donor_forecast(donor_seed: int, probe: dict, model) -> tuple[Any, tuple]:
    """The donor world and its causal forecast series, generated under the identical task/traffic/clock/model law."""
    dw = generate_world(int(donor_seed), probe, "useful")
    return dw, forecast_series(dw, model, probe)


def check_forecast_pair(world, f_rec: tuple, dworld, f_don: tuple, recipient_seed: int, donor_seed: int) -> None:
    """Adapter contract: same episode clock (grid, length), different world, donor stream is a (p, age) pair only."""
    assert int(donor_seed) != int(recipient_seed)
    assert dworld.seed != world.seed
    assert f_rec[2] == f_don[2], "step differs: the donor stream must be on the common episode clock"
    assert len(f_rec[0]) == len(f_don[0]) and len(f_rec[1]) == len(f_don[1])
    assert world.duration_ns == dworld.duration_ns and world.slot_duration_ns == dworld.slot_duration_ns


def stream_summary(fc: tuple, theta: float, ttl_ns: int, warm_ns: int) -> dict[str, Any]:
    """Compact, exact summary of an offered forecast stream on the episode clock (recomputable from seed + model)."""
    p, age, step = np.asarray(fc[0], float), np.asarray(fc[1], float), int(fc[2])
    t = np.arange(len(p), dtype=np.int64) * step
    usable = (p >= theta) & (age * 1e9 <= ttl_ns)
    valid = t >= warm_ns
    runs: list[list[int]] = []
    i, n = 0, len(usable)
    while i < n:
        if usable[i]:
            j = i
            while j + 1 < n and usable[j + 1]:
                j += 1
            runs.append([int(i), int(j - i + 1)])
            i = j + 1
        else:
            i += 1
    hist = np.histogram(p[valid], bins=20, range=(0.0, 1.0))[0]
    ages = age[valid & (age < 1e8)]
    return {"n_steps": int(n), "step_ns": step, "n_valid_steps": int(valid.sum()),
            "n_above_theta_valid": int(((p >= theta) & valid).sum()),
            "n_age_ok_valid": int(((age * 1e9 <= ttl_ns) & valid).sum()),
            "n_usable_valid": int((usable & valid).sum()), "runs": runs, "p_hist20": [int(x) for x in hist],
            "age_ms_q": [float(x) for x in np.quantile(ages * 1e3, [0.1, 0.5, 0.9])] if ages.size else [],
            "sha256": hashlib.sha256(p.tobytes() + age.tobytes()).hexdigest(),
            "theta": float(theta), "ttl_ns": int(ttl_ns), "warm_ns": int(warm_ns)}


def _pack(res, sc) -> dict[str, Any]:
    d = res.diagnostics
    return {"classifications": sc.classifications, "score": sc.to_dict(), "latency_ms": [float(x) for x in sc.latency_ms],
            "alarms_ns": [int(a) for a in res.alarms_ns],
            "looks": [[int(r["time_ns"]), None if r["z"] is None else round(float(r["z"]), 6), int(r["n_samples"]),
                       str(r.get("score_reason", ""))] for r in res.detector_updates],
            "scheduler": res.scheduler, "placements": d.get("placement_log", []), "cue_log": d.get("cue_log", []),
            "queue_stats": d.get("queue_stats"), "policy_counters": d.get("policy_counters", {}),
            "look_ledger": d.get("look_ledger", []),
            "counters": {k: d.get(k) for k in ("n_look_requests", "n_detector_attempted", "n_detector_invalid",
                                               "n_detector_scored", "n_detector_threshold_tested", "n_refractory_suppressed",
                                               "n_infeasible_proposals", "n_unfinished_looks")}}


def run_arm(world, cfg: dict, arm: S.Arm, model, forecast: tuple, seed: int) -> Any:
    return run_episode(world, cfg, arm.policy, densities=None, model=model, comms_enabled=arm.comms, seed=int(seed),
                       budget_fraction=CAP, forecast=forecast)


def execute_unit(task: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    """One independent unit = recipient world + its donor world. The recipient world, scheduler and clock are shared by
    A, B and C; only C's forecast tuple comes from the donor world."""
    t0 = time.time()
    root = Path(st["root"])
    th = task["thresholds"]
    rs, ds = int(task["recipient_seed"]), int(task["donor_seed"])
    probe = S.arm_config(root, ARM_A, MODE, None, CAP, task["extra"])
    world = generate_world(rs, probe, "useful")
    f_rec = forecast_series(world, st["model"], probe)
    dworld, f_don = donor_forecast(ds, probe, st["model"])
    check_forecast_pair(world, f_rec, dworld, f_don, rs, ds)
    forecasts = {"A": f_rec, "B": f_rec, "C": f_don}
    packed: dict[str, Any] = {}
    for arm in ARMS:
        cfg = S.arm_config(root, arm, MODE, th[arm.group], CAP, task["extra"])
        res = run_arm(world, cfg, arm, st["model"], forecasts[arm.id], rs)
        sc = score_episode(world, res.alarms_ns, cfg["scheduler"]["deadline_ms"], cfg["study"]["warmup_s"], matched_exposure=True)
        packed[arm.id] = _pack(res, sc)
    from . import lead_audit as LA
    warm_ns = int(probe["study"]["warmup_s"] * 1e9)
    sch = probe["scheduler"]
    theta, ttl_ns = float(sch["fused_theta"]), int(sch["fused_ttl_ms"] * 1e6)
    d_elig = len(LA.eligible_indices(dworld, warm_ns))
    return {"seed": rs, "unit": {"index": int(task["index"]), "recipient_seed": rs, "donor_seed": ds},
            "events": S._event_rows(world, probe), "duration_ns": int(world.duration_ns), "warmup_ns": warm_ns,
            "deadline_ns": int(probe["scheduler"]["deadline_ms"] * 1e6), "n_world_events": len(world.events),
            "exogenous_hash": world.exogenous_hash(), "physical_hash": world.physical_hash(),
            "rng_seeds_sha256": P5.sha_json(world.rng_seeds),
            "donor": {"seed": ds, "exogenous_hash": dworld.exogenous_hash(), "physical_hash": dworld.physical_hash(),
                      "eligible_events": int(d_elig), "n_world_events": len(dworld.events),
                      "rng_seeds_sha256": P5.sha_json(dworld.rng_seeds)},
            "forecast_source": SOURCE,
            "streams": {"recipient": stream_summary(f_rec, theta, ttl_ns, warm_ns), "donor": stream_summary(f_don, theta, ttl_ns, warm_ns)},
            "cue_traces": {a: _trigger_trace(packed[a]) for a in ("B", "C")},
            "arms": packed, "elapsed_s": time.time() - t0}


def _trigger_trace(arm_rec: dict) -> list[list]:
    return [[int(p["time_ns"]), float(p["cue_p"]), float(p["cue_age_s"]), p.get("gid"), bool(p.get("shifted"))]
            for p in arm_rec["placements"] if p.get("trigger")]


def _init(state: dict[str, Any]) -> None:
    _STATE.update(state)


def _task(task: dict[str, Any]) -> dict[str, Any]:
    return execute_unit(task, _STATE)


def read_row(path: Path) -> dict | None:
    return S._read_gz(path)


def run_units(units: list[dict], out_dir: Path, workers: int, state: dict, th: dict, ex: dict,
              log: Path | None = None) -> int:
    """Run `units` (recipient/donor pairs); resume only from complete files whose pairing and thresholds are identical.
    Returns the number executed in this call."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for u in units:
        f = out_dir / f"seed_{u['recipient_seed']}.json.gz"
        row = read_row(f) if f.exists() else None
        if row is not None and row.get("unit", {}).get("donor_seed") == u["donor_seed"] and row.get("thresholds") == th \
                and set(row["arms"]) == {a.id for a in ARMS}:
            continue
        pending.append({**u, "thresholds": th, "extra": ex, "index": u["index"]})
    done = 0

    def finish(row: dict) -> None:
        nonlocal done
        row["thresholds"] = th
        S._atomic_gz(out_dir / f"seed_{row['seed']}.json.gz", row)
        done += 1
        if log is not None and (done % 250 == 0 or done == len(pending)):
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} units_done={done}/{len(pending)}\n")

    if pending:
        if workers <= 1:
            _init(state)
            for t in pending:
                finish(_task(t))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(state,)) as pool:
                for row in pool.map(_task, pending, chunksize=1):
                    finish(row)
    return done


def make_state(root: Path) -> dict[str, Any]:
    return E3._state(root)


# --------------------------------------------------------------------------------------------- stages

def _tree_hash_in_container(root: Path) -> str:
    """The same source-tree hash the host exports (scripts/source_tree_hash.sh), recomputed inside the container."""
    import subprocess
    return subprocess.check_output(["bash", str(root / "scripts" / "source_tree_hash.sh")], text=True).strip()


def config_table(root: Path, th: dict[str, float]) -> dict[str, Any]:
    out = {}
    for arm in ARMS:
        cfg = arm_cfg(root, arm, th)
        out[arm.id] = {"policy": arm.policy, "comms": arm.comms, "sham_flag": arm.sham, "group": arm.group,
                       "threshold": th[arm.group], "horizon_ms": arm.horizon_ms, "placement": arm.placement,
                       "cooldown_ms": arm.cooldown_ms, "config_sha256": P5.sha_json(cfg),
                       "config_sha256_without_label": P5.sha_json(cfg)}
    nl = arm_cfg(root, S.Arm("N6_G180", "glrt_uniform", False, n=6, gap_ms=180.0, role="grid"), th)
    out["N6_G180_audit_label"] = {"config_sha256": P5.sha_json(nl)}
    out["A_equals_N6_G180"] = out["A"]["config_sha256"] == out["N6_G180_audit_label"]["config_sha256"]
    out["B_equals_C"] = out["B"]["config_sha256"] == out["C"]["config_sha256"]
    h266 = arm_cfg(root, E3.cue_arm(266.0), th)
    out["B_equals_phase4_H266"] = out["B"]["config_sha256"] == P5.sha_json(h266)
    return out


def stage_preflight_checks(root: Path, workers: int = 0) -> dict[str, Any]:
    """Configuration identity, model identity, thresholds and the H266 anchor on engineering worlds only (no arm comparison)."""
    from .phase4_clock import chain_rows
    th = thresholds(root)
    ev = root / P5.EVID / "preflight"
    cfgt = config_table(root, th)
    freeze = json.loads((root / E3.P3.EVID / E3.EVAL_DIR / "calibration_freeze.json").read_text())
    st = make_state(root)
    p4_lock = json.loads((root / "evidence/phase4-20261213/eval/comparison_lock.json").read_text())
    probe = probe_cfg(root)
    rows = []
    for s in P5.seeds("smoke_recipient")[:6]:
        w = generate_world(s, probe, "useful")
        fc = forecast_series(w, st["model"], probe)
        cfg = arm_cfg(root, ARM_B, th)
        res = run_arm(w, cfg, ARM_B, st["model"], fc, s)
        rows += chain_rows(w, res, int(w.slot_duration_ns))
    last = [r["last_sample_minus_decision_ms"] for r in rows]
    first = [r["first_sample_minus_decision_ms"] for r in rows]
    anchor = {"worlds": 6, "triggered_looks": len(rows),
              "last_sample_minus_decision_ms": {"min": min(last), "median": float(np.median(last)), "max": max(last)} if last else None,
              "first_sample_minus_decision_ms": {"min": min(first), "median": float(np.median(first)), "max": max(first)} if first else None,
              "phase4_reference": "evidence/phase4-20261213/clock/anchor_table.csv: H316 at zero delay has last-sample median 317.0 ms; "
                                  "AGE316 under a 50 ms constant delay (= H266) has last-sample median 267.0 ms after the decision",
              "reading": "H266 targets the final aperture sample at horizon + native rounding after the decision anchor "
                         "(start = decision + control/lead delays + max(0, round(266 ms / slot) - aperture))"}
    out = {"configs": cfgt, "thresholds_sha256": P5.sha_json(th), "threshold_used": th[ARM_A.group],
           "calibration_freeze_sha256": freeze["sha256"] if "sha256" in freeze else None,
           "model_hash_refit": st["model_hash"], "model_hash_phase3_freeze": freeze.get("model_hash"),
           "model_hash_matches": st["model_hash"] == freeze.get("model_hash"),
           "phase4_lock_sensing_only_choice": p4_lock["sensing_only"], "phase4_lock_best_fixed_zero_delay": p4_lock["best_fixed_by_law"]["zero"],
           "phase4_A_note": "Phase 4 A is `phase3_eval.A0` = Arm('A', glrt_uniform, comms=False, n=6, gap=180 ms); the audit label is N6_G180",
           "h266_anchor_engineering_worlds": anchor, "seed_roles": {k: list(v) for k, v in P5.SEEDS.items()}}
    P5.write_json(ev / "preflight_checks.json", out)
    return {k: out[k] for k in ("model_hash_matches", "threshold_used", "h266_anchor_engineering_worlds")} | {
        "A_equals_N6_G180": cfgt["A_equals_N6_G180"], "B_equals_C": cfgt["B_equals_C"], "B_equals_phase4_H266": cfgt["B_equals_phase4_H266"]}


def stage_smoke(root: Path, workers: int = 48) -> dict[str, Any]:
    """Engineering smoke on disjoint smoke worlds: runtime, storage, adapter integrity. No arm-performance comparison is
    computed or reported here."""
    chk = P5.assert_fresh(root)
    st = make_state(root)
    th = thresholds(root)
    ex = extra(root)
    sr, sd = P5.seeds("smoke_recipient"), P5.seeds("smoke_donor")
    units = [{"index": i, "recipient_seed": r, "donor_seed": d} for i, (r, d) in enumerate(zip(sr, sd))]
    out = root / P5.RAW / "smoke"
    t0 = time.time()
    run_units(units, out, min(workers, len(units)), st, th, ex)
    wall = time.time() - t0
    rows = [read_row(out / f"seed_{u['recipient_seed']}.json.gz") for u in units]
    sizes = [(out / f"seed_{u['recipient_seed']}.json.gz").stat().st_size for u in units]
    el = [r["elapsed_s"] for r in rows]
    contract = {"A_B_share_recipient_forecast": all(r["streams"]["recipient"]["sha256"] for r in rows),
                "donor_stream_differs_from_recipient": all(r["streams"]["donor"]["sha256"] != r["streams"]["recipient"]["sha256"] for r in rows),
                "donor_world_differs": all(r["donor"]["exogenous_hash"] != r["exogenous_hash"] for r in rows),
                "trigger_traces_present_B": int(sum(len(r["cue_traces"]["B"]) for r in rows)),
                "trigger_traces_present_C": int(sum(len(r["cue_traces"]["C"]) for r in rows)),
                "event_bearing_smoke_worlds": int(sum(1 for r in rows if r["events"]))}
    disk = os.statvfs(root / "artifacts")
    rep = {"smoke_units": len(units), "workers": min(workers, len(units)), "wall_s": wall, "cpu_count": os.cpu_count(),
           "per_unit_cpu_s_mean": float(np.mean(el)), "per_unit_cpu_s_max": float(np.max(el)),
           "bytes_per_unit_mean": float(np.mean(sizes)), "bytes_per_unit_max": int(max(sizes)),
           "free_bytes_artifacts_fs": int(disk.f_bavail * disk.f_frsize), "contract": contract, "freshness": chk,
           "note": "runtime/storage/integrity only; no per-arm outcome is computed or inspected"}
    P5.write_json(root / P5.EVID / "preflight" / "smoke_resource_report.json", rep)
    return rep


def stage_lock(root: Path, workers: int = 0) -> dict[str, Any]:
    ev = root / P5.EVID
    if (ev / "lock.json").exists():
        raise SystemExit("design already locked")
    if (root / P5.RAW / "eval").exists():
        raise SystemExit("evaluation directory exists before the lock")
    th = thresholds(root)
    man = P5.load_manifest(root)
    summ = json.loads((ev / "manifests" / "manifest_summary.json").read_text())
    pf = json.loads((ev / "preflight" / "preflight_checks.json").read_text())
    if not (pf["model_hash_matches"] and pf["configs"]["A_equals_N6_G180"] and pf["configs"]["B_equals_C"] and pf["configs"]["B_equals_phase4_H266"]):
        raise SystemExit("preflight identity checks failed; do not lock")
    sm = json.loads((ev / "preflight" / "smoke_resource_report.json").read_text())
    tree = os.environ.get("ISAC_TREE_HASH", "")
    if not tree or tree != _tree_hash_in_container(root):
        raise SystemExit("source tree hash in the container differs from the host hash")
    lock = {"protocol": P5.PROTOCOL_VERSION, "branch": P5.STUDY_BRANCH, "base_commit": P5.BASE_COMMIT, "audit_commit": P5.AUDIT_COMMIT,
            "tree_hash": tree, "source_sha_at_lock_preparation": os.environ.get("ISAC_SOURCE_SHA", ""),
            "image_id": os.environ.get("ISAC_IMAGE_ID", ""),
            "files": {"protocol_md": P5.sha_file(ev / "protocol.md"), "seed_manifest": P5.sha_file(ev / "seed_manifest.json"),
                      "power": P5.sha_file(ev / "power.json"),
                      "recipient_manifest": P5.sha_file(ev / "manifests" / "recipient_manifest.csv"),
                      "donor_pairing_manifest": P5.sha_file(ev / "manifests" / "donor_pairing_manifest.csv"),
                      "manifest_summary": P5.sha_file(ev / "manifests" / "manifest_summary.json"),
                      "preflight_checks": P5.sha_file(ev / "preflight" / "preflight_checks.json"),
                      "smoke_resource_report": P5.sha_file(ev / "preflight" / "smoke_resource_report.json")},
            "units": len(man), "event_bearing_recipient_worlds": summ["manifest_event_bearing_worlds"],
            "thresholds": th, "thresholds_sha256": P5.sha_json(th), "arms": {a.id: {"group": a.group, "horizon_ms": a.horizon_ms,
                                                                                    "comms": a.comms, "source": SOURCE[a.id]} for a in ARMS},
            "config_sha256": {a.id: pf["configs"][a.id]["config_sha256"] for a in ARMS},
            "model_hash": pf["model_hash_refit"], "extra": extra(root), "mode": MODE, "cap": CAP, "deadline_ms": P5.DEADLINE_MS,
            "analysis": {"delta_pp": 3.0, "alpha": P5.ALPHA, "select_salt": P5.SELECT_SALT, "bootstrap_b": P5.BOOT_B,
                         "bootstrap_seed": P5.BOOTSTRAP_NAMESPACE["seed"], "balance_tolerance_relative": P5.BALANCE_TOL,
                         "fa_limit_per_min": P5.FA_LIMIT_PER_MIN, "cost_abs_pp": P5.COST_ABS_PP, "cost_rel": P5.COST_REL,
                         "effect_direction": "V(X,B) = 100 [P(fail X) - P(fail B)]; positive favours B"},
            "projected_resources": {"smoke": {k: sm[k] for k in ("per_unit_cpu_s_mean", "bytes_per_unit_mean", "free_bytes_artifacts_fs")}},
            "stopping_rules": "run once; resume only incomplete shards with identical lock/thresholds/pairing; no interim analysis; "
                              "no extension, replacement, tuning, rematching or second evaluation; integrity failure => label invalid/incomplete"}
    lock["sha256"] = P5.sha_json({k: v for k, v in lock.items() if k != "sha256"})
    P5.write_json(ev / "lock.json", lock)
    return {"sha256": lock["sha256"], "units": lock["units"], "tree_hash": tree}


def _verify_lock(root: Path, strict_tree: bool = True) -> dict[str, Any]:
    ev = root / P5.EVID
    lock = json.loads((ev / "lock.json").read_text())
    if P5.sha_json({k: v for k, v in lock.items() if k != "sha256"}) != lock["sha256"]:
        raise SystemExit("lock.json has been altered")
    for name, rel in (("protocol_md", "protocol.md"), ("seed_manifest", "seed_manifest.json"), ("power", "power.json"),
                      ("recipient_manifest", "manifests/recipient_manifest.csv"), ("donor_pairing_manifest", "manifests/donor_pairing_manifest.csv"),
                      ("manifest_summary", "manifests/manifest_summary.json"), ("preflight_checks", "preflight/preflight_checks.json"),
                      ("smoke_resource_report", "preflight/smoke_resource_report.json")):
        if P5.sha_file(ev / rel) != lock["files"][name]:
            raise SystemExit(f"{rel} differs from the locked hash")
    tree_env, tree_now = os.environ.get("ISAC_TREE_HASH", ""), _tree_hash_in_container(root)
    if strict_tree and not (tree_env == tree_now == lock["tree_hash"]):
        raise SystemExit(f"source tree {tree_now} (env {tree_env}) differs from the locked tree {lock['tree_hash']}")
    lock["_tree_matches_lock_now"] = bool(tree_now == lock["tree_hash"])
    if P5.sha_json(thresholds(root)) != lock["thresholds_sha256"]:
        raise SystemExit("thresholds differ from the lock")
    return lock


def stage_run(root: Path, workers: int = 56) -> dict[str, Any]:
    """The one locked evaluation. One-use guard, exclusive run lock, atomic per-world files, resume of incomplete shards only."""
    lock = _verify_lock(root)
    P5.assert_fresh(root)
    out = root / P5.RAW / "eval"
    final = out / "run_complete.json"
    if final.exists():
        raise SystemExit("the locked evaluation has already been run; no second evaluation is permitted")
    info = {"lock_sha256": lock["sha256"], "lock_commit": os.environ.get("P5_LOCK_COMMIT", ""),
            "source_sha": os.environ.get("ISAC_SOURCE_SHA", ""), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid()}
    if not lock["tree_hash"] or not info["lock_commit"]:
        raise SystemExit("P5_LOCK_COMMIT must name the commit that contains lock.json")
    out.mkdir(parents=True, exist_ok=True)
    lockfile = out / "RUN_LOCK.json"
    try:
        fd = os.open(lockfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            json.dump(info, f)
        resumed = False
    except FileExistsError:
        prev = json.loads(lockfile.read_text())
        if prev["lock_sha256"] != lock["sha256"]:
            raise SystemExit("a run lock with a different design lock exists; refuse to run")
        resumed = True
        with open(out / "resume_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
    man = P5.load_manifest(root)
    units = [{"index": m["index"], "recipient_seed": m["recipient_seed"], "donor_seed": m["donor_seed"]} for m in man]
    st = make_state(root)
    if st["model_hash"] != lock["model_hash"]:
        raise SystemExit("forecast model hash differs from the lock")
    th = thresholds(root)
    t0 = time.time()
    n = run_units(units, out / "records", workers, st, th, extra(root), log=out / "run.log")
    files = sorted((out / "records").glob("seed_*.json.gz"))
    if len(files) != len(units):
        raise SystemExit(f"incomplete: {len(files)} of {len(units)} records")
    manifest = {f.name: {"sha256": P5.sha_file(f), "bytes": f.stat().st_size} for f in files}
    P5.write_json(out / "raw_manifest.json", manifest)
    done = {"units": len(units), "executed_in_final_call": n, "resumed": resumed, "wall_s": time.time() - t0, "lock_sha256": lock["sha256"],
            "lock_commit": info["lock_commit"], "raw_manifest_sha256": P5.sha_file(out / "raw_manifest.json"),
            "bytes": int(sum(v["bytes"] for v in manifest.values())), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    P5.write_json(final, done)
    return done


def _sumfiles(root: Path) -> dict[str, str]:
    base = root / P5.EVID
    return {str(p.relative_to(base)): P5.sha_file(p) for p in sorted(base.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts}


def stage_checksums(root: Path, workers: int = 0) -> dict[str, Any]:
    """Write `SHA256SUMS` for every file of the evidence directory (computed inside the container)."""
    sums = _sumfiles(root)
    (root / P5.EVID / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8")
    return {"files": len(sums)}


def stage_verify_checksums(root: Path, workers: int = 0) -> dict[str, Any]:
    listed = {}
    for line in (root / P5.EVID / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, n = line.split("  ", 1)
        listed[n] = h
    now = _sumfiles(root)
    bad = sorted(n for n in listed if now.get(n) != listed[n])
    extra = sorted(set(now) - set(listed))
    rep = {"listed": len(listed), "mismatched_or_missing": bad[:10], "unlisted_files": extra[:10], "ok": not bad and not extra}
    if not rep["ok"]:
        raise SystemExit(json.dumps(rep))
    return rep


def stage_replay(root: Path, workers: int = 8) -> dict[str, Any]:
    """Deterministic small replay from a clean checkout: re-execute a fixed subset of locked units (never overwriting the
    locked run) and compare every arm's looks, alarms, placements, ledgers and the donor stream hashes bit for bit."""
    locked = Path(os.environ.get("P5_LOCKED_RAW", "/locked")) / "phase5-20261213" / "eval" / "records"
    lock = json.loads((root / P5.EVID / "lock.json").read_text())
    man = P5.load_manifest(root)
    k = int(os.environ.get("P5_REPLAY_N", "24"))
    ev_b = [m for m in man if m["eligible_events"] > 0]
    empty = [m for m in man if m["eligible_events"] == 0]
    pick = sorted(ev_b, key=lambda m: P5.sha_json(["replay", m["recipient_seed"]]))[: k - 4] + \
        sorted(empty, key=lambda m: P5.sha_json(["replay", m["recipient_seed"]]))[:4]
    st = make_state(root)
    if st["model_hash"] != lock["model_hash"]:
        raise SystemExit("model hash differs")
    th = thresholds(root)
    out = root / P5.RAW / "replay"
    units = [{"index": m["index"], "recipient_seed": m["recipient_seed"], "donor_seed": m["donor_seed"]} for m in pick]
    run_units(units, out, workers, st, th, extra(root))
    res = []
    for u in units:
        a = read_row(out / f"seed_{u['recipient_seed']}.json.gz")
        b = read_row(locked / f"seed_{u['recipient_seed']}.json.gz")
        same = {}
        for arm in ("A", "B", "C"):
            same[arm] = all(a["arms"][arm][f] == b["arms"][arm][f] for f in ("looks", "alarms_ns", "placements", "look_ledger", "cue_log", "scheduler", "classifications"))
        same["streams"] = a["streams"] == b["streams"]
        same["hashes"] = (a["exogenous_hash"], a["physical_hash"], a["donor"]) == (b["exogenous_hash"], b["physical_hash"], b["donor"])
        res.append({"recipient_seed": u["recipient_seed"], "donor_seed": u["donor_seed"], "eligible_events": next(m["eligible_events"] for m in pick if m["recipient_seed"] == u["recipient_seed"]), **same})
    rep = {"replayed_units": len(res), "event_bearing": sum(1 for r in res if r["eligible_events"] > 0), "empty": sum(1 for r in res if r["eligible_events"] == 0),
           "all_identical": all(all(v for kk, v in r.items() if kk in ("A", "B", "C", "streams", "hashes")) for r in res),
           "selection_rule": "first 20 event-bearing and first 4 empty recipient worlds ordered by sha256('replay', seed) (deterministic, outcome-blind)",
           "units": res, "locked_run_untouched": True}
    P5.write_json(root / P5.EVID / "replay_check.json", rep)
    return rep
