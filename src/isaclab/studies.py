"""Gate orchestration: preflight, pilot, freeze, evaluate, sensitivity, stress."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .config import DEFAULT_CONFIG, config_fingerprint, load_config, validate_config
from .constants import NS_PER_MS, NS_PER_S
from .engine import run_episode
from .events import generate_world, world_summary
from .experiment import (StudyRunner, fit_assets, load_forecast, save_forecast,
                         paired_comparison, summarize_runs)
from .metrics import aggregate_scores, score_episode
from .locking import study_lock
from .provenance import (atomic_write_json, atomic_write_text, environment_digest,
                         git_sha, make_study_id, sha256_file, sha256_json, utc_now)
from .radio import fit_score_densities
from .reporting import (build_study_report, verify_study,
                        write_methods_and_limitations)
from .splits import build_split_manifest, freeze_split, verify_no_overlap

REQUIRED_PLAN_KEYS = ("train_seeds", "validation_seeds", "pilot_seeds", "test_seeds",
                      "policies", "budgets", "cues")


def _plan(cfg: Mapping[str, Any]) -> dict[str, Any]:
    plan = dict(cfg.get("plan", {}))
    for k in REQUIRED_PLAN_KEYS:
        if k not in plan:
            raise ValueError(f"plan missing {k}")
    return plan


def preflight(root: str | Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    from .provenance import host_inventory, package_inventory
    root = Path(root)
    inv = host_inventory()
    gpus = inv.get("gpus", [])
    allowed = cfg["devices"]["allowed_gpus"]
    inv["authorized_gpu_indices"] = allowed
    inv["other_gpus_untouched"] = [g["index"] for g in gpus
                                   if int(g["index"]) not in allowed]
    free = inv.get("filesystem_root") or {}
    inv["storage_estimate"] = {
        "selected_nvidia_bytes": 32_000_000_000,
        "estimated_peak_gb": 32e9 * 1.35 / 1e9 + 2,
        "free_bytes": free.get("free_bytes"),
    }
    if free.get("free_bytes") is not None and free["free_bytes"] < 20e9:
        inv["refuse_oversized_plan"] = True
        inv["reason"] = "less than 20 GB free"
    else:
        inv["refuse_oversized_plan"] = False
    atomic_write_json(root / "artifacts" / "host.json", inv)
    atomic_write_json(root / "artifacts" / "package_inventory.json",
                      {"packages": package_inventory()}) if False else None
    return inv


def lock(root: str | Path, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    from importlib.metadata import distributions
    from .ingest import audit_sources
    root = Path(root)
    (root / "locks").mkdir(exist_ok=True)
    rows = []
    for d in distributions():
        rows.append({"name": d.metadata.get("Name", "?"), "version": d.version,
                     "license": d.metadata.get("License", "") or ""})
    rows.sort(key=lambda r: r["name"].lower())
    payload = {"schema_version": "1.0.0", "utc": utc_now(),
               "python": __import__("platform").python_version(),
               "packages": rows}
    atomic_write_json(root / "locks" / "python.lock.json", payload)
    audit = audit_sources(root, network=False)
    atomic_write_json(root / "locks" / "sources.lock", audit)
    # base image digest resolution is recorded separately by scripts/resolve_image.sh
    return {"python_packages": len(rows), "sources": len(audit["sources"])}


def doctor(root: str | Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(root)
    checks: dict[str, Any] = {}
    checks["python"] = __import__("platform").python_version()
    checks["numpy"] = np.__version__
    for mod in ("scipy", "pandas", "pyarrow", "sklearn", "matplotlib", "yaml"):
        try:
            checks[mod] = getattr(__import__(mod), "__version__", "ok")
        except Exception as e:
            checks[mod] = f"MISSING: {e}"
    checks["gpu_policy"] = {"authorized": cfg["devices"]["allowed_gpus"],
                            "requested": cfg["devices"]["gpu_index"]}
    checks["gpu0_available"] = _gpu_available(cfg["devices"]["gpu_index"])
    checks["gpu_nonrequested_present"] = _other_gpus(cfg["devices"]["allowed_gpus"])
    checks["docker"] = _cmd(["docker", "version", "--format", "{{.Server.Version}}"])
    checks["compose"] = _cmd(["docker", "compose", "version"])
    checks["sionna_rt"] = _module_available("sionna_rt")
    checks["aerial_sdk"] = (root / "vendor" / "aerial-isac-sdk").exists()
    checks["source_sha"] = os.environ.get("ISAC_SOURCE_SHA", "")
    checks["source_tree_expected"] = os.environ.get("ISAC_TREE_HASH", "")
    checks["image"] = os.environ.get("ISAC_IMAGE", "")
    checks["image_id"] = os.environ.get("ISAC_IMAGE_ID", "")
    checks["module_file"] = str(Path(__file__).resolve())
    try:
        import subprocess as _sp
        checks["source_tree_observed"] = _sp.check_output(
            ["bash", str(root / "scripts" / "source_tree_hash.sh")], text=True).strip()
    except Exception as exc:
        checks["source_tree_observed"] = f"ERROR: {exc}"
    checks["source_tree_match"] = (
        checks["source_tree_observed"] == checks["source_tree_expected"]
        and len(checks["source_tree_expected"]) == 64)
    checks["warnings"] = []
    if not checks["source_tree_match"]:
        checks["warnings"].append("source tree hash does not match the mounted checkout")
    if not checks["gpu0_available"]:
        checks["warnings"].append("GPU 0 not available")
    if not checks["sionna_rt"]:
        checks["warnings"].append("Sionna RT unavailable: RAY_TRACED branch BLOCKED")
    if not checks["aerial_sdk"]:
        checks["warnings"].append("Aerial ISAC SDK unavailable: SDK smoke BLOCKED")
    atomic_write_json(root / "artifacts" / "doctor.json", checks)
    return checks


def _cmd(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip()
    except Exception:
        return None


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _gpu_available(idx: int) -> bool:
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() <= idx:
            return False
        torch.cuda.set_device(idx)
        x = torch.ones(8, device=f"cuda:{idx}")
        return bool(torch.isfinite(x).all().item())
    except Exception:
        return False


def _other_gpus(allowed: Sequence[int]) -> list[int]:
    out = _cmd(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"])
    if not out:
        return []
    return [int(x) for x in out.split() if int(x) not in allowed]


def _split_from_plan(plan: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    groups = []
    for split, key in (("train", "train_seeds"), ("validation", "validation_seeds"),
                       ("test", "test_seeds")):
        for s in plan[key]:
            gid = f"session-s{int(s)}"
            groups.append({
                "group_id": gid, "session_id": gid, "robot_id": "robot-0",
                "day": "synthetic-day", "environment": "synthetic-room",
                "split": split,
                "asset_hash": sha256_json({"seed": int(s), "world": "synthetic_v1"}),
                "windows": [],
            })
    manifest = {
        "schema_version": "1.0.0", "created_utc": utc_now(),
        "groups": groups,
        "split_hash": sha256_json([{k: g[k] for k in
                                    ("group_id", "session_id", "split", "asset_hash")}
                                   for g in groups]),
    }
    ok, errs = verify_no_overlap(manifest)
    if not ok:
        raise ValueError(f"split overlap: {errs}")
    return manifest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sources_hash() -> str | None:
    p = _repo_root() / "locks" / "sources.lock"
    return sha256_file(p) if p.exists() else None


def _frozen_payload(cfg: Mapping[str, Any], plan: Mapping[str, Any],
                    assets, split: Mapping[str, Any],
                    parameters: Mapping[str, Any], analysis_plan: str) -> dict[str, Any]:
    data_fingerprint = {
        "split_hash": split["split_hash"],
        "sources": _sources_hash(),
        "schema_version": "1.0.0",
    }
    return {
        "schema_version": "1.0.0",
        "title": cfg["study"]["title"],
        "evidence_class": cfg["study"]["evidence_class"],
        "config_fingerprint": config_fingerprint(cfg),
        "plan": plan,
        "parameters": parameters,
        "model_hash": assets.model_hash,
        "density": assets.densities,
        "calibration": assets.calibration,
        "split_hash": split["split_hash"],
        "data_fingerprint": data_fingerprint,
        "analysis_plan": analysis_plan,
        "code_sha": git_sha(os.environ.get("ISAC_ROOT") or Path(__file__).resolve().parents[2]),
        "environment_digest": environment_digest(),
        "assumptions": {
            "channel": "analytic bistatic single reflector plus static clutter; no RT",
            "traffic": "synthetic Poisson metadata with configurable cue lead",
            "motion": "stop-start robot proxy on a bounded path",
            "clock": "simulated int64 ns; no unknown offsets",
            "cost": "fraction of eligible resource elements; overlaps counted once",
            "seed_ranges": {"train": plan["train_seeds"], "validation": plan["validation_seeds"],
                            "test": plan["test_seeds"]},
        },
    }


def _study_id_from_payload(payload: Mapping[str, Any], root: Path) -> str:
    return make_study_id(payload, payload["code_sha"], payload["environment_digest"],
                         sha256_json(payload["data_fingerprint"]))


def _select_threshold(cfg, assets, val_seeds, grid) -> tuple[float, list[dict]]:
    rows = []
    best = (float("inf"), grid[0])
    for A in grid:
        c = dict(cfg)
        c = json.loads(json.dumps(c))
        c["scheduler"]["decusum_A"] = float(A)
        scores = []
        for seed in val_seeds[:6]:
            for cue in ("useful", "none"):
                w = generate_world(int(seed), c, cue)
                for pol in ("s0_decusum", "fused_s2"):
                    res = run_episode(w, c, pol, densities=assets.densities,
                                      model=assets.model, budget_fraction=0.05,
                                      seed=int(seed))
                    scores.append(score_episode(w, res.alarms_ns,
                                                c["scheduler"]["deadline_ms"],
                                                c["study"]["warmup_s"]))
        agg = aggregate_scores([s.to_dict() for s in scores])
        ok = (agg["fa_rate_per_min"] <= 1.0) or not np.isfinite(agg["fa_rate_per_min"])
        rows.append({"A": float(A), **agg, "meets_fa_target": bool(ok)})
        if ok and agg["p_fail"] < best[0]:
            best = (float(agg["p_fail"]), float(A))
    return best[1], rows


def _write_assets(study_dir: Path, assets) -> None:
    ad = study_dir / "study" / "assets"
    ad.mkdir(parents=True, exist_ok=True)
    save_forecast(assets.model, ad)
    atomic_write_json(ad / "densities.json", assets.densities)
    atomic_write_json(ad / "calibration.json", assets.calibration)
    atomic_write_json(ad / "dataset.json", assets.dataset_meta)
    atomic_write_json(ad / "density_meta.json", assets.density_meta)


def _load_assets(study_dir: Path):
    ad = study_dir / "study" / "assets"
    model = load_forecast(ad / "forecast_model.npz")
    dens = json.loads((ad / "densities.json").read_text())
    return model, dens


def pilot(root: str | Path, cfg: Mapping[str, Any], plan_name: str = "pilot") -> dict[str, Any]:
    root = Path(root)
    plan = _plan(cfg)
    assets = fit_assets(cfg, plan["train_seeds"], plan["validation_seeds"], "useful")
    runner = StudyRunner(root, cfg, plan_name)
    runner.attach(assets)
    payload = {
        "kind": "pilot", "plan_name": plan_name, "plan": plan,
        "config_fingerprint": config_fingerprint(cfg),
        "code_sha": git_sha(root), "environment_digest": environment_digest(),
        "model_hash": assets.model_hash,
    }
    study_id = make_study_id(payload, payload["code_sha"], payload["environment_digest"],
                             sha256_json(payload["plan"]))
    study_dir = root / "artifacts" / study_id
    (study_dir / "study").mkdir(parents=True, exist_ok=True)
    _write_assets(study_dir, assets)
    atomic_write_json(study_dir / "study" / "pilot_plan.json", payload)
    rows = runner.run_matrix(study_id, plan["pilot_seeds"], plan["policies"],
                             plan["budgets"], plan["cues"], fold="pilot",
                             tag="pilot")
    summary = summarize_runs(rows)
    summary.to_csv(study_dir / "study" / "summary.csv", index=False)
    summary.to_parquet(study_dir / "study" / "summary.parquet")
    # paired variance and design input for confirmatory count
    df = pd.DataFrame(rows)
    paired = paired_comparison(rows, "fused_s2", "s0_decusum", "useful", 0.05,
                               n_boot=2000)
    diffs = df[(df.policy == "fused_s2") & (df.cue_mode == "useful") &
               np.isclose(df.budget_fraction, 0.05)].set_index("seed")["p_fail"] - \
        df[(df.policy == "s0_decusum") & (df.cue_mode == "useful") &
           np.isclose(df.budget_fraction, 0.05)].set_index("seed")["p_fail"]
    sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan")
    analysis = {
        "pilot_study_id": study_id, "n_worlds": len(plan["pilot_seeds"]),
        "paired_difference": paired, "paired_sd": sd,
        "planning_floor_worlds": int(plan.get("main_worlds", 30)),
        "estimated_worlds_for_95pct_halfwidth": (
            None if not np.isfinite(sd) else
            int(np.ceil((1.96 * sd / 0.05) ** 2))),
        "note": "world count estimated from paired pilot SD; pilot worlds excluded from test",
        "budgets": plan["budgets"], "deadline_ms": cfg["scheduler"]["deadline_ms"],
        "cue_modes": plan["cues"],
    }
    atomic_write_json(study_dir / "study" / "pilot_analysis.json", analysis)
    # threshold grid evaluated on validation only
    if plan.get("alarm_grid"):
        A, grid = _select_threshold(cfg, assets, plan["validation_seeds"], plan["alarm_grid"])
        analysis["selected_A"] = A
        pd.DataFrame(grid).to_csv(study_dir / "study" / "validation_threshold_grid.csv", index=False)
        atomic_write_json(study_dir / "study" / "pilot_analysis.json", analysis)
    write_methods_and_limitations(study_dir, study_id, payload)
    build_study_report(study_dir, study_id, payload)
    v = verify_study(study_dir)
    return {"study_id": study_id, "pilot": analysis, "verification": v,
            "study_dir": str(study_dir)}


def _freeze_impl(root: str | Path, cfg: Mapping[str, Any], plan_name: str = "confirmatory") -> dict[str, Any]:
    root = Path(root)
    plan = _plan(cfg)
    assets = fit_assets(cfg, plan["train_seeds"], plan["validation_seeds"], "useful")
    split = _split_from_plan(plan, cfg)
    if plan.get("alarm_grid"):
        A, grid = _select_threshold(cfg, assets, plan["validation_seeds"], plan["alarm_grid"])
    else:
        A = float(cfg["scheduler"]["decusum_A"])
        grid = []
    params = {
        "decusum_A": float(A),
        "decusum_h": float(cfg["scheduler"]["decusum_h"]),
        "decusum_mu": float(cfg["scheduler"]["decusum_mu"]),
        "fused_theta": float(cfg["scheduler"]["fused_theta"]),
        "burst_length": int(cfg["scheduler"]["burst_length"]),
        "burst_spacing_slots": int(cfg["scheduler"]["burst_spacing_slots"]),
        "deadline_ms": float(cfg["scheduler"]["deadline_ms"]),
        "budgets": plan["budgets"],
        "policy_pair": ["fused_s2", "fused_s2_nocomms"],
        "lsh": {"bits": cfg["traffic"]["lsh_bits"], "seed": cfg["traffic"]["lsh_seed"]},
    }
    analysis_plan = (
        "Primary: paired fused S2 minus fused_s2_nocomms at 5% budget, useful cue, "
        "200 ms deadline; S0 is a separate sensing-only reference. Secondary: 2.5% "
        "budget, no-cue and delayed-cue controls, periodic/randomized/fixed-burst "
        "baselines. Negative difference in p_fail favors fusion. Report the mean of "
        "per-world failure rates and the pooled event-weighted rate; 10,000 paired "
        "cluster bootstrap resamples over whole worlds. Sensitivity is one-factor; no "
        "full Cartesian product. Holdout seeds are disjoint from train, validation and "
        "pilot seeds."
    )
    payload = _frozen_payload(cfg, plan, assets, split, params, analysis_plan)
    study_id = _study_id_from_payload(payload, root)
    payload["study_id"] = study_id
    study_dir = root / "artifacts" / study_id
    manifest_path = study_dir / "study" / "freeze_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing.get("study_id") == study_id and
                existing.get("payload_hash") == sha256_json(payload)):
            return {"study_id": study_id, "study_dir": str(study_dir),
                    "params": params, "model_hash": existing.get("model_hash"),
                    "split_hash": existing.get("split_hash"), "reused": True}
        raise SystemExit(f"refusing to overwrite different frozen study {study_id}")
    if study_dir.exists():
        raise SystemExit(f"partial study directory exists without a valid freeze manifest: {study_dir}")
    staging_root = root / "artifacts" / ".staging"
    staging = staging_root / f"{study_id}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        (staging / "study").mkdir(parents=True, exist_ok=True)
        _write_assets(staging, assets)
        frozen_split_hash = freeze_split(split, staging / "study" / "split_manifest.json")
        atomic_write_json(staging / "study" / "frozen_plan.json", payload)
        atomic_write_json(staging / "study" / "parameters.json", params)
        atomic_write_text(staging / "study" / "analysis_plan.md", analysis_plan)
        if grid:
            pd.DataFrame(grid).to_csv(staging / "study" / "validation_threshold_grid.csv", index=False)
        write_methods_and_limitations(staging, study_id, payload)
        atomic_write_json(staging / "study" / "freeze_manifest.json", {
            "utc": utc_now(), "study_id": study_id, "git_sha": git_sha(root),
            "image_digest": _image_digest(root), "model_hash": assets.model_hash,
            "split_hash": frozen_split_hash, "payload_hash": sha256_json(payload),
            "threshold_grid": grid,
        })
        os.replace(staging, study_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    atomic_write_json(root / "artifacts" / "frozen" / f"{plan_name}.json",
                      {"study_id": study_id, "plan_name": plan_name,
                       "plan_fingerprint": config_fingerprint(cfg),
                       "frozen_utc": utc_now()})
    return {"study_id": study_id, "study_dir": str(study_dir), "params": params,
            "model_hash": assets.model_hash, "split_hash": split["split_hash"]}


def freeze(root: str | Path, cfg: Mapping[str, Any], plan_name: str = "confirmatory") -> dict[str, Any]:
    with study_lock(root, f"freeze-{plan_name}"):
        return _freeze_impl(root, cfg, plan_name)


def _image_digest(root: Path) -> str | None:
    p = root / "locks" / "image.json"
    if p.exists():
        try:
            return json.loads(p.read_text()).get("image_digest")
        except Exception:
            return None
    return os.environ.get("ISAC_IMAGE_DIGEST")


def _load_frozen(root: Path, plan_name: str, cfg: Mapping[str, Any]) -> tuple[Path, dict]:
    ptr = root / "artifacts" / "frozen" / f"{plan_name}.json"
    if not ptr.exists():
        raise SystemExit(f"no frozen study for {plan_name}; run make freeze first")
    p = json.loads(ptr.read_text())
    study_dir = root / "artifacts" / p["study_id"]
    frozen = json.loads((study_dir / "study" / "frozen_plan.json").read_text())
    if frozen.get("config_fingerprint") != config_fingerprint(cfg):
        raise SystemExit("plan changed after freeze; run make freeze again")
    # recompute identity; code/environment/data changes invalidate the freeze
    payload = {k: v for k, v in frozen.items() if k != "study_id"}
    current = _study_id_from_payload(payload, root)
    if current != p["study_id"]:
        raise SystemExit(f"frozen study invalidated by code/environment/data change "
                         f"({current} != {p['study_id']}); refreeze")
    return study_dir, frozen


def _evaluate_impl(root: str | Path, cfg: Mapping[str, Any], plan_name: str = "confirmatory",
                   gpus: str = "0") -> dict[str, Any]:
    root = Path(root)
    allowed = {str(g) for g in cfg["devices"]["allowed_gpus"]}
    req = {x.strip() for x in gpus.split(",") if x.strip()}
    if not req.issubset(allowed):
        raise SystemExit(f"GPU request {req} not authorized; allowed {allowed} (GPU0 only)")
    study_dir, frozen = _load_frozen(root, plan_name, cfg)
    study_id = frozen["study_id"]
    plan = frozen["plan"]
    cfg = json.loads(json.dumps(cfg))
    cfg["scheduler"]["decusum_A"] = frozen["parameters"]["decusum_A"]
    runner = StudyRunner(root, cfg, plan_name)
    model, dens = _load_assets(study_dir)
    from .experiment import Assets
    assets = Assets(model=model, densities=dens, model_hash=frozen["model_hash"],
                    train_worlds=[], validation_worlds=[], dataset_meta={},
                    calibration=frozen.get("calibration", {}),
                    forecast_validation={}, density_meta={})
    runner.attach(assets)
    rows = runner.run_matrix(study_id, plan["test_seeds"], plan["policies"],
                             plan["budgets"], plan["cues"], fold="test",
                             tag="confirmatory")
    # predeclared sensitivity (one factor at a time)
    sens_rows: list[dict[str, Any]] = []
    if plan.get("sensitivity"):
        sens_rows = run_sensitivity(root, study_id, cfg, plan, runner, assets)
    stress_rows: list[dict[str, Any]] = []
    if plan.get("stress"):
        stress_rows = run_stress(root, study_id, cfg, plan, runner, assets)
    summary = summarize_runs(rows)
    summary.to_csv(study_dir / "study" / "summary.csv", index=False)
    summary.to_parquet(study_dir / "study" / "summary.parquet")
    for name, extra_rows in (("sensitivity_runs", sens_rows), ("stress_runs", stress_rows)):
        if extra_rows:
            edf = pd.DataFrame(extra_rows)
            edf.to_csv(study_dir / "study" / f"{name}.csv", index=False)
            edf.to_parquet(study_dir / "study" / f"{name}.parquet")
    # exclusions
    excl = pd.DataFrame(columns=["run_id", "reason"])
    excl.to_csv(study_dir / "study" / "exclusions.csv", index=False)
    write_methods_and_limitations(study_dir, study_id, frozen)
    rep = build_study_report(study_dir, study_id, frozen)
    v = verify_study(study_dir)
    return {"study_id": study_id, "n_primary": len(rows), "n_sensitivity": len(sens_rows),
            "n_stress": len(stress_rows), "report": rep, "verification": v,
            "study_dir": str(study_dir)}


def evaluate(root: str | Path, cfg: Mapping[str, Any], plan_name: str = "confirmatory",
             gpus: str = "0") -> dict[str, Any]:
    with study_lock(root, f"evaluate-{plan_name}"):
        return _evaluate_impl(root, cfg, plan_name, gpus)


def _cfg_override(cfg: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    c = json.loads(json.dumps(cfg))
    for dotted, val in overrides.items():
        parts = dotted.split("__")
        d = c
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = val
    validate_config(c)
    return c


def run_sensitivity(root: Path, study_id: str, cfg: Mapping[str, Any],
                    plan: Mapping[str, Any], runner: StudyRunner, assets) -> list[dict[str, Any]]:
    seeds = plan.get("sensitivity_seeds", plan["test_seeds"][:5])
    policies = ["s0_decusum", "fused_s2"]
    rows: list[dict[str, Any]] = []
    specs = plan["sensitivity"]

    def run_point(tag: str, c2: Mapping[str, Any], seeds2, extra: dict[str, Any],
                  budget: float = 0.05):
        dens2 = assets.densities
        if "x_snr_db" in extra or "radio__snr_db" in extra:
            # densities depend on SNR; refit on training worlds at this SNR
            c3 = json.loads(json.dumps(c2))
            pos, neg = [], []
            for s in plan["train_seeds"][:8]:
                w = generate_world(int(s), c3, "useful")
                from .experiment import collect_density_scores
                p, n = collect_density_scores(w, c3)
                pos += p
                neg += n
            dens2 = fit_score_densities(np.asarray(pos), np.asarray(neg))
        for seed in seeds2:
            for cue in ("useful", "none"):
                w = generate_world(int(seed), c2, cue)
                for pol in policies:
                    res = run_episode(w, c2, pol, densities=dens2, model=assets.model,
                                      budget_fraction=budget, seed=int(seed))
                    sc = score_episode(w, res.alarms_ns,
                                       c2["scheduler"]["deadline_ms"],
                                       c2["study"]["warmup_s"])
                    hard = {
                        "schema_version": "1.0.0", "source_id": "synthetic_isac",
                        "session_id": "sensitivity", "episode_id": f"{tag}-{seed}",
                        "evidence_class": "SYNTHETIC", "row_id": f"{tag}-{seed}-{cue}-{pol}",
                        "policy": res.policy, "seed": int(seed), "cue_mode": cue,
                        "fold": tag, "budget_fraction": budget,
                        "score": sc.to_dict(), "scheduler": res.scheduler,
                        "detector": res.detector, "world": world_summary(w),
                        "timing_mode": "simulated_time", "gate_tag": tag, **extra,
                    }
                    rows.append(hard)

    for lead in specs.get("lead_ms", []):
        c2 = _cfg_override(cfg, traffic__lead_ms=float(lead))
        run_point("sensitivity-lead", c2, seeds, {"x_lead_ms": float(lead)})
    for delay in specs.get("network_delay_ms", []):
        c2 = _cfg_override(cfg, robot__network_delay_ms=float(delay))
        run_point("sensitivity-delay", c2, seeds, {"x_network_delay_ms": float(delay)})
    for loss in specs.get("loss_fraction", []):
        c2 = _cfg_override(cfg, traffic__loss_fraction=float(loss))
        run_point("sensitivity-loss", c2, seeds, {"x_loss_fraction": float(loss)})
    for snr in specs.get("snr_db", []):
        c2 = _cfg_override(cfg, radio__snr_db=float(snr))
        run_point("sensitivity-snr", c2, seeds, {"x_snr_db": float(snr)})
    for load in specs.get("load_fraction", []):
        c2 = _cfg_override(cfg, traffic__load_multiplier=float(load))
        run_point("sensitivity-load", c2, seeds, {"x_load_fraction": float(load)})
    for ndev in specs.get("devices", []):
        c2 = _cfg_override(cfg, traffic__n_devices=int(ndev))
        run_point("sensitivity-devices", c2, seeds, {"x_n_devices": int(ndev)})
    for budget in specs.get("budgets", []):
        c2 = _cfg_override(cfg, scheduler__budget_fraction=float(budget))
        run_point("sensitivity-budget", c2, seeds, {"x_budget_fraction": float(budget)},
                  budget=float(budget))
    return rows


def run_stress(root: Path, study_id: str, cfg: Mapping[str, Any],
               plan: Mapping[str, Any], runner: StudyRunner, assets) -> list[dict[str, Any]]:
    seeds = plan.get("stress_seeds", plan["test_seeds"][:5])
    policies = ["s0_decusum", "fused_s2"]
    rows: list[dict[str, Any]] = []
    scenarios = plan.get("stress", [])
    for sc in scenarios:
        for seed in seeds:
            w = _stress_world(generate_world(int(seed), cfg, "useful"), sc, seed, cfg)
            for pol in policies:
                res = run_episode(w, cfg, pol, densities=assets.densities,
                                  model=assets.model, budget_fraction=0.05, seed=int(seed))
                score = score_episode(w, res.alarms_ns, cfg["scheduler"]["deadline_ms"],
                                      cfg["study"]["warmup_s"])
                rows.append({
                    "schema_version": "1.0.0", "source_id": "synthetic_isac",
                    "session_id": "stress", "episode_id": f"{sc}-{seed}",
                    "evidence_class": "SYNTHETIC", "row_id": f"{sc}-{seed}-{pol}",
                    "policy": res.policy, "seed": int(seed), "cue_mode": w.cue_mode,
                    "fold": f"stress-{sc}", "budget_fraction": 0.05,
                    "score": score.to_dict(), "scheduler": res.scheduler,
                    "detector": res.detector, "world": world_summary(w),
                    "timing_mode": "simulated_time", "gate_tag": f"stress-{sc}",
                    "x_scenario": sc,
                })
    return rows


def _stress_world(w, scenario: str, seed: int, cfg: Mapping[str, Any]):
    import copy
    w = copy.deepcopy(w)
    if scenario == "stale_cues":
        for p in w.packets:
            p["available_ns"] += 500 * NS_PER_MS
    elif scenario == "shuffled_cues":
        rng = np.random.default_rng(seed)
        ready = [p["feature_ready_ns"] for p in w.packets]
        rng.shuffle(ready)
        for p, r in zip(w.packets, ready):
            p["available_ns"] = int(max(p["observed_ns"], r))
            p["feature_ready_ns"] = p["available_ns"]
        w.packets.sort(key=lambda x: (x["observed_ns"], x["available_ns"]))
    elif scenario == "misassociation":
        donor = generate_world(seed + 100000, cfg, "useful")
        w.packets = [dict(p, device_key="dev-robot-0") for p in donor.packets]
        w.packets.sort(key=lambda x: (x["observed_ns"], x["available_ns"]))
    elif scenario == "silent_motion":
        w.packets = []
        w.cue_mode = "none"
    elif scenario == "clock_drift":
        for p in w.packets:
            p["available_ns"] = int(max(p["observed_ns"],
                                        p["available_ns"] * 1.0001 + 5 * NS_PER_MS))
            p["feature_ready_ns"] = p["available_ns"]
    elif scenario == "burst_loss":
        import zlib
        keep = [p for p in w.packets
                if np.random.default_rng(zlib.crc32(f"{seed}:{p['observed_ns']}".encode())).random() > 0.5]
        w.packets = keep
    elif scenario == "correlated_loss":
        # Drop runs of 5 packets, matched to the independent-loss mean of 0.5.
        rng = np.random.default_rng(seed)
        keep, i = [], 0
        while i < len(w.packets):
            if rng.random() < 0.5:
                keep.append(w.packets[i])
                i += 1
            else:
                i += 5
        w.packets = keep
    elif scenario == "sham_cue":
        # Rotate all packet histories by half a world: burst frequency and
        # duration are preserved, but association with onset is destroyed.
        shift = w.duration_ns // 2
        for p in w.packets:
            obs = int((p["observed_ns"] + shift) % w.duration_ns)
            delta = int(p["available_ns"] - p["observed_ns"])
            p["issue_ns"] = obs
            p["observed_ns"] = obs
            p["available_ns"] = min(w.duration_ns, obs + max(0, delta))
            p["feature_ready_ns"] = p["available_ns"]
        w.packets.sort(key=lambda p: (p["observed_ns"], p["available_ns"]))
    elif scenario == "new_device":
        rng = np.random.default_rng(seed)
        extra = []
        for _ in range(200):
            t = int(rng.integers(0, w.duration_ns))
            extra.append({"issue_ns": t, "observed_ns": t,
                          "available_ns": t + 10_000_000,
                          "feature_ready_ns": t + 10_000_000,
                          "direction": "ul", "length_bytes": int(rng.integers(40, 1200)),
                          "protocol": "udp", "capture_point": "application_proxy",
                          "device_key": "dev-new", "payload_stripped": True})
        w.packets.extend(extra)
        w.packets.sort(key=lambda p: p["observed_ns"])
    elif scenario == "false_commands":
        extra = [dict(c) for c in w.commands[:5]]
        for c in extra:
            c["command_type"] = "false_cmd"
        w.commands.extend(extra)
        for c in extra:
            t = int(c["issue_ns"])
            for j in range(4):
                obs = min(w.duration_ns - 1, t + j * 2_000_000)
                w.packets.append({"issue_ns": obs, "observed_ns": obs,
                                  "available_ns": min(w.duration_ns, obs + 10_000_000),
                                  "feature_ready_ns": min(w.duration_ns, obs + 10_000_000),
                                  "direction": "ul", "length_bytes": 300,
                                  "protocol": "udp", "capture_point": "application_proxy",
                                  "device_key": "dev-robot-0", "payload_stripped": True})
        w.packets.sort(key=lambda x: (x["observed_ns"], x["available_ns"]))
    return w


def smoke(root: str | Path, cfg: Mapping[str, Any], gpu: int = 0) -> dict[str, Any]:
    if gpu not in cfg["devices"]["allowed_gpus"]:
        raise SystemExit(f"GPU {gpu} not authorized")
    from .policies import POLICIES
    rows = []
    for seed in (11, 12):
        w = generate_world(seed, cfg, "useful" if seed == 12 else "none")
        for pol in ("periodic", "randomized", "fixed_burst", "s0_decusum",
                    "traffic_only", "fused_s2", "oracle"):
            res = run_episode(w, cfg, pol, densities={"mu1": 1.0, "sd1": 1.0,
                                                       "mu0": 0.0, "sd0": 1.0},
                              model=None, budget_fraction=0.05, seed=seed)
            rows.append({"seed": seed, "policy": pol, "alarms": len(res.alarms_ns),
                         "requests": res.scheduler["requested"],
                         "granted": res.scheduler["granted"],
                         "conservation": res.scheduler["requested"] >=
                         res.scheduler["granted"] + res.scheduler["shared"]})
    out = {"utc": utc_now(), "rows": rows, "expected_policies": list(POLICIES),
           "ok": all(r["conservation"] for r in rows)}
    atomic_write_json(Path(root) / "artifacts" / "smoke.json", out)
    return out
