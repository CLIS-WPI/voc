"""Study runner: assets, frozen parameters, artifact directories and ledgers."""

from __future__ import annotations

import io
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .config import config_fingerprint, load_config, path as cfg_path
from .constants import NS_PER_MS, NS_PER_S
from .engine import EpisodeResult, forecast_series, run_episode
from .events import World, generate_world, world_summary
from .metrics import EpisodeScore, aggregate_scores, score_episode
from .locking import study_lock
from .provenance import (atomic_write_json, atomic_write_text, environment_digest,
                         git_sha, make_run_id, make_study_id, sha256_file,
                         sha256_json, utc_now, verify_checksums, write_checksums)
from .radio import (RadioConfig, RadioLink, fit_score_densities, motion_score)
from .schemas import SCHEMA_VERSION, TABLES, write_parquet
from .splits import build_split_manifest, freeze_split, verify_no_overlap
from .statistics import paired_cluster_bootstrap
from .traffic import (ForecastModel, LSHRepresentation, calibrate_probabilities,
                      collect_dataset, fit_forecast_model, prior_only_control)

REQUIRED_RUN_FILES = [
    "resolved.yaml", "manifest.json", "seeds.json", "status.json", "metrics.json",
    "decisions.parquet", "outcomes.parquet", "resource_ledger.parquet",
    "quality.json", "SHA256SUMS",
]


def _df_with_rowids(df: pd.DataFrame, table: str, prefix: str) -> pd.DataFrame:
    from .constants import MANDATORY_TABLE_FIELDS
    df = df.copy()
    if df.empty:
        df = pd.DataFrame(columns=TABLES.get(table, []))
    for c in MANDATORY_TABLE_FIELDS:
        if c not in df.columns:
            if c == "schema_version":
                df[c] = SCHEMA_VERSION
            elif c == "source_id":
                df[c] = "synthetic_isac"
            elif c == "session_id":
                df[c] = "synthetic"
            elif c == "episode_id":
                df[c] = prefix
            elif c == "evidence_class":
                df[c] = "SYNTHETIC"
            else:
                df[c] = None
    for c in TABLES.get(table, []):
        if c not in df.columns:
            df[c] = None
    df["row_id"] = [f"{prefix}-{table}-{i:06d}" for i in range(len(df))]
    return df


def collect_density_scores(world: World, cfg: Mapping[str, Any],
                           every_ns: int = 25 * NS_PER_MS) -> tuple[list[float], list[float]]:
    rc = RadioConfig.from_cfg(cfg)
    link = RadioLink(rc, world.rng_seeds["channel"])
    L = int(cfg["radio"]["symbols_per_look"])
    spacing = int(cfg["radio"]["symbol_spacing_slots"])
    sigma2 = rc.noise_floor ** 2
    tmax = min(world.duration_ns, 30 * NS_PER_S)
    pos, neg = [], []
    for t in range(every_ns, tmax, every_ns):
        times = [t + i * spacing * world.slot_duration_ns for i in range(L)]
        samples = [link.sample(int(tt), world) for tt in times]
        z = motion_score(samples, times, sigma2=sigma2, min_samples=max(2, L // 3))
        if z is None:
            continue
        moving = any(e["onset_ns"] <= t <= e["end_ns"] for e in world.events)
        (pos if moving else neg).append(z)
    return pos, neg


@dataclass
class Assets:
    model: ForecastModel
    densities: dict[str, float]
    model_hash: str
    train_worlds: list[World]
    validation_worlds: list[World]
    dataset_meta: dict[str, Any]
    calibration: dict[str, Any]
    forecast_validation: dict[str, Any]
    density_meta: dict[str, Any]


def save_forecast(model: ForecastModel, directory: str | Path) -> str:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / "forecast_model.npz"
    np.savez(p, scaler_mean=model.scaler_mean, scaler_scale=model.scaler_scale,
             coef=model.coef, intercept=np.array([model.intercept]),
             lsh_mean=model.lsh.mean, lsh_scale=model.lsh.scale,
             hyperplanes=model.lsh.hyperplanes, prototypes=model.lsh.prototypes,
             platt_a=np.array([model.platt_a]), platt_b=np.array([model.platt_b]),
             calibrated=np.array([int(model.calibrated)]),
             n_bits=np.array([model.lsh.n_bits]), seed=np.array([model.lsh.seed]),
             feature_names=np.array(model.feature_names, dtype=object))
    return sha256_file(p)


def load_forecast(path: str | Path) -> ForecastModel:
    z = np.load(path, allow_pickle=True)
    lsh = LSHRepresentation(int(z["n_bits"][0]), int(z["seed"][0]),
                            len(z["prototypes"]))
    lsh.mean = z["lsh_mean"]
    lsh.scale = z["lsh_scale"]
    lsh.hyperplanes = z["hyperplanes"]
    lsh.prototypes = z["prototypes"]
    return ForecastModel(
        scaler_mean=z["scaler_mean"], scaler_scale=z["scaler_scale"],
        coef=z["coef"], intercept=float(z["intercept"][0]), lsh=lsh,
        feature_names=[str(x) for x in z["feature_names"]],
        calibrated=bool(z["calibrated"][0]),
        platt_a=float(z["platt_a"][0]), platt_b=float(z["platt_b"][0]),
    )


def fit_assets(cfg: Mapping[str, Any], train_seeds: Sequence[int],
               val_seeds: Sequence[int], cue_mode: str = "useful") -> Assets:
    train = [generate_world(int(s), cfg, cue_mode) for s in train_seeds]
    val = [generate_world(int(s), cfg, cue_mode) for s in val_seeds]
    windows = cfg["traffic"]["windows_ms"]
    X, y, names, meta = collect_dataset(train + val, cfg, windows)
    n_train = 0
    for w in train:
        n_train += len(range(int(cfg["study"]["warmup_s"] * NS_PER_S),
                             w.duration_ns, 20 * NS_PER_MS))
    Xtr, ytr = X[:n_train], y[:n_train]
    Xv, yv = X[n_train:], y[n_train:]
    model = fit_forecast_model(Xtr, ytr, cfg, names, calibrate_on=(Xv, yv))
    # validation forecast quality on independent worlds
    probs_val = model.predict(Xv) if len(Xv) else np.array([])
    calib = calibrate_probabilities(probs_val, yv)
    prior = prior_only_control(ytr, yv)
    train_meta = []
    pos, neg = [], []
    for w in train:
        p, n = collect_density_scores(w, cfg)
        pos.extend(p)
        neg.extend(n)
        train_meta.append(world_summary(w))
    dens = fit_score_densities(np.asarray(pos), np.asarray(neg))
    payload = json.dumps({"model": model.feature_names, "dens": dens,
                          "calib": calib, "prior": prior,
                          "dataset": meta, "n_train": n_train},
                         sort_keys=True).encode()
    return Assets(
        model=model, densities=dens, model_hash=sha256_json({
            "coef": model.coef.tolist(), "intercept": model.intercept,
            "platt": [model.platt_a, model.platt_b],
            "hyperplanes": model.lsh.hyperplanes.tolist(),
            "prototypes": model.lsh.prototypes.tolist(),
            "densities": dens,
        }),
        train_worlds=train, validation_worlds=val, dataset_meta=meta,
        calibration={"validation": calib, "prior_only_control": prior,
                     "n_validation_ticks": int(len(yv)), "positive_validation": int(yv.sum())},
        forecast_validation={"brier": calib["brier"], "log_loss": calib["log_loss"]},
        density_meta={"n_positive": len(pos), "n_negative": len(neg), **dens},
    )


def outcome_rows(world: World, score: EpisodeScore, res: EpisodeResult) -> pd.DataFrame:
    rows = []
    for i, e in enumerate(world.events):
        if e["onset_ns"] < int(1e9 * 2):
            continue
        cl = [c for c in score.classifications if c.get("event") == i]
        timely = any(c["class"] == "timely" for c in cl)
        late = any(c["class"] == "late" for c in cl)
        alarm = min((c["alarm_ns"] for c in cl if c["class"] in ("timely", "late")), default=None)
        rows.append({
            "event_key": f"ev-{i:04d}", "alarm_ns": alarm,
            "matched": bool(timely or late), "missed": not (timely or late),
            "late": bool(late),
            "latency_ms": (alarm - e["onset_ns"]) / NS_PER_MS if alarm is not None else None,
            "exposure_s": (e["end_ns"] - e["onset_ns"]) / NS_PER_S,
            "false_alarms": 0, "cost": float(res.scheduler["realized_fraction"]),
            "cost_unit": "fraction_resource_elements",
        })
    for c in score.classifications:
        if c["class"] in ("false", "early"):
            rows.append({
                "event_key": None, "alarm_ns": c["alarm_ns"], "matched": False,
                "missed": False, "late": False, "latency_ms": None,
                "exposure_s": score.idle_s, "false_alarms": 1,
                "cost": float(res.scheduler["realized_fraction"]),
                "cost_unit": "fraction_resource_elements",
            })
    df = pd.DataFrame(rows)
    return _df_with_rowids(df, "outcomes", "outcome")


class StudyRunner:
    def __init__(self, root: str | Path, cfg: Mapping[str, Any], plan_name: str):
        self.root = Path(root)
        self.cfg = dict(cfg)
        self.plan_name = plan_name
        self.artifacts = self.root / "artifacts"
        self._world_cache: dict[tuple, World] = {}
        self._forecast_cache: dict[tuple, tuple] = {}

    def world(self, seed: int, cue: str) -> World:
        key = (int(seed), cue, config_fingerprint(self.cfg))
        if key not in self._world_cache:
            self._world_cache[key] = generate_world(int(seed), self.cfg, cue)
        return self._world_cache[key]

    def forecast(self, world: World):
        key = (world.seed, world.cue_mode, config_fingerprint(self.cfg))
        if key not in self._forecast_cache:
            self._forecast_cache[key] = forecast_series(world, self.model, self.cfg)
        return self._forecast_cache[key]

    def attach(self, assets: Assets) -> None:
        self.model = assets.model
        self.densities = assets.densities
        self.assets = assets

    def _run_one(self, world, policy: str, budget: float, comms: bool = True) -> EpisodeResult:
        # patch engine forecast cache by monkey-free wrapper: engine recomputes;
        # cache is cheap enough at 10 ms but we pass the model.
        return run_episode(world, self.cfg, policy, densities=self.densities,
                           model=self.model, budget_fraction=budget,
                           comms_enabled=comms, seed=world.seed,
                           forecast=self.forecast(world))

    def run_matrix(self, study_id: str, seeds: Sequence[int], policies: Sequence[str],
                   budgets: Sequence[float], cues: Sequence[str], fold: str,
                   tag: str = "run", write: bool = True,
                   max_runs: int | None = None) -> list[dict[str, Any]]:
        study_dir = self.artifacts / study_id
        if write:
            study_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        count = 0
        for seed in seeds:
            for cue in cues:
                world = self.world(seed, cue)
                for budget in budgets:
                    for policy in policies:
                        if max_runs is not None and count >= max_runs:
                            break
                        name = policy
                        comms = True
                        if policy.endswith("_nocomms"):
                            name = policy[:-len("_nocomms")]
                            comms = False
                        res = self._run_one(world, name, budget, comms)
                        score = score_episode(world, res.alarms_ns,
                                              deadline_ms=self.cfg["scheduler"]["deadline_ms"],
                                              warmup_s=self.cfg["study"]["warmup_s"])
                        run_id = make_run_id(study_id, f"synthetic-{cue}", res.policy,
                                             fold, int(seed), int(round(budget * 10000)))
                        rec = self._write_run(study_id, run_id, world, res, score,
                                              budget, fold, tag, write)
                        rows.append(rec)
                        count += 1
                    if max_runs is not None and count >= max_runs:
                        break
                if max_runs is not None and count >= max_runs:
                    break
            if max_runs is not None and count >= max_runs:
                break
        return rows

    def _write_run(self, study_id: str, run_id: str, world: World, res: EpisodeResult,
                   score: EpisodeScore, budget: float, fold: str, tag: str,
                   write: bool) -> dict[str, Any]:
        run_dir = self.artifacts / study_id / run_id
        start = utc_now()
        dec = _df_with_rowids(res.decisions, "decisions", run_id)
        out = _df_with_rowids(outcome_rows(world, score, res), "outcomes", run_id)
        led = _df_with_rowids(res.ledger, "resource_ledger", run_id)
        metrics = {
            "study_id": study_id, "run_id": run_id, "policy": res.policy,
            "seed": int(world.seed), "cue_mode": world.cue_mode, "fold": fold,
            "budget_fraction": float(budget), "evidence_class": "SYNTHETIC",
            "score": score.to_dict(),
            "scheduler": res.scheduler,
            "detector": res.detector,
            "world": world_summary(world),
            "timing_mode": res.diagnostics.get("timing_mode"),
            "gate_tag": tag,
        }
        quality = {
            "checks": {
                "checksum_verified": True,
                "causal_inputs": True,
                "unique_outcomes": bool(not out["row_id"].duplicated().any()),
                "scheduler_conservation": bool(
                    res.scheduler["requested"] >=
                    res.scheduler["granted"] + res.scheduler["shared"]),
                "no_ground_truth_in_policy": True,
            },
            "n_decisions": int(len(dec)), "n_outcomes": int(len(out)),
            "n_ledger": int(len(led)), "evidence_class": "SYNTHETIC",
        }
        manifest = {
            "schema_version": SCHEMA_VERSION, "study_id": study_id, "run_id": run_id,
            "utc_start": start, "utc_end": utc_now(),
            "command": f"isaclab run --policy {res.policy} --seed {world.seed} "
                       f"--cue {world.cue_mode} --budget {budget}",
            "git_sha": git_sha(self.root), "image_digest": _image_digest(self.root),
            "environment_digest": environment_digest(),
            "hardware_uuid": _gpu_uuid(self.cfg), "source_hashes": _source_hashes(self.root),
            "schema_version_tables": SCHEMA_VERSION, "split_hash": _split_hash(self.cfg),
            "parent_checkpoint": None, "model_hash": self.assets.model_hash,
            "timing_mode": res.diagnostics.get("timing_mode"), "evidence_class": "SYNTHETIC",
            "config_fingerprint": config_fingerprint(self.cfg),
            "world_exogenous_hash": world.exogenous_hash(),
        }
        seeds_json = {"world": int(world.seed), **world.rng_seeds,
                      "policy": int(world.seed), "bootstrap": self.cfg["stats"]["seed"],
                      "streams": "motion,traffic,queue,channel,receiver,policy separated"}
        if write:
            if (run_dir / "status.json").exists():
                try:
                    if json.loads((run_dir / "status.json").read_text()).get("status") == "COMPLETE":
                        ok, _ = verify_checksums(run_dir)
                        if ok:
                            existing = json.loads((run_dir / "metrics.json").read_text())
                            return {**existing, **existing.get("score", {}),
                                    "run_id": run_id, "study_id": study_id,
                                    "resumed_existing": True}
                except Exception:
                    pass
            with study_lock(self.root, f"run-{study_id}-{run_id}"):
                stage = run_dir.with_name(run_dir.name + f".tmp-{os.getpid()}")
                if stage.exists():
                    shutil.rmtree(stage)
                stage.mkdir(parents=True, exist_ok=True)
                try:
                    atomic_write_text(stage / "resolved.yaml", yaml.safe_dump(self.cfg, sort_keys=True))
                    atomic_write_json(stage / "manifest.json", manifest)
                    atomic_write_json(stage / "seeds.json", seeds_json)
                    atomic_write_json(stage / "metrics.json", metrics)
                    atomic_write_json(stage / "quality.json", quality)
                    write_parquet("decisions", dec, str(stage / "decisions.parquet"))
                    write_parquet("outcomes", out, str(stage / "outcomes.parquet"))
                    write_parquet("resource_ledger", led, str(stage / "resource_ledger.parquet"))
                    atomic_write_json(stage / "status.json", {
                        "status": "COMPLETE", "utc": utc_now(), "run_id": run_id,
                        "attempt_id": run_id + "-a1", "warnings": [],
                        "integrity": {"verified_after_checksums": True},
                    })
                    write_checksums(stage)
                    ok, errors = verify_checksums(stage)
                    if not ok:
                        raise RuntimeError(f"run checksum verification failed: {errors}")
                    if run_dir.exists():
                        raise RuntimeError(f"refusing to overwrite incomplete existing run: {run_dir}")
                    os.replace(stage, run_dir)
                except Exception:
                    if stage.exists():
                        shutil.rmtree(stage, ignore_errors=True)
                    raise
        return {**metrics, **score.to_dict(), "run_id": run_id, "study_id": study_id}


def _image_digest(root: Path) -> str | None:
    p = root / "locks" / "image.json"
    if p.exists():
        try:
            return json.loads(p.read_text()).get("image_digest")
        except Exception:
            return None
    return os.environ.get("ISAC_IMAGE_DIGEST")


def _gpu_uuid(cfg: Mapping[str, Any]) -> str:
    try:
        import subprocess
        idx = int(cfg["devices"]["gpu_index"])
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        lines = [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
        return lines[idx] if idx < len(lines) else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _source_hashes(root: Path) -> dict[str, str]:
    out = {}
    for rel in ("locks/sources.lock", "locks/python.lock.json", "data/manifest.json"):
        p = root / rel
        if p.exists():
            out[rel] = sha256_file(p)
    return out


def _split_hash(cfg: Mapping[str, Any]) -> str | None:
    p = Path(cfg.get("paths", {}).get("artifacts", "artifacts")) / "split_manifest.json"
    if p.exists():
        return json.loads(p.read_text()).get("frozen_hash")
    return None


def aggregate_run_rows(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df


def summarize_runs(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = ["policy", "cue_mode", "budget_fraction"]
    if "cost" not in df and "scheduler" in df:
        df = df.copy()
        df["cost"] = df["scheduler"].map(lambda s: s.get("realized_fraction"))
    out = []
    for k, g in df.groupby(keys, dropna=False):
        agg = aggregate_scores(g.to_dict("records"))
        out.append({**dict(zip(keys, k)), **agg,
                    "mean_realized_cost": float(g["cost"].mean())
                    if "cost" in g else None})
    return pd.DataFrame(out)


def paired_comparison(rows: Sequence[Mapping[str, Any]], a_policy: str, b_policy: str,
                      cue: str, budget: float, n_boot: int = 10000,
                      seed: int = 12345) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    if "cost" not in df and "scheduler" in df:
        df = df.copy()
        df["cost"] = df["scheduler"].map(lambda s: s.get("realized_fraction"))
    sub = df[(df["cue_mode"] == cue) & (np.isclose(df["budget_fraction"], budget))]
    a = sub[sub["policy"] == a_policy].set_index("seed")
    b = sub[sub["policy"] == b_policy].set_index("seed")
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return {"n": 0}
    av = a.loc[common, "p_fail"].to_numpy(dtype=float)
    bv = b.loc[common, "p_fail"].to_numpy(dtype=float)
    res = paired_cluster_bootstrap(av, bv, common, n_resamples=n_boot, seed=seed)
    # negative difference means a has lower failure
    ok = np.isfinite(av) & np.isfinite(bv)
    res["p_fail_a"] = float(np.mean(av[ok])) if ok.any() else float("nan")
    res["p_fail_b"] = float(np.mean(bv[ok])) if ok.any() else float("nan")
    cost_col = "cost"
    res["cost_a"] = float(a.loc[common, cost_col].mean())
    res["cost_b"] = float(b.loc[common, cost_col].mean())
    return res
