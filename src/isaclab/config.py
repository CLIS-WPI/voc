"""Configuration loading, validation and deterministic seeding."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .provenance import canonical_json

DEFAULT_CONFIG: dict[str, Any] = {
    "study": {
        "title": "The Value of Communication Side Information in Adaptive ISAC",
        "evidence_class": "SYNTHETIC",
        "mode": "pilot",
        "duration_s": 40.0,
        "warmup_s": 2.0,
        "simulation_mode": "CONTROLLED_CUE",
    },
    "time": {
        "tick_slots": 4,
        "slot_duration_s": 0.0005,
        "ctrl_delay_slots": 1,
        "lead_slots": 1,
        "proc_delay_slots": 3,
    },
    "robot": {
        "onset_speed_mps": 0.10,
        "onset_sustain_s": 0.100,
        "quiet_speed_mps": 0.03,
        "quiet_pre_s": 0.500,
        "end_quiet_s": 0.300,
        "sample_dt_s": 0.001,
        "speed_max_mps": 1.4,
        "accel_mps2": 2.0,
        "p_event": 0.75,
        "event_min_s": 0.35,
        "event_max_s": 1.2,
        "p_external_motion": 0.15,
        "p_command_without_motion": 0.10,
        "network_delay_ms": 20.0,
        "actuation_delay_ms": 15.0,
        "motion_lag_ms": 35.0,
    },
    "traffic": {
        "cue_mode": "useful",
        "idle_rate_hz": 6.0,
        "active_rate_hz": 60.0,
        "lead_ms": 150.0,
        "delay_ms": 10.0,
        "packet_bytes_idle": [40, 400],
        "packet_bytes_active": [80, 1200],
        "cue_jitter_ms": 25.0,
        "false_cue_rate_hz": 0.02,
        "loss_fraction": 0.0,
        "load_multiplier": 1.0,
        "n_devices": 1,
        "background_hz": 2.0,
        "windows_ms": [25, 100, 500],
        "lsh_bits": 64,
        "lsh_seed": 20261211,
        "lsh_prototypes": 16,
        "forecast_horizon_ms": 200.0,
        "logistic_C": 0.5,
        "max_features": 96,
    },
    "radio": {
        "fc_hz": 3.5e9,
        "bandwidth_hz": 100e6,
        "subcarriers": 64,
        "symbols_per_look": 12,
        "symbol_spacing_slots": 12,
        "snr_db": 10.0,
        "clutter_amplitude": 6.0,
        "target_rcs_m2": 0.35,
        "noise_floor": 1.0,
        "opportunity_busy_prob": 0.20,
        "tx_position_m": [0.0, 0.0, 2.5],
        "rx_position_m": [12.0, 0.0, 2.5],
        "target_start_m": [6.0, 1.0, 1.0],
        "target_end_m": [6.0, 3.5, 1.0],
        "doppler_sign": "-d(path)/dt / lambda",
        "fast_doppler_hz": 8.0,
    },
    "scheduler": {
        "budget_fraction": 0.05,
        "budget_fractions": [0.025, 0.05],
        "bucket_capacity_probes": 1.5,
        "shared_acquisition": True,
        "max_pending": 1,
        "refractory_s": 1.0,
        "deadline_ms": 200.0,
        "fa_target_per_idle_min": 1.0,
        "alarm_threshold": 4.0,
        "decusum_mu": 0.10,
        "decusum_h": 2.0,
        "decusum_A": 4.0,
        "burst_length": 12,
        "burst_spacing_slots": 12,
        "burst_cooldown_ms": 250.0,
        "max_bursts_per_second": 6.0,
        "fused_theta": 0.55,
        "fused_ttl_ms": 500.0,
        "max_gap_ms": 180.0,
    },
    "detector": {
        "kind": "energy_llr",
        "threshold": None,
        "min_samples": 4,
        "samples": 6,
        "aperture_slots": 132,
        "fmax_hz": 40.0,
        "bank_cap": 16,
        "sham": False,
        "sham_shift_ns": 2000000000,
    },
    "stats": {
        "bootstrap_resamples": 10000,
        "confidence": 0.95,
        "seed": 12345,
        "equal_cost_tolerance_pp": 0.1,
    },
    "paths": {
        "artifacts": "artifacts",
        "configs": "configs",
        "data": "data",
    },
    "devices": {
        "gpu_index": 0,
        "allowed_gpus": [0],
    },
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, loaded)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    if cfg["study"]["evidence_class"] not in (
            "SYNTHETIC", "RAY_TRACED", "TRAFFIC_ONLY", "OTA_REPLAY", "HYBRID", "PAIRED_REAL"):
        raise ValueError("invalid evidence_class")
    b = cfg["scheduler"]["budget_fraction"]
    if not 0 < b <= 1:
        raise ValueError("budget_fraction must be in (0,1]")
    if cfg["radio"]["symbols_per_look"] < 2:
        raise ValueError("need at least two symbols per look for temporal scoring")
    if cfg["time"]["slot_duration_s"] <= 0:
        raise ValueError("slot duration must be positive")
    if cfg["traffic"]["cue_mode"] not in ("none", "delayed", "useful"):
        raise ValueError("cue_mode must be none, delayed or useful")
    if str(cfg["study"].get("simulation_mode", "CONTROLLED_CUE")).upper() not in (
            "CONTROLLED_CUE", "TASK_DRIVEN"):
        raise ValueError("simulation_mode must be CONTROLLED_CUE or TASK_DRIVEN")
    if cfg["devices"]["gpu_index"] not in cfg["devices"]["allowed_gpus"]:
        raise ValueError("requested GPU is not authorized for this project")


def config_fingerprint(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(cfg).encode()).hexdigest()


def rng(seed: int, *stream: str | int) -> np.random.Generator:
    """Independent, keyed random streams.  Never share one stream across roles."""
    key = ":".join(str(s) for s in stream)
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def path(cfg: Mapping[str, Any], name: str) -> Path:
    return Path(cfg["paths"][name])
