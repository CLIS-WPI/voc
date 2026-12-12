"""Measured-replay checks.  Never claims radio savings from replay selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .provenance import atomic_write_json, utc_now, sha256_file


def run_replay_checks(root: str | Path, runs: list[str], gpu: int,
                      cfg: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(root)
    if gpu not in cfg["devices"]["allowed_gpus"]:
        raise SystemExit(f"GPU {gpu} not authorized")
    raw = root / "data" / "raw" / "nvidia"
    out: dict[str, Any] = {"utc": utc_now(), "runs": {}, "gpu": gpu,
                           "evidence_class": "OTA_REPLAY",
                           "claims": {"measured_spectrum_savings": False}}
    for run in runs:
        rdir = raw / run
        meta = rdir / "metadata.json"
        entry: dict[str, Any] = {"status": "BLOCKED"}
        if not meta.exists():
            entry["reason"] = "metadata not fetched"
            out["runs"][run] = entry
            continue
        m = __import__("json").loads(meta.read_text())
        entry["metadata_sha256"] = sha256_file(meta)
        declared = m.get("trace", {}).get("sha256")
        trace = rdir / "srs_iq.trace"
        prefix = rdir / "srs_iq.prefix.bin"
        entry["declared_trace_sha256"] = declared
        if trace.exists():
            entry["trace_sha256"] = sha256_file(trace)
            entry["trace_match"] = entry["trace_sha256"] == declared
            entry["status"] = "READY" if entry["trace_match"] else "FAILED"
            entry["note"] = "full trace present; reader must be validated against SDK before scoring"
        elif prefix.exists():
            entry["status"] = "PARTIAL"
            entry["prefix_bytes"] = prefix.stat().st_size
            entry["reason"] = ("only a bounded trace prefix is present; full-trace hash "
                               "cannot be verified and event scoring is blocked")
        else:
            entry["reason"] = "trace not fetched"
        # labels block event scoring when absent
        if run == "008" and not (rdir / "targets.json").exists():
            entry["event_scoring"] = "BLOCKED: no published motion labels"
        out["runs"][run] = entry
    atomic_write_json(root / "artifacts" / "replay_checks.json", out)
    return out
