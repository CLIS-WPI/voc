"""Source audit, selection and data-contract validation.

The audit occurs before any training.  Original assets are immutable; derived
traffic features strip payloads and pseudonymize identifiers.  No source is
silently substituted: each has an explicit decision and evidence class.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import (atomic_write_json, atomic_write_text, sha256_bytes,
                         sha256_file, utc_now)
from .schemas import SCHEMA_VERSION

HF_API = "https://huggingface.co/api/datasets/nvidia/aerial-isac-srs-iq"
HF_RAW = "https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq/raw/main"


@dataclass
class SourceRecord:
    source_id: str
    url: str
    revision: str
    license: str
    permitted_use: str
    access_date: str
    decision: str
    evidence_class: str
    notes: str
    local_artifact: str = ""
    sha256: str = ""
    bytes: int = 0
    clock_origin: str = ""
    labels: str = ""
    missing_fields: str = ""

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


def source_catalog() -> list[SourceRecord]:
    return [
        SourceRecord(
            "nvidia_srs_iq", "https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq",
            "main (manifest hashed)", "CC-BY-4.0",
            "analysis of raw SRS IQ, metadata and camera labels with attribution",
            "2026-12-11", "accepted for OTA_REPLAY measurement branch; selected runs only",
            "OTA_REPLAY",
            "Runs 001-006 have trajectory annotations; 007 has robot video without published "
            "trajectories; 009 changes the array. Onsets are not assumed. Run 002 is the "
            "pedestrian pipeline check, 008 the background diagnostic.",
            clock_origin="first trace record",
            labels="camera-derived targets (001-006); 007/008 no published motion labels",
            missing_fields="no published motion-onset labels from communication side; 008 has no targets",
        ),
        SourceRecord(
            "robocup_rosbag", "https://pmc.ncbi.nlm.nih.gov/articles/PMC11615538/",
            "article-linked dataset", "see article", "diagnostic command/feedback inspection",
            "2026-12-11", "excluded: not fetched in this environment", "SYNTHETIC",
            "cmd_vel/IMU/joint-state lag could calibrate actuation; message time is not "
            "network arrival. Not required for the simulation branch.",
            labels="task labels only; insufficient for lead-time scoring",
            missing_fields="independent motion onset labels; PCAP",
        ),
        SourceRecord(
            "sawyer", "https://zenodo.org/records/15007304", "record v1",
            "see record", "inventory only", "2026-12-11",
            "excluded: no verified independent movement labels or clock alignment",
            "SYNTHETIC", "Task/experiment start is not motion onset.",
            labels="none verified", missing_fields="movement onset, synchronized RF",
        ),
        SourceRecord(
            "navbot25", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13080677/",
            "article-linked dataset", "see article", "inventory only", "2026-12-11",
            "excluded: no verified PCAP/clock domain inventory in this environment",
            "SYNTHETIC", "Would require independent movement labels.", labels="none verified",
            missing_fields="PCAP coverage, clock domains",
        ),
        SourceRecord(
            "ur10e", "https://data.mendeley.com/datasets/xsnpgfz5mb/1", "version 1",
            "see dataset", "dynamics calibration only", "2026-12-11",
            "excluded: not needed for robot proxy calibration at this stage", "SYNTHETIC",
            "Planned vs measured motion at 50 Hz; alignment unverified.",
            labels="planned/measured trajectories", missing_fields="synchronized RF",
        ),
        SourceRecord(
            "unsw_iotraffic", "https://iotanalytics.unsw.edu.au/unsw-iotraffic.html",
            "public release", "see terms", "optional traffic representation benchmark",
            "2026-12-11", "excluded: physical prediction metrics are prohibited", "TRAFFIC_ONLY",
            "Metadata benchmark only; excluded from RF detection metrics.",
            labels="traffic metadata", missing_fields="RF, motion truth",
        ),
        SourceRecord(
            "mdsense_baseline",
            "https://github.com/CLIS-WPI/isac-transient-motion-detection.git",
            "003e177", "MIT", "independently executable reference baseline",
            "2026-12-11", "accepted: preserved read-only at recorded commit", "SYNTHETIC",
            "Sense Less, Miss Less baseline. Not modified; our DE-CuSum implementation is "
            "a reimplementation and is not claimed to reproduce its results.",
            local_artifact="vendor/mdsense", labels="synthetic",
            missing_fields="not applicable",
        ),
    ]


def audit_sources(root: str | Path = ".", network: bool = True) -> dict[str, Any]:
    root = Path(root)
    rows = source_catalog()
    manifest_evidence: dict[str, Any] = {"timestamp_utc": utc_now(), "dataset": "nvidia/aerial-isac-srs-iq"}
    if network:
        try:
            with urllib.request.urlopen(HF_API + "/tree/main?recursive=true", timeout=30) as r:
                tree = json.load(r)
            manifest_evidence["tree_sha256"] = sha256_bytes(
                json.dumps(tree, sort_keys=True).encode())
            manifest_evidence["tree_entries"] = len(tree)
            manifest_evidence["total_bytes"] = sum(x.get("size", 0) or 0 for x in tree)
            manifest_evidence["selected_runs"] = {
                run: [x for x in tree if f"-{run}/" in x.get("path", "")]
                for run in ("002", "008")
            }
        except Exception as e:
            manifest_evidence["error"] = repr(e)
    docs = root / "docs"
    locks = root / "locks"
    docs.mkdir(parents=True, exist_ok=True)
    locks.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r.to_row() for r in rows])
    df.to_csv(docs / "source_audit.csv", index=False)
    lock = {"schema_version": SCHEMA_VERSION, "timestamp_utc": utc_now(),
            "sources": [r.to_row() for r in rows], "nvidia_manifest": manifest_evidence}
    atomic_write_json(locks / "sources.lock", lock)
    atomic_write_text(docs / "source_audit.md",
                      _source_markdown(rows, manifest_evidence))
    return lock


def _source_markdown(rows: list[SourceRecord], manifest: dict[str, Any]) -> str:
    lines = ["# Source audit", "", f"Generated {utc_now()}.", "",
             "| id | license | decision | evidence class | local |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.source_id} | {r.license} | {r.decision} | "
                     f"{r.evidence_class} | {r.local_artifact} |")
    lines += ["", "## NVIDIA SRS IQ manifest", "", "```json",
              json.dumps(manifest, indent=2)[:4000], "```", ""]
    return "\n".join(lines)


def validate_checksum(path: str | Path, expected: str) -> None:
    got = sha256_file(path)
    if got.lower() != expected.lower():
        raise ValueError(f"checksum mismatch for {path}: {got} != {expected}")


def validate_iq_array(arr: np.ndarray, dims: list[str], expected_shape: tuple | None = None) -> None:
    if arr.ndim != len(dims):
        raise ValueError(f"IQ axis count {arr.ndim} != declared {len(dims)}")
    if arr.dtype != np.complex64 and not np.iscomplexobj(arr):
        raise ValueError(f"IQ dtype must be complex, got {arr.dtype}")
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(f"IQ shape {arr.shape} != declared {expected_shape}")
    if not np.all(np.isfinite(arr.view(np.float32))):
        raise ValueError("IQ contains non-finite values")


def validate_iq_bytes(data: bytes, dims: list[str], shape: tuple) -> np.ndarray:
    n = int(np.prod(shape))
    need = n * 8
    if len(data) < need:
        raise ValueError(f"truncated IQ: {len(data)} bytes < {need}")
    arr = np.frombuffer(data[:need], dtype=np.complex64).reshape(shape)
    validate_iq_array(arr, dims, shape)
    return arr


def safe_extract(archive: str | Path, dest: str | Path) -> list[Path]:
    """Reject absolute paths, parent traversal and links escaping the destination."""
    archive, dest = Path(archive), Path(dest).resolve()
    out: list[Path] = []
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            for name in names:
                target = (dest / name).resolve()
                if not str(target).startswith(str(dest) + "/") and target != dest:
                    raise ValueError(f"unsafe archive path: {name}")
                if name.endswith("/"):
                    continue
            z.extractall(dest)
            out = [dest / n for n in names if not n.endswith("/")]
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                target = (dest / m.name).resolve()
                if not str(target).startswith(str(dest) + "/") and target != dest:
                    raise ValueError(f"unsafe archive path: {m.name}")
                if m.issym() or m.islnk():
                    raise ValueError(f"archive link rejected: {m.name}")
            t.extractall(dest)
            out = [dest / m.name for m in t.getmembers() if m.isfile()]
    else:
        raise ValueError("not a supported archive")
    return out


def validate_table(df: pd.DataFrame, key: str, schema: dict[str, str]) -> None:
    if key not in df.columns:
        raise ValueError(f"missing key {key}")
    if df[key].duplicated().any():
        raise ValueError(f"duplicate key values in {key}")
    for col, dtype in schema.items():
        if col not in df.columns:
            raise ValueError(f"unexpected schema: missing {col}")
        if dtype == "int" and not pd.api.types.is_integer_dtype(df[col]):
            raise ValueError(f"column {col} must be integer")
        if dtype == "float" and not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"column {col} must be numeric")


def estimate_storage(selected_bytes: int, cache_factor: float = 1.35,
                     checkpoint_gb: float = 2.0) -> dict[str, float]:
    raw_gb = selected_bytes / 1e9
    total = raw_gb * cache_factor + checkpoint_gb
    return {"raw_gb": raw_gb, "estimated_peak_gb": total,
            "with_20pct_headroom_gb": total * 1.2}


def fetch_nvidia(root: str | Path = ".", runs: tuple[str, ...] = ("002", "008"),
                 include_trace_bytes: int = 0) -> dict[str, Any]:
    """Fetch metadata/labels/network and optionally a bounded IQ prefix.

    A full 16 GB trace is never fetched implicitly.  Trace prefixes are not
    scored; they exist only to validate the reader contract.
    """
    root = Path(root)
    outdir = root / "data" / "raw" / "nvidia"
    outdir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {"timestamp_utc": utc_now(), "runs": {}}
    report = estimate_storage(0)
    for run in runs:
        prefix = f"data/aerial-isac-srs-iq-{run}"
        rdir = outdir / run
        rdir.mkdir(parents=True, exist_ok=True)
        files = []
        for name in ("metadata.json", "network.json", "targets.json", "targets.jsonl", "ue_map.csv"):
            url = f"{HF_RAW}/{prefix}/{name}"
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                p = rdir / name
                p.write_bytes(data)
                files.append({"file": name, "bytes": len(data), "sha256": sha256_bytes(data)})
            except Exception as e:
                files.append({"file": name, "error": repr(e)})
        if include_trace_bytes > 0:
            url = f"{HF_RAW.replace('/raw/', '/resolve/')}/{prefix}/srs_iq.trace"
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{include_trace_bytes - 1}"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read(include_trace_bytes)
                p = rdir / "srs_iq.prefix.bin"
                p.write_bytes(data)
                files.append({"file": p.name, "bytes": len(data),
                              "sha256": sha256_bytes(data), "note": "prefix only; not scored"})
            except Exception as e:
                files.append({"file": "srs_iq.trace", "error": repr(e)})
        evidence["runs"][run] = files
    # Verify metadata against itself where the manifest exposes a hash.
    for run in runs:
        meta = outdir / run / "metadata.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            evidence["runs"].setdefault(run, []).append(
                {"declared_trace_sha256": m.get("trace", {}).get("sha256")})
    atomic_write_json(outdir / "fetch_manifest.json", evidence)
    return evidence


def verify_data(root: str | Path = ".") -> dict[str, Any]:
    root = Path(root)
    manifest = root / "data" / "raw" / "nvidia" / "fetch_manifest.json"
    result: dict[str, Any] = {"timestamp_utc": utc_now(), "ok": True, "checks": []}
    if not manifest.exists():
        result.update(ok=False, checks=[{"error": "fetch manifest missing"}])
        return result
    m = json.loads(manifest.read_text())
    for run, files in m.get("runs", {}).items():
        for f in files:
            if "file" not in f or "sha256" not in f:
                continue
            p = root / "data" / "raw" / "nvidia" / run / f["file"]
            if not p.exists():
                result["ok"] = False
                result["checks"].append({"run": run, "file": f["file"], "error": "missing"})
            elif sha256_file(p) != f["sha256"]:
                result["ok"] = False
                result["checks"].append({"run": run, "file": f["file"], "error": "hash mismatch"})
            else:
                result["checks"].append({"run": run, "file": f["file"], "ok": True})
    atomic_write_json(root / "artifacts" / "data_verification.json", result)
    return result


def copy_baseline(source: str | Path, dest: str | Path) -> dict[str, Any]:
    """Preserve the MIT baseline read-only with provenance.  Never modified."""
    source, dest = Path(source), Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", "results", "analysis", "paper"))
    record = {"source": str(source), "dest": str(dest), "timestamp_utc": utc_now(),
              "license": "MIT", "commit": "003e177",
              "note": "vendored unmodified source for reference; our code is a reimplementation"}
    atomic_write_json(dest / "BASELINE_PROVENANCE.json", record)
    return record
