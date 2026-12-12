"""Deterministic identities, atomic writes, manifests and checksums.

study_id binds the canonical frozen plan, code revision, environment digest and
data manifests.  run_id binds study_id, scenario, policy, fold, seed, replicate.
attempt_id is kept separate for retries.  Nothing is finalised before integrity
checks; files are written to a temporary path and renamed atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def git_sha(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parents[2])
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def git_dirty(root: str | Path | None = None) -> bool:
    root = Path(root or Path(__file__).resolve().parents[2])
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return bool(out.stdout.strip())
    except Exception:
        return True


def environment_digest() -> str:
    """Digest of the interpreter and key package versions.

    The Docker image digest is appended separately by the runtime manifest.
    """
    import numpy, scipy, pandas, pyarrow, sklearn  # noqa: F401

    payload = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.system(),
        "numpy": getattr(__import__("numpy"), "__version__", "?"),
        "scipy": getattr(__import__("scipy"), "__version__", "?"),
        "pandas": getattr(__import__("pandas"), "__version__", "?"),
        "pyarrow": getattr(__import__("pyarrow"), "__version__", "?"),
        "sklearn": getattr(__import__("sklearn"), "__version__", "?"),
    }
    for mod in ("torch", "sionna", "sionna_rt", "mitsuba", "drjit"):
        try:
            m = __import__(mod)
            payload[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            payload[mod] = None
    return sha256_json(payload)


def make_study_id(plan: Mapping[str, Any], code_sha: str, env_digest: str,
                  data_manifest_hash: str) -> str:
    return "study-" + sha256_json({
        "plan": plan, "code_sha": code_sha, "env": env_digest,
        "data": data_manifest_hash,
    })[:20]


def make_run_id(study_id: str, scenario: str, policy: str, fold: str,
                seed: int, replicate: int) -> str:
    token = sha256_json({
        "study": study_id, "scenario": scenario, "policy": policy,
        "fold": fold, "seed": int(seed), "replicate": int(replicate),
    })[:12]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{scenario}-{policy}-s{seed}-r{replicate}")
    return f"{safe}-{token}"


def make_attempt_id(run_id: str) -> str:
    return f"{run_id}-a{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_checksums(directory: str | Path, exclude: Iterable[str] = ("SHA256SUMS",)) -> str:
    directory = Path(directory)
    exclude = set(exclude)
    lines = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and str(p.relative_to(directory)) not in exclude:
            lines.append(f"{sha256_file(p)}  {p.relative_to(directory)}")
    text = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(directory / "SHA256SUMS", text)
    return sha256_bytes(text.encode())


def verify_checksums(directory: str | Path) -> tuple[bool, list[str]]:
    directory = Path(directory)
    sums = directory / "SHA256SUMS"
    errors: list[str] = []
    if not sums.exists():
        return False, ["SHA256SUMS missing"]
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = directory / rel
        if not p.exists():
            errors.append(f"missing {rel}")
        elif sha256_file(p) != digest:
            errors.append(f"checksum mismatch {rel}")
    return not errors, errors


def host_inventory() -> dict[str, Any]:
    """Record the actual hardware and runtime.  No values are assumed."""
    inv: dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "cpu_count": os.cpu_count(),
        "cwd": os.getcwd(),
    }
    try:
        with open("/proc/meminfo") as f:
            inv["meminfo"] = {
                k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in f if ":" in ln)
            }
    except Exception:
        inv["meminfo"] = None
    try:
        st = os.statvfs("/")
        inv["filesystem_root"] = {
            "total_bytes": st.f_blocks * st.f_frsize,
            "free_bytes": st.f_bavail * st.f_frsize,
            "free_inodes": st.f_favail,
        }
    except Exception:
        inv["filesystem_root"] = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,"
             "memory.free,clocks.current.sm,driver_version,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        inv["gpus"] = [
            dict(zip(
                ["index", "uuid", "name", "memory_total_mib", "memory_used_mib",
                 "memory_free_mib", "sm_clock_mhz", "driver_version", "compute_cap"],
                [c.strip() for c in line.split(",")],
            ))
            for line in out.stdout.strip().splitlines() if line.strip()
        ]
    except Exception as e:
        inv["gpus"] = []
        inv["gpu_error"] = repr(e)
    for key, cmd in {
        "docker": ["docker", "version", "--format", "{{.Server.Version}}"],
        "compose": ["docker", "compose", "version"],
        "nvidia_container_runtime": ["nvidia-ctk", "--version"],
    }.items():
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            inv[key] = (out.stdout or out.stderr).strip()
        except Exception:
            inv[key] = None
    return inv


def package_inventory() -> list[dict[str, str]]:
    try:
        from importlib.metadata import distributions
    except Exception:
        return []
    rows = []
    for d in distributions():
        rows.append({"name": d.metadata.get("Name", "?"),
                     "version": d.version,
                     "license": d.metadata.get("License", "") or ""})
    return sorted(rows, key=lambda r: r["name"].lower())
