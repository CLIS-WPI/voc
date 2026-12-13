"""Stage `env_record`: versions, image id, source SHA, per-mount tree hashes, and input checksums of every file the audit relies on.

tree_sha256 = sha256 of the sorted lines "<relative path>\t<size>\t<file sha256>\n" under the mount. Raw ledgers are hashed per file.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy
import scipy

import audit_lib as L

OUT = Path("/audit")
MOUNTS = {"src": "/workspace/src", "phase2-evidence": "/in/phase2-20261212", "phase3-evidence": "/in/phase3-20261212", "phase4-evidence": "/in/phase4-20261213",
          "configs": "/in/configs", "raw-phase4": "/in/raw-phase4", "integration-evidence-phase4": "/in/integration-evidence-phase4",
          "audit-code": "/audit_code"}


def one(p: str) -> tuple[str, int, str]:
    return p, os.path.getsize(p), L.sha256_file(p)


def main() -> None:
    files: dict[str, list[str]] = {}
    for name, root in MOUNTS.items():
        files[name] = sorted(str(p) for p in Path(root).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    with Pool(40) as pool:
        hashed = {name: pool.map(one, fs, chunksize=32) for name, fs in files.items()}
    info = {}
    rows = []
    for name, items in hashed.items():
        root = MOUNTS[name]
        lines = "".join(f"{os.path.relpath(p, root)}\t{s}\t{h}\n" for p, s, h in items)
        info[name] = {"mount": root, "files": len(items), "bytes": sum(s for _, s, _ in items), "tree_sha256": hashlib.sha256(lines.encode()).hexdigest()}
        if name in ("raw-phase4", "phase4-evidence"):
            rows += [{"mount": name, "path": os.path.relpath(p, root), "bytes": s, "sha256": h} for p, s, h in items]
    L.write_csv(OUT / "input_checksums.csv", rows)
    # The audit commit cannot contain its own SHA; replay_log.txt records the exact commit that was replayed.
    rec = {"audited_snapshot_sha": "c90c6b8f4cac75d8b6f695593f29b3ec20b0b813", "audit_plan_commit": "f2e92c1", "image_id": os.environ.get("AUDIT_IMAGE_ID"), "compose_project": "voc-glrt",
           "python": sys.version, "platform": platform.platform(), "numpy": numpy.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
           "env": {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "mounts_read_only_except": "/audit", "mount_tree_hashes": info,
           "audit_seeds": {"original_replication": 20261216, "final": 20261217, "secondary": 20261218, "tuning": 20261219, "sign_flip": 20261220,
                           "cross_cohort": "20261221 (+1, +2)", "selection": 20261222, "cost_fa": "20261223 + n_worlds", "pilot": 20261224, "horizon_profile": "20261225 + n_worlds"},
           "bootstrap_B": L.BOOT_B}
    (OUT / "environment.json").write_text(json.dumps(rec, indent=2, sort_keys=True))
    print(json.dumps({k: (v["files"], v["tree_sha256"][:12]) for k, v in info.items()}))


if __name__ == "__main__":
    main()
