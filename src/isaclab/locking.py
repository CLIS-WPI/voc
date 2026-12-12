"""Advisory file locks for study creation and execution boundaries."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def study_lock(root: str | Path, name: str) -> Iterator[Path]:
    """Exclusive inter-process lock under artifacts/.locks.

    The lock serializes study create/evaluate/report boundaries.  It is
    advisory but is honored by all VOC entry points that use this helper.
    """
    locks = Path(root) / "artifacts" / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    path = locks / f"{name}.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
