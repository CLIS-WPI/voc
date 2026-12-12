from pathlib import Path

import pytest

from isaclab.acceptance import CHECKS

ROOT = Path(__file__).resolve().parents[1]
FAST = ["T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T13",
        "T14", "T15", "T16", "T18", "T20", "T21", "T22", "T23", "T24"]


@pytest.mark.parametrize("tid", FAST)
def test_acceptance(tid):
    rec = CHECKS[tid](ROOT)
    if rec["status"] == "FAIL":
        pytest.fail(f"{tid} failed: {rec['observed']}")
    if rec["status"] == "BLOCKED":
        pytest.skip(f"{tid} blocked: {rec['notes']}")
