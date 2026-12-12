import pytest

from isaclab.config import load_config
from isaclab.acceptance import t02
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
def test_gpu0_only():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    rec = t02(ROOT, gpu=cfg["devices"]["gpu_index"])
    assert rec["status"] != "FAIL", rec


@pytest.mark.gpu
def test_gpu1_rejected():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    assert 1 not in cfg["devices"]["allowed_gpus"]
