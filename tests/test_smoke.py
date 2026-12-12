from pathlib import Path
from isaclab.config import load_config
from isaclab.studies import smoke

ROOT = Path(__file__).resolve().parents[1]


def test_offline_smoke():
    out = smoke(ROOT, load_config(ROOT / "configs" / "smoke.yaml"), 0)
    assert out["ok"]
