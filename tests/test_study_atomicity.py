from pathlib import Path

import pytest

from isaclab.config import load_config
from isaclab.studies import freeze


def test_failed_freeze_leaves_no_partial_study(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    import isaclab.studies as studies

    def boom(*args, **kwargs):
        raise RuntimeError("injected freeze failure")

    monkeypatch.setattr(studies, "fit_assets", boom)
    with pytest.raises(RuntimeError, match="injected"):
        freeze(tmp_path, cfg, "atomic-failure")
    assert not list((tmp_path / "artifacts").glob("study-*"))
    assert not list((tmp_path / "artifacts" / "frozen").glob("atomic-failure.json"))
