import json
from pathlib import Path

from isaclab.acceptance import latest_completed_study


def _study(root: Path, name: str, complete: bool, report: bool = True):
    d = root / "artifacts" / name
    (d / "study").mkdir(parents=True, exist_ok=True)
    if report:
        (d / "study" / "report_manifest.json").write_text("{}")
    if complete:
        run = d / "run-a"
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"status": "COMPLETE"}))
    return d


def test_latest_completed_study_ignores_unrun_freeze(tmp_path):
    _study(tmp_path, "study-old", complete=True)
    (tmp_path / "artifacts" / "study-old" / "study" / "report_manifest.json").touch()
    _study(tmp_path, "study-frozen-new", complete=False)
    assert latest_completed_study(tmp_path).name == "study-old"


def test_latest_completed_study_none_when_only_freezes(tmp_path):
    _study(tmp_path, "study-frozen", complete=False)
    assert latest_completed_study(tmp_path) is None
