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


def test_run_write_is_atomic_and_resume_is_deterministic(tmp_path):
    import hashlib
    from isaclab.experiment import Assets, StudyRunner

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    runner = StudyRunner(tmp_path, cfg, "atomic-run")
    runner.attach(Assets(model=None, densities=None, model_hash="test",
                         train_worlds=[], validation_worlds=[], dataset_meta={},
                         calibration={}, forecast_validation={}, density_meta={}))
    rows1 = runner.run_matrix("study-atomic", [4000], ["periodic"], [0.05],
                              ["useful"], "test", max_runs=1)
    run_id = rows1[0]["run_id"]
    run = tmp_path / "artifacts" / "study-atomic" / run_id
    first = hashlib.sha256((run / "SHA256SUMS").read_bytes()).hexdigest()
    assert (run / "status.json").exists()
    assert not list((tmp_path / "artifacts" / "study-atomic").glob("*.tmp-*"))
    rows2 = runner.run_matrix("study-atomic", [4000], ["periodic"], [0.05],
                              ["useful"], "test", max_runs=1)
    second = hashlib.sha256((run / "SHA256SUMS").read_bytes()).hexdigest()
    assert rows2[0].get("resumed_existing") is True
    assert first == second


def _lock_worker(root, q):
    import time
    from isaclab.locking import study_lock
    with study_lock(root, "concurrent-test"):
        q.put(("start", time.time()))
        time.sleep(0.25)
        q.put(("end", time.time()))


def test_study_lock_serializes_concurrent_writers(tmp_path):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    ps = [ctx.Process(target=_lock_worker, args=(tmp_path, q)) for _ in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=10)
        assert p.exitcode == 0
    events = [q.get(timeout=2) for _ in range(4)]
    starts = sorted(t for kind, t in events if kind == "start")
    ends = sorted(t for kind, t in events if kind == "end")
    assert len(starts) == len(ends) == 2
    assert starts[1] >= ends[0] - 0.01
