import numpy as np

from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.policies import DetectorState


def test_recovery_clock_200ms_deadline_contract():
    cfg = load_config("configs/confirmatory.yaml")
    d = DetectorState(cfg, None)
    d.W = -2.0
    for _ in range(19):
        d.recover()
    assert d.W < 0
    d.recover()
    assert abs(d.W) < 1e-12


def test_observed_request_spacing_is_320ms():
    cfg = load_config("configs/smoke.yaml")
    w = generate_world(4000, cfg, "useful")
    r = run_episode(w, cfg, "fused_s2", densities=None, model=None,
                    budget_fraction=0.05, seed=4000, comms_enabled=False)
    t = sorted(int(x) for x in r.decisions[r.decisions.action == "request_look"].decision_ns)
    gaps = np.diff(t)
    assert len(gaps) > 1
    assert int(np.median(gaps)) == 320_000_000
