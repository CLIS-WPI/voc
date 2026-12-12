from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.policies import CorrectedDeCuSumPolicy, DeCuSumPolicy


def _ctx(n=10000):
    return {"n_slots": n, "forecast": 0.0, "age_s": 1e9, "oracle_onsets": [],
            "slot": 0, "budget_tokens": 1.5, "budget_capacity": 1.5,
            "budget_remaining": 1000}


def test_evidence_dependent_scheduling_and_hard_constraint():
    cfg = load_config("configs/smoke.yaml")
    for cls in (DeCuSumPolicy, CorrectedDeCuSumPolicy):
        p = cls(cfg, densities=None, seed=1)
        p.det.W = 1.0
        assert p.decide(1_000_000, 2, _ctx())
        p2 = cls(cfg, densities=None, seed=1)
        p2.det.W = -1.0
        p2.last_complete_ns = 0
        # Cooldown blocks the weak-evidence request; it is not forced by randomness.
        assert p2.decide(1_000_000, 2, _ctx()) == []


def test_corrected_fallback_requests_with_negative_evidence():
    cfg = load_config("configs/smoke.yaml")
    p = CorrectedDeCuSumPolicy(cfg, densities=None, seed=1)
    p.det.W = -1.0
    p.last_complete_ns = 0
    assert p.decide(int(cfg["scheduler"]["burst_cooldown_ms"] * 1e6) + 1, 2, _ctx())
    p2 = CorrectedDeCuSumPolicy(cfg, densities=None, seed=1)
    p2.pending = object()  # hard pending constraint
    assert p2.decide(10**9, 2, _ctx()) == []
