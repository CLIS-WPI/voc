from isaclab.config import load_config
from isaclab.policies import CommPriorFusedPolicy


def _ctx(p=0.8, age=0.0, fid="f1"):
    return {"n_slots": 10000, "forecast": p, "age_s": age, "oracle_onsets": [],
            "slot": 0, "budget_tokens": 1.5, "budget_capacity": 1.5,
            "budget_remaining": 1000, "forecast_id": fid,
            "forecast_created_ns": 0}


def test_cached_cue_is_not_reapplied_to_every_look():
    cfg = load_config("configs/smoke.yaml")
    p = CommPriorFusedPolicy(cfg, densities=None, seed=1)
    p.decide(1_000_000, 2, _ctx())
    first = p.det.prior_logodds
    assert first > 0
    p.pending = None
    p.decide(2_000_000, 4, _ctx())
    assert p.det.prior_logodds == 0.0
    p.pending = None
    p.decide(3_000_000, 6, _ctx(p=0.9, fid='f2'))
    assert p.det.prior_logodds > 0
