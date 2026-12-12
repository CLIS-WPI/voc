from isaclab.config import load_config
from isaclab.policies import DetectorState


def test_prior_is_bounded_but_repeated_cue_is_heuristic():
    cfg = load_config("configs/confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    d = DetectorState(cfg, {"mu1": 1.0, "sd1": 1.0, "mu0": 0.0, "sd0": 1.0})
    d.W = -2.0
    d.prior_logodds = 100.0
    d.update(0.0, 1)
    assert d.W <= 6.0 + 1e-12
    assert d.update(0.0, 2) is True
    # The prior alone can confirm a cue; this is why it is labelled a heuristic
    # and is not used in the primary confirmatory comparison.
