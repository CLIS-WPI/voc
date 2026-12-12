from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.metrics import score_episode


def test_warmup_mask_applies_to_events_and_alarms():
    cfg = load_config("configs/confirmatory.yaml")
    w = generate_world(5000, cfg, "useful")
    assert w.events
    e = w.events[0]
    # An alarm in the warm-up interval must not be scored.
    before = score_episode(w, [1], 200, cfg["study"]["warmup_s"])
    assert before.timely == 0 and before.false_alarms == 0
    # An event that starts before the mask is excluded, not silently counted.
    w2 = type(w)(**{**w.__dict__})
    w2.events = [dict(e, onset_ns=1_000_000_000, end_ns=e["onset_ns"] + 300_000_000)]
    s2 = score_episode(w2, [], 200, cfg["study"]["warmup_s"])
    assert s2.n_eligible == 0
    assert s2.excluded_events == 1
    # A valid event: timely + late + missed equals eligible.
    s3 = score_episode(w, [], 200, cfg["study"]["warmup_s"])
    assert s3.timely + s3.late + s3.missed == s3.n_eligible
    assert s3.mask_start_ns == int(cfg["study"]["warmup_s"] * 1e9)
    assert s3.mask_end_ns == w.duration_ns
