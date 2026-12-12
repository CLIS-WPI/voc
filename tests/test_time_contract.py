from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.traffic import window_features


def test_packet_time_contract_and_task_mode():
    cfg = load_config("configs/confirmatory.yaml")
    cfg["study"]["simulation_mode"] = "TASK_DRIVEN"
    w = generate_world(5003, cfg, "useful")
    assert w.simulation_mode == "TASK_DRIVEN"
    for p in w.packets:
        assert 0 <= p["issue_ns"] <= p["observed_ns"] <= p["available_ns"] <= p["feature_ready_ns"]
    assert any(c.get("cancelled") for c in w.commands) or w.commands


def test_ready_time_controls_visibility():
    packets = [
        {"issue_ns": 190_000_000, "observed_ns": 190_000_000,
         "available_ns": 200_000_000, "feature_ready_ns": 200_000_000,
         "length_bytes": 100, "direction": "ul"},
        {"issue_ns": 50_000_000, "observed_ns": 50_000_000,
         "available_ns": 60_000_000, "feature_ready_ns": 60_000_000,
         "length_bytes": 100, "direction": "ul"},
    ]
    before, _ = window_features(packets, 150_000_000, [25])
    after, _ = window_features(packets, 200_000_000, [25])
    assert before[0] == 0
    assert after[0] == 1


def test_future_packet_mutation_does_not_change_past_features():
    cfg = load_config("configs/confirmatory.yaml")
    w = generate_world(5000, cfg, "useful")
    t = 10_000_000_000
    x0, _ = window_features(w.packets, t, [25, 100, 500])
    mutated = list(w.packets) + [{
        "issue_ns": t + 1_000_000_000, "observed_ns": t + 1_000_000_000,
        "available_ns": t + 1_100_000_000, "feature_ready_ns": t + 1_100_000_000,
        "length_bytes": 999, "direction": "ul",
    }]
    x1, _ = window_features(mutated, t, [25, 100, 500])
    assert (x0 == x1).all()


def test_future_packets_and_labels_do_not_change_past_decisions():
    import copy
    from isaclab.experiment import run_episode

    cfg = load_config("configs/confirmatory.yaml")
    w = generate_world(5000, cfg, "useful")
    cutoff = 8_000_000_000
    w2 = copy.deepcopy(w)
    for p in w2.packets:
        if p["observed_ns"] >= cutoff:
            p["observed_ns"] += 2_000_000_000
            p["available_ns"] += 2_000_000_000
            p["feature_ready_ns"] += 2_000_000_000
    for e in w2.events:
        if e["onset_ns"] >= cutoff:
            e["onset_ns"] += 2_000_000_000
            e["end_ns"] += 2_000_000_000
    a = run_episode(w, cfg, "fused_s2", densities=None, model=None,
                    budget_fraction=0.05, seed=5000)
    b = run_episode(w2, cfg, "fused_s2", densities=None, model=None,
                    budget_fraction=0.05, seed=5000)
    cols = ["decision_ns", "action", "requested_cost", "granted_cost", "denial_reason"]
    pa = a.decisions[a.decisions.decision_ns <= cutoff][cols].reset_index(drop=True)
    pb = b.decisions[b.decisions.decision_ns <= cutoff][cols].reset_index(drop=True)
    assert pa.equals(pb)
    assert [x for x in a.alarms_ns if x <= cutoff] == [x for x in b.alarms_ns if x <= cutoff]
