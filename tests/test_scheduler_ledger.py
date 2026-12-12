from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.scheduler import CommonScheduler, SlotRequest


def test_ledger_records_tokens_before_and_after():
    s = CommonScheduler(0.05, 1000, capacity=1.5)
    adm = s.admit([SlotRequest(5), SlotRequest(6)], 0)
    assert len(adm) == 2
    for a in adm:
        if a.granted and not a.shared:
            assert a.tokens_after <= a.tokens_before
    denied = CommonScheduler(0.0, 100, capacity=1.5)
    d = denied.admit([SlotRequest(5)], 0)[0]
    assert not d.granted and d.tokens_after == d.tokens_before


def test_completely_denied_look_still_completes_once():
    cfg = load_config("configs/smoke.yaml")
    w = generate_world(4000, cfg, "useful")
    r = run_episode(w, cfg, "fused_s2", densities=None, model=None,
                    budget_fraction=0.0, seed=4000)
    assert r.scheduler["granted"] == 0
    assert r.scheduler["denied_budget"] >= 0
    requests = r.decisions[r.decisions.action == "request_look"]
    assert len(requests) >= 1
    assert requests.decision_ns.is_unique
    assert set(requests.denial_reason).issubset({"episode_cap", "token_bucket", "no_arrival"})
    assert r.scheduler["requested"] == (r.scheduler["granted"] +
                                        r.scheduler["shared"] +
                                        r.scheduler["denied_budget"] +
                                        r.scheduler["denied_other"])


def test_ledger_rows_are_chronological_and_conserved():
    s = CommonScheduler(0.05, 1000, capacity=1.5)
    s.admit([SlotRequest(0), SlotRequest(1), SlotRequest(2)], 0)
    assert s.conservation_ok()
    for i in range(1, len(s.admissions)):
        assert s.admissions[i].arrival_slot >= s.admissions[i - 1].arrival_slot
