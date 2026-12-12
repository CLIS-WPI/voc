import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from isaclab.config import load_config
from isaclab.events import detect_events, generate_world
from isaclab.experiment import run_episode
from isaclab.policies import build_policy
from isaclab.metrics import poisson_upper_rate, score_episode
from isaclab.provenance import sha256_json
from isaclab.scheduler import CommonScheduler, SlotRequest
from isaclab.statistics import paired_cluster_bootstrap
from isaclab.timeutil import fit_clock, detect_rollover
from isaclab.traffic import LSHRepresentation, window_features

ROOT = Path(__file__).resolve().parents[1]


def test_labels_rule():
    dt = 1_000_000
    x = np.zeros(6000)
    x[1000:1102] = 0.5
    x[1200:1500] = 0.5
    ev = detect_events(x, dt)
    assert len(ev) == 1
    assert abs(ev[0]["onset_ns"] - 1000 * dt) <= dt
    assert len(detect_events(np.zeros(6000), dt)) == 0


def test_clock_fit():
    hz = 1000.0
    t = np.arange(0, 5000, dtype=np.int64)
    off, drift = 1_000_000.0, 5.0
    t_ns = t / hz * 1e9
    b_ns = t_ns - (off + drift * 1e-6 * t_ns)
    b = b_ns * hz / 1e9
    fit = fit_clock(t, b, hz)
    assert fit.valid
    assert abs(fit.offset_ns - off) < 1e3
    assert abs(fit.drift_ppm - drift) < 1e-6


def test_scheduler_cap_and_shared():
    s = CommonScheduler(0.05, 1000, capacity=1.0)
    adm = s.admit([SlotRequest(i) for i in range(1000)], 0)
    assert s.s.granted <= s.s.total_cap
    s2 = CommonScheduler(0.05, 100, capacity=10)
    s2.s.tokens = 10
    s2.admit([SlotRequest(5, "a", 1), SlotRequest(5, "b", 2)], 0)
    assert s2.s.granted == 1 and s2.s.shared == 1


def test_traffic_causality():
    base = [{"observed_ns": i * 10**6, "available_ns": i * 10**6 + 1,
             "length_bytes": 100, "direction": "ul"} for i in range(5)]
    x0, _ = window_features(base, 50 * 10**6, [100])
    fut = base + [{"observed_ns": i * 10**6, "available_ns": i * 10**6 + 10**9,
                   "length_bytes": 99, "direction": "dl"} for i in range(20, 30)]
    x1, _ = window_features(fut, 50 * 10**6, [100])
    assert np.allclose(x0, x1)


def test_lsh_zero_vector():
    lsh = LSHRepresentation(16, 1, 4).fit(np.ones((5, 3)))
    sim = lsh.similarity(np.zeros((1, 3)))
    assert np.isfinite(sim).all()


def test_scoring_boundary():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["study"]["duration_s"] = 40.0
    w = generate_world(3600, cfg, "none")
    e = w.events[0]
    for delta, cls in ((-1, "early"), (0, "timely"), (200, "timely"), (201, "late")):
        sc = score_episode(w, [e["onset_ns"] + delta * 1_000_000], 200, cfg["study"]["warmup_s"])
        assert sc.classifications[0]["class"] == cls
    assert abs(poisson_upper_rate(0, 131 / 60) - 3 / (131 / 60)) < 0.01


def test_bootstrap_identity():
    a = [0.1, 0.2, 0.3]
    r = paired_cluster_bootstrap(a, a, [0, 1, 2], n_resamples=100, seed=1)
    assert abs(r["difference"]) < 1e-12
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0


def test_parquet_schema_roundtrip(tmp_path):
    from isaclab.schemas import write_parquet, read_parquet
    df = pd.DataFrame({"schema_version": ["1"], "source_id": ["s"], "session_id": ["x"],
                       "episode_id": ["e"], "evidence_class": ["SYNTHETIC"],
                       "row_id": ["1"], "policy": ["p"], "decision_ns": [1],
                       "input_cutoff_ns": [1], "prior": [0.1], "statistic": [0.2],
                       "action": ["request_look"], "requested_cost": [1],
                       "granted_cost": [1], "denial_reason": [""], "deadline_ns": [1]})
    p = tmp_path / "d.parquet"
    write_parquet("decisions", df, str(p))
    assert len(read_parquet("decisions", str(p))) == 1


def test_fused_nocomms_disables_only_communication():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    w = generate_world(3601, cfg, "useful")
    p = build_policy("fused_s2", cfg, densities=None, seed=1, comms_enabled=False)
    p.det.W = -1.0
    p.last_complete_ns = 0
    ctx = {"forecast": 1.0, "age_s": 0.0, "oracle_onsets": [],
           "n_slots": 100000, "slot": 0}
    assert p.decide(1_000_000, 2, ctx) == []
    p2 = build_policy("fused_s2", cfg, densities=None, seed=1, comms_enabled=True)
    p2.det.W = -1.0
    p2.last_complete_ns = 0
    assert len(p2.decide(1_000_000, 2, ctx)) == 1


def test_fused_nocomms_equals_s0_episode():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    w = generate_world(3602, cfg, "useful")
    dens = {"mu1": 1.0, "sd1": 1.0, "mu0": 0.0, "sd0": 1.0}
    step = 10_000_000
    n = w.duration_ns // step + 1
    forecast = (np.ones(n), np.zeros(n), step)
    a = run_episode(w, cfg, "fused_s2", densities=dens, budget_fraction=0.05,
                    comms_enabled=False, seed=w.seed, forecast=forecast)
    b = run_episode(w, cfg, "s0_decusum", densities=dens, budget_fraction=0.05,
                    seed=w.seed, forecast=forecast)
    assert a.alarms_ns == b.alarms_ns
    assert a.scheduler == b.scheduler
    assert a.detector == b.detector
    cols = ["decision_ns", "input_cutoff_ns", "action", "requested_cost",
            "granted_cost", "denial_reason"]
    assert a.decisions[cols].equals(b.decisions[cols])


def test_oracle_requests_a_look_covering_onset():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    w = generate_world(5000, cfg, "useful")
    assert w.events
    r = run_episode(w, cfg, "oracle", densities=None, budget_fraction=0.05,
                    seed=5000)
    led = r.ledger
    for e in w.events:
        covered = False
        for _, g in led[led.granted].groupby("request_ns"):
            if g.apply_ns.min() <= e["onset_ns"] <= g.apply_ns.max():
                covered = True
                break
        assert covered, f"oracle look does not cover onset {e['onset_ns']}"


def test_oracle_detector_trace_records_updates():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    w = generate_world(3603, cfg, "useful")
    r = run_episode(w, cfg, "oracle", densities=None, budget_fraction=0.05,
                    seed=w.seed)
    assert r.detector_updates
    assert all({"time_ns", "look_gid", "W_before", "W_after", "alarm"}
               <= set(u) for u in r.detector_updates)


def test_oracle_v2_extends_post_onset_search():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    w = generate_world(5000, cfg, "useful")
    e = w.events[0]
    old = run_episode(w, cfg, "oracle", densities=None, budget_fraction=0.05,
                      seed=5000)
    new = run_episode(w, cfg, "oracle_v2", densities=None, budget_fraction=0.05,
                      seed=5000)
    def near(r):
        return r.decisions[(r.decisions.action == "request_look") &
                           (r.decisions.decision_ns >= e["onset_ns"]) &
                           (r.decisions.decision_ns <= e["onset_ns"] + 500_000_000)]
    assert len(near(new)) > len(near(old))
    assert not old.decisions.empty and not new.decisions.empty
