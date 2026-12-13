"""Phase 3 regression tests: data roles, Gate P labels and features, bootstrap sign conventions."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from isaclab import integration_study as S
from isaclab import phase3 as P3
from isaclab import phase3_gate as G
from isaclab.events import generate_world
from isaclab.traffic import window_features

ROOT = Path(__file__).resolve().parents[1]


def _cfg(extra=None):
    return S.arm_config(ROOT, S.Arm("B", "glrt_uniform", True), "TASK_DRIVEN", None, 0.05, extra)


def test_seed_roles_are_disjoint_and_fresh():
    P3.assert_fresh(None)
    seen = set()
    for name in P3.SEEDS:
        s = set(P3.seeds(name))
        assert not (s & seen), name
        seen |= s
    assert not (seen & set(range(30000, 31600))) and not (seen & set(range(10000, 11500)))


def test_label_classes_and_boundaries():
    assert G.class_of(None) == 10 and G.class_of(450.1) == 10
    assert G.class_of(-20.0) == 0 and G.class_of(0.0) == 0
    assert G.class_of(0.001) == 1 and G.class_of(50.0) == 1 and G.class_of(50.001) == 2 and G.class_of(450.0) == 9


def test_lattice_option_default_is_identity_and_random_shifts_starts():
    base = generate_world(50001, _cfg(), "useful")
    zero = generate_world(50001, _cfg({"robot": {"task_lattice_shift_ms": 0.0}}), "useful")
    assert base.exogenous_hash() == zero.exogenous_hash()
    moved = generate_world(50001, _cfg({"robot": {"task_clock_origin_s": 5.0}}), "useful")
    assert moved.physical_hash() != base.physical_hash()
    assert len(moved.events) == len(base.events) == 1          # the fixed fallback start moves with the clock
    d0 = base.events[0]["end_ns"] - base.events[0]["onset_ns"]
    d1 = moved.events[0]["end_ns"] - moved.events[0]["onset_ns"]
    assert abs(d0 - d1) < 1_000_000                             # physical durations are preserved exactly
    assert abs((moved.events[0]["onset_ns"] - base.events[0]["onset_ns"]) - 5_000_000_000) < 50_000_000
    rnd = generate_world(50001, _cfg({"robot": {"task_lattice_shift_ms": "random", "task_clock_origin_s": "random"}}), "useful")
    again = generate_world(50001, _cfg({"robot": {"task_lattice_shift_ms": "random", "task_clock_origin_s": "random"}}), "useful")
    assert rnd.exogenous_hash() == again.exogenous_hash()        # keyed, deterministic


def _packets(times_ms, avail_lag_ms=10):
    return [{"observed_ns": int(t * 1e6), "available_ns": int((t + avail_lag_ms) * 1e6),
             "feature_ready_ns": int((t + avail_lag_ms) * 1e6), "length_bytes": 100 + i, "direction": "ul"}
            for i, t in enumerate(times_ms)]


def test_features_ignore_future_packets_and_hidden_state():
    pk = _packets([100, 110, 120, 130, 400])
    t = int(200e6)
    f1, _ = window_features(pk, t, (25, 100, 500))
    pk_future = pk + _packets([205, 210, 600, 900])      # observed after t, or available after t
    f2, _ = window_features(pk_future, t, (25, 100, 500))
    assert np.array_equal(f1, f2)
    obs = np.asarray([p["observed_ns"] for p in pk_future], dtype=np.int64)
    ln = np.asarray([p["length_bytes"] for p in pk_future], dtype=float)
    ul = np.ones(len(pk_future))
    vis = np.where((obs <= t) & (obs + 10_000_000 <= t))[0]
    age, n, *_ = G._chain(obs, ln, ul, vis, t)
    pk_only = np.where((obs[:5] <= t) & (obs[:5] + 10_000_000 <= t))[0]
    age2, n2, *_ = G._chain(obs[:5], ln[:5], ul[:5], pk_only, t)
    assert (age, n) == (age2, n2) and n == 4                 # the 400 ms packet is after t and excluded


def test_chain_splits_on_gap_and_gives_cue_age():
    obs = (np.array([50, 70, 90, 300, 320]) * 1_000_000).astype(np.int64)
    ln = np.full(5, 100.0); ul = np.ones(5)
    age, n, by, u, chain = G._chain(obs, ln, ul, np.arange(5), int(400e6))
    assert n == 2 and abs(age - 0.100) < 1e-9


def test_boot_sign_convention_and_ratio_recompute():
    d = type("D", (), {})()
    d.wid = np.array([0, 0, 1, 1, 2]); d.n_worlds = 3
    diff = np.array([1.0, 1.0, 1.0, -1.0, 2.0])
    idx = np.array([[0, 1, 2], [2, 2, 2]])
    est, boot = G.world_boot(d, diff, np.ones(5, bool), idx)
    assert est == pytest.approx(4 / 5) and boot[0] == pytest.approx(4 / 5) and boot[1] == pytest.approx(2.0)
    # positive baseline-minus-candidate means the candidate loss is lower
    po = np.array([0.9, 0.1]); occ = np.array([1.0, 0.0])
    assert (G.occ_loss(np.array([0.5, 0.5]), occ) - G.occ_loss(po, occ)).mean() > 0


def test_holm_adjustment_monotone():
    h = G.holm({"a": 0.01, "b": 0.03})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.03)
    assert G.holm({"a": 0.04, "b": 0.03})["a"] == pytest.approx(0.06)


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    names = G.feature_names()
    X = rng.normal(size=(n, len(names)))
    y = rng.integers(0, G.K_ALL, size=n)
    d = G.Data({"worlds": [{"seed": i, "rows": [], "events": []} for i in range(1)], "feature_names": names})
    d.X, d.y, d.wid = X, y, rng.integers(0, 40, size=n)
    d.assoc = rng.random(n) < 0.7; d.phase = rng.integers(0, 10, size=n); d.n_worlds = 40
    d.t_ms = rng.random(n); d.rel_ms = rng.random(n)
    return d


def test_shuffle_keeps_age_phase_and_permutes_detail():
    d = _toy()
    s = G.shuffled(d)
    for n in G.AGE:
        assert np.array_equal(d.cols([n]), s.cols([n]))
    assert np.array_equal(d.phase, s.phase)
    det = [d.names.index(n) for n in G.DETAIL]
    assert not np.array_equal(d.X[:, det], s.X[:, det])
    assert np.allclose(np.sort(d.X[:, det], axis=0), np.sort(s.X[:, det], axis=0))   # a permutation of the same rows


def test_fit_uses_training_data_only_and_predict_is_pure():
    tr, ev = _toy(seed=1), _toy(seed=2)
    m = G.Model("traffic", G.ALLF, G.ALLF).fit(tr)
    a = [x.copy() for x in m.predict(ev)]
    ev2 = copy.copy(ev)
    ev2.y = np.zeros_like(ev.y)                      # labels of the evaluation set must not matter
    b = m.predict(ev2)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    pool = G.Model("pool", None, None).fit(tr)
    po, pt = pool.predict(ev)
    assert np.allclose(pt.sum(1), 1.0) and len(set(np.round(po, 12))) == 1


def test_phase_features_are_not_in_candidate():
    assert "phase" not in " ".join(G.ALLF) and "total_available" not in G.ALLF


# ----------------------------------------------------------------------- locked comparison

from isaclab import phase3_eval as E
from isaclab.engine import run_episode


def _tab(cls_a, cls_b, w):
    return {"w": np.asarray(w), "event": np.arange(len(w)), "onset_ms": np.full(len(w), 3100.0),
            "cls": {"A": np.asarray(cls_a), "B": np.asarray(cls_b)}, "n_worlds": int(max(w)) + 1, "seeds": [100 + i for i in range(int(max(w)) + 1)]}


def test_paired_sign_convention_wins_losses_and_ratio_recompute():
    tab = _tab(["late", "timely", "late", "timely"], ["timely", "timely", "timely", "late"], [0, 0, 1, 1])
    idx = np.array([[0, 1], [0, 0], [1, 1]])
    r = E.vstat(tab, "A", "B", None, idx, "event")
    # comparator A fails 2, candidate B fails 1: V = 100 (2/4 - 1/4) = +25; wins 2 (A fails, B succeeds), losses 1
    assert r["V_pp"] == pytest.approx(25.0) and (r["wins"], r["losses"], r["net"]) == (2, 1, 1)
    assert r["fail_comparator"] == 2 and r["fail_candidate"] == 1
    w = E.vstat(tab, "A", "B", None, idx, "world")
    assert w["V_pp"] == pytest.approx(100 * np.mean([(0.5 - 0.0), (0.5 - 0.5)]))


def test_strict_event_selection_is_outcome_blind_and_one_per_world():
    a = _tab(["late"] * 5, ["timely"] * 5, [0, 0, 0, 1, 1])
    b = _tab(["timely"] * 5, ["late"] * 5, [0, 0, 0, 1, 1])
    ma, mb = E.strict_mask(a), E.strict_mask(b)
    assert np.array_equal(ma, mb) and ma.sum() == 2
    assert ma[a["w"] == 0].sum() == 1 and ma[a["w"] == 1].sum() == 1


def _forecast(n_steps, i0, i1):
    p = np.zeros(n_steps); age = np.full(n_steps, 1e9)
    p[i0:i1] = 0.9; age[i0:i1] = 0.01
    return p, age, 10_000_000


def _run(world, arm, forecast, extra=None):
    cfg = S.arm_config(ROOT, arm, "TASK_DRIVEN", 3.0, 0.05, extra)
    return run_episode(world, cfg, arm.policy, densities=None, model=None, comms_enabled=arm.comms, seed=world.seed,
                       budget_fraction=0.05, forecast=forecast)


@pytest.fixture(scope="module")
def world():
    return generate_world(50001, _cfg(), "useful")


def test_disabled_cue_inputs_equal_the_sensing_only_baseline(world):
    n = world.duration_ns // 10_000_000 + 1
    zero = (np.zeros(n), np.full(n, 1e9), 10_000_000)
    base = _run(world, S.Arm("A", "glrt_uniform", False), zero)
    cue = _run(world, S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0), zero)
    dx = _run(world, S.Arm("DX", "glrt_true_lead_diagnostic", True, horizon_ms=316.0, cooldown_ms=0.0), zero)
    assert base.diagnostics["look_ledger"] == cue.diagnostics["look_ledger"] == dx.diagnostics["look_ledger"]


def test_true_lead_never_places_in_the_past_and_falls_back_for_false_cues(world):
    n = world.duration_ns // 10_000_000 + 1
    on = int(world.events[0]["onset_ns"])
    i_true = (on - 200_000_000) // 10_000_000         # a cue 200 ms before the onset
    arm_h = S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0)
    arm_x = S.Arm("DX", "glrt_true_lead_diagnostic", True, horizon_ms=316.0, cooldown_ms=0.0)
    fx = _forecast(n, i_true, i_true + 1)
    rx = _run(world, arm_x, fx)
    pl = [p for p in rx.diagnostics["placement_log"] if p["trigger"]]
    assert pl, "the cue must trigger"
    slot_ns = world.slot_duration_ns
    for p in pl:
        assert p["start_slot"] is not None and p["start_slot"] * slot_ns >= p["time_ns"]      # never in the past
        assert p["start_slot"] * slot_ns >= on - slot_ns                                     # aligned to the true onset
    # a cue with no onset in [-150, +450] ms behaves exactly like the fixed horizon
    i_false = 20_000_000_000 // 10_000_000
    ff = _forecast(n, i_false, i_false + 30)
    a = [p for p in _run(world, arm_x, ff).diagnostics["placement_log"] if p["trigger"]]
    b = [p for p in _run(world, arm_h, ff).diagnostics["placement_log"] if p["trigger"]]
    assert a and [x["start_slot"] for x in a[:1]] == [x["start_slot"] for x in b[:1]]


def test_queued_forecast_delay_shifts_cue_time_and_default_is_identity(world):
    n = world.duration_ns // 10_000_000 + 1
    f = _forecast(n, 280, 281)
    arm = S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0)
    r0 = _run(world, arm, f)
    r0b = _run(world, arm, f, {"scheduler": {"forecast_queue_delay_ms": 0.0}})
    r1 = _run(world, arm, f, {"scheduler": {"forecast_queue_delay_ms": 100.0}})
    t0 = [p["time_ns"] for p in r0.diagnostics["placement_log"] if p["trigger"]]
    t1 = [p["time_ns"] for p in r1.diagnostics["placement_log"] if p["trigger"]]
    assert r0.diagnostics["look_ledger"] == r0b.diagnostics["look_ledger"]
    assert len(t0) == len(t1) == 1 and 95_000_000 <= t1[0] - t0[0] <= 105_000_000


def test_replay_from_empty_output_is_deterministic(tmp_path, world):
    n = world.duration_ns // 10_000_000 + 1
    f = _forecast(n, 280, 290)
    arm = S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0)
    a = _run(world, arm, f).diagnostics["look_ledger"]
    b = _run(generate_world(50001, _cfg(), "useful"), arm, f).diagnostics["look_ledger"]
    assert a == b
