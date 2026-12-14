"""Phase 5 preflight tests: seed freshness, sample-size arithmetic, the paired estimators, the donor adapter invariants and
the causal/semantic invariants of the production scheduling path. Engineering fixtures only (smoke seeds 70000-70147 and a
stub forecast model); no arm-performance comparison is made and none of these worlds is an evaluation world."""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from isaclab import integration_study as S
from isaclab import phase3_eval as E3
from isaclab import phase5 as P5
from isaclab import phase5_eval as E
from isaclab import phase5_run as R
from isaclab.engine import forecast_series
from isaclab.events import generate_world
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
NS = 1_000_000_000


class StubModel:
    """A deterministic stand-in for the fitted forecast model: p rises with the 25 ms packet count."""

    def predict(self, x):
        return np.clip(np.asarray(x)[:, 0] / 3.0, 0.0, 1.0)


@pytest.fixture(scope="module")
def th():
    return R.thresholds(ROOT)


@pytest.fixture(scope="module")
def probe():
    return R.probe_cfg(ROOT)


@pytest.fixture(scope="module")
def world(probe):
    return generate_world(70001, probe, "useful")


@pytest.fixture(scope="module")
def f_rec(world, probe):
    return forecast_series(world, StubModel(), probe)


@pytest.fixture(scope="module")
def f_don(probe):
    return forecast_series(generate_world(70101, probe, "useful"), StubModel(), probe)


def _run(root_arm, world, th, fc):
    cfg = R.arm_cfg(ROOT, root_arm, th)
    res = R.run_arm(world, cfg, root_arm, None, fc, world.seed)
    sc = score_episode(world, res.alarms_ns, cfg["scheduler"]["deadline_ms"], cfg["study"]["warmup_s"], matched_exposure=True)
    return R._pack(res, sc), res


# ----------------------------------------------------------------------------------------- protocol arithmetic

def test_seed_namespaces_are_disjoint_from_history_and_each_other():
    chk = P5.assert_fresh(ROOT, require_hist=False)
    assert chk["phase5_seeds"] == sum(b - a + 1 for a, b in P5.SEEDS.values())
    seen: set[int] = set()
    for name in P5.SEEDS:
        s = set(P5.seeds(name))
        assert not (s & seen), name
        seen |= s
    # the donor of recipient position i is a different, never-reused world
    assert P5.SEEDS["donor"][1] - P5.SEEDS["donor"][0] == P5.SEEDS["recipient"][1] - P5.SEEDS["recipient"][0]
    assert not ({10000, 11499, 30000, 31599} & seen)


def test_sample_size_arithmetic_and_exact_power():
    assert P5.n_required(0.29) == 3387
    assert P5.n_required(0.35) == 4088
    assert P5.n_required(0.24) == 2803 and P5.MIN_EVENT_WORLDS == 2500
    assert P5.n_required(0.29, z_a=1.959964, z_b=1.281552) in (3385, 3386, 3387)
    p = P5.exact_power_mcnemar(3387, 0.29, 0.03)
    assert 0.86 < p < 0.95                                     # the normal approximation targets 0.90
    assert P5.exact_power_mcnemar(2500, 0.29, 0.03) < p        # monotone in n
    assert P5.exact_power_mcnemar(3387, 0.35, 0.03) < p        # and decreasing in discordance
    n = P5.n_for_exact_power(0.29)
    assert n >= 3387 and P5.exact_power_mcnemar(n, 0.29, 0.03) >= 0.90 and P5.exact_power_mcnemar(n + 25, 0.29, 0.03) >= 0.90


# ----------------------------------------------------------------------------------------- estimators

def test_mcnemar_exact_known_values_and_sign_reversal():
    assert E.mcnemar_exact(10, 2) == pytest.approx(0.03857421875)
    assert E.mcnemar_exact(2, 10) == E.mcnemar_exact(10, 2)
    assert E.mcnemar_exact(0, 0) == 1.0 and E.mcnemar_exact(5, 5) == 1.0


def test_newcombe_paired_symmetry_zero_discordance_and_coverage_of_point_estimate():
    lo, hi = E.newcombe_paired(50, 20, 10, 20)
    lo2, hi2 = E.newcombe_paired(50, 10, 20, 20)                 # candidate and comparator exchanged
    assert lo2 == pytest.approx(-hi) and hi2 == pytest.approx(-lo)
    assert lo < 0.1 < hi                                          # point estimate (20-10)/100
    lo0, hi0 = E.newcombe_paired(40, 0, 0, 60)                    # perfectly concordant
    assert lo0 < 0 < hi0 and abs(lo0 + hi0) < 1e-12
    assert all(math.isnan(v) for v in E.newcombe_paired(0, 0, 0, 0))
    lo1, hi1 = E.newcombe_paired(0, 0, 0, 100)                    # a degenerate marginal must not crash
    assert lo1 <= 0 <= hi1


def test_paired_counts_identity_and_joint_outcomes():
    rng = np.random.default_rng(7)
    fa, fb, fc = rng.random(500) < 0.5, rng.random(500) < 0.4, rng.random(500) < 0.45
    ab, cb, ac = E.paired(fa, fb), E.paired(fc, fb), E.paired(fa, fc)
    assert ab["net_wins_for_candidate"] == cb["net_wins_for_candidate"] + ac["net_wins_for_candidate"]
    assert ab["V_pp"] == pytest.approx(cb["V_pp"] + ac["V_pp"])
    assert ab["both_fail"] + ab["comparator_fail_candidate_timely"] + ab["comparator_timely_candidate_fail"] + ab["both_timely"] == 500
    flip = E.paired(fb, fa)                                       # sign reversal
    assert flip["V_pp"] == pytest.approx(-ab["V_pp"]) and flip["p_mcnemar_exact"] == pytest.approx(ab["p_mcnemar_exact"])


def test_one_event_selection_is_deterministic_outcome_blind_and_one_per_world():
    seeds_w = [71000, 71001, 71002, 71003]
    w = np.array([0, 0, 0, 2, 2, 3])
    ev = np.array([0, 1, 2, 0, 1, 0])
    m1, m2 = E.select_mask(seeds_w, w, ev), E.select_mask(seeds_w, w, ev)
    assert (m1 == m2).all() and m1.sum() == 3
    assert [int((m1 & (w == k)).sum()) for k in (0, 2, 3)] == [1, 1, 1]
    # the rule reads only seed and event index, never an outcome
    import inspect
    assert set(inspect.signature(E.select_mask).parameters) == {"seeds_w", "w", "ev"}


def test_holm_and_verdict_table_rows():
    def mk(la, pa, lc, pc, bal=True, fa=True, cost=True):
        prim = {"B_over_A": {"ci95_low_pp": la, "p_raw": pa, "p_holm": min(1, 2 * pa)}, "B_over_C": {"ci95_low_pp": lc, "p_raw": pc, "p_holm": min(1, 2 * pc)}}
        return {"primary_one_event": prim, "integrity": {"ok": True}, "balance": {"balance_ok": bal}, "fa_ok": fa,
                "cost_match": {"B_over_A": {"matched": cost}, "B_over_C": {"matched": cost}}}
    assert E.verdict(mk(0.5, 0.01, 0.4, 0.02))["primary_table_row"] == "B beats A and C"
    assert E.verdict(mk(-1.0, 0.4, 0.4, 0.01))["primary_table_row"] == "B beats C only"
    assert E.verdict(mk(0.4, 0.01, -1.0, 0.4))["primary_table_row"] == "B beats A only"
    assert E.verdict(mk(-1.0, 0.4, -1.0, 0.4))["primary_table_row"] == "neither"
    v = E.verdict(mk(0.5, 0.01, 0.4, 0.02, bal=False))
    assert "sham_matching" in v["failed_conditions"] and any("pairing" in c for c in v["claims_withheld"])
    assert "cost_match" in E.verdict(mk(0.5, 0.01, 0.4, 0.02, cost=False))["failed_conditions"]
    h = E.holm({"a": 0.01, "b": 0.03})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.03)


def test_missing_record_is_an_error_never_a_miss(tmp_path):
    man = [{"index": 0, "recipient_seed": 71000, "donor_seed": 81000, "eligible_events": 1, "exogenous_hash": "x"}]
    with pytest.raises(SystemExit):
        E.load_rows(tmp_path, man)


# ----------------------------------------------------------------------------------------- identity of the three arms

def test_arm_a_is_the_historical_uniform_baseline_and_b_c_share_one_configuration(th):
    cfg = R.config_table(ROOT, th)
    assert cfg["A_equals_N6_G180"] and cfg["B_equals_C"] and cfg["B_equals_phase4_H266"]
    assert R.ARM_A is E3.A0 and R.ARM_A.comms is False and (R.ARM_A.n, R.ARM_A.gap_ms) == (6, 180.0)
    assert R.ARM_B.horizon_ms == R.ARM_C.horizon_ms == 266.0 and R.ARM_B.comms and R.ARM_C.comms
    assert not R.ARM_B.sham and not R.ARM_C.sham          # C is not the production time-shift sham: it is the donor stream
    assert th[R.ARM_B.group] == th[R.ARM_C.group] == th[R.ARM_A.group]


# ----------------------------------------------------------------------------------------- donor adapter invariants

def test_recipient_stream_through_b_and_c_is_decision_identical(world, f_rec, th):
    b, _ = _run(R.ARM_B, world, th, f_rec)
    c, _ = _run(R.ARM_C, world, th, f_rec)
    assert b == c                                          # decisions, reservations, alarms, ledger, scheduler, scoring
    assert any(p.get("trigger") for p in b["placements"]), "the stub forecast must produce cue triggers for this test to bind"


def test_changing_only_the_donor_stream_leaves_a_and_b_unchanged_and_changes_c(world, f_rec, f_don, th, probe):
    b1, _ = _run(R.ARM_B, world, th, f_rec)
    a1, _ = _run(R.ARM_A, world, th, f_rec)
    other = forecast_series(generate_world(70102, probe, "useful"), StubModel(), probe)
    c_a, _ = _run(R.ARM_C, world, th, f_don)
    c_b, _ = _run(R.ARM_C, world, th, other)
    a2, _ = _run(R.ARM_A, world, th, f_rec)                # A never reads a donor stream
    b2, _ = _run(R.ARM_B, world, th, f_rec)
    assert a1 == a2 and b1 == b2
    assert c_a["placements"] != c_b["placements"] and c_a["placements"] != b1["placements"]


def test_a_ignores_any_forecast(world, f_rec, f_don, th):
    a1, _ = _run(R.ARM_A, world, th, f_rec)
    a2, _ = _run(R.ARM_A, world, th, f_don)
    # original no-cue semantics: every behavioural output is identical (the placement log merely echoes the cue in view)
    for key in ("looks", "alarms_ns", "look_ledger", "scheduler", "classifications", "counters"):
        assert a1[key] == a2[key], key
    shape = lambda a: [(p["time_ns"], p["trigger"], p["start_slot"], p["end_slot"], p["reason"]) for p in a["placements"]]
    assert shape(a1) == shape(a2) and not any(p["trigger"] for p in a1["placements"]) and a1["cue_log"] == a2["cue_log"] == []


def test_execute_unit_record_contract_and_donor_isolation(th, tmp_path):
    st = {"root": str(ROOT), "model": StubModel()}
    base = {"index": 0, "recipient_seed": 70002, "thresholds": th, "extra": R.extra(ROOT)}
    r1 = R.execute_unit({**base, "donor_seed": 70103}, st)
    r2 = R.execute_unit({**base, "donor_seed": 70104}, st)
    assert r1["arms"]["A"] == r2["arms"]["A"] and r1["arms"]["B"] == r2["arms"]["B"]
    assert r1["streams"]["recipient"] == r2["streams"]["recipient"] and r1["streams"]["donor"] != r2["streams"]["donor"]
    assert r1["exogenous_hash"] == r2["exogenous_hash"] and r1["donor"]["exogenous_hash"] != r2["donor"]["exogenous_hash"]
    assert r1["forecast_source"] == {"A": "recipient (unused: no-cue semantics)", "B": "recipient", "C": "donor"}
    assert set(r1["arms"]) == {"A", "B", "C"} and r1["unit"]["donor_seed"] == 70103
    # persisted records round-trip and resume skips complete files only
    out = tmp_path / "rec"
    n = R.run_units([{"index": 0, "recipient_seed": 70002, "donor_seed": 70103}], out, 1, st, th, R.extra(ROOT))
    assert n == 1
    assert R.run_units([{"index": 0, "recipient_seed": 70002, "donor_seed": 70103}], out, 1, st, th, R.extra(ROOT)) == 0
    assert R.run_units([{"index": 0, "recipient_seed": 70002, "donor_seed": 70104}], out, 1, st, th, R.extra(ROOT)) == 1   # different pairing: recomputed
    (out / "seed_70002.json.gz").write_bytes(b"truncated")
    assert R.run_units([{"index": 0, "recipient_seed": 70002, "donor_seed": 70104}], out, 1, st, th, R.extra(ROOT)) == 1   # corrupt file: recomputed


def test_adapter_rejects_a_donor_on_a_different_clock_or_the_same_world(world, f_rec, probe):
    dw = generate_world(70101, probe, "useful")
    f = forecast_series(dw, StubModel(), probe)
    R.check_forecast_pair(world, f_rec, dw, f, 70001, 70101)
    with pytest.raises(AssertionError):
        R.check_forecast_pair(world, f_rec, world, f_rec, 70001, 70001)
    with pytest.raises(AssertionError):
        R.check_forecast_pair(world, f_rec, dw, (f[0][:-1], f[1][:-1], f[2]), 70001, 70101)
    with pytest.raises(AssertionError):
        R.check_forecast_pair(world, f_rec, dw, (f[0], f[1], f[2] * 2), 70001, 70101)


# ----------------------------------------------------------------------------------------- causality

def test_forecast_stream_is_causal_in_future_packets(probe):
    w = generate_world(70103, probe, "useful")
    T = 20 * NS
    i_t = T // (10 * 1_000_000)
    base = forecast_series(w, StubModel(), probe)
    pk = []
    for p in w.packets:
        q = dict(p)
        if q["available_ns"] > T or q["observed_ns"] > T or q.get("feature_ready_ns", 0) > T:
            q["length_bytes"] = int(q["length_bytes"]) * 7 + 13       # mutate every packet that is not yet available at T
            q["observed_ns"] = int(q["observed_ns"]) + 5_000_000
        pk.append(q)
    mutated = forecast_series(dataclasses.replace(w, packets=pk), StubModel(), probe)
    assert np.array_equal(base[0][: i_t + 1], mutated[0][: i_t + 1]) and np.array_equal(base[1][: i_t + 1], mutated[1][: i_t + 1])
    assert not np.array_equal(base[0][i_t + 20:], mutated[0][i_t + 20:]), "the mutation must be visible after T for this test to bind"


def test_future_labels_motion_and_iq_do_not_change_earlier_decisions(world, f_rec, th):
    T = 20 * NS
    base, res0 = _run(R.ARM_B, world, th, f_rec)
    pos, spd = world.position_m.copy(), world.speed_mps.copy()
    k = int(T // world.dt_ns)
    pos[k:] += np.array([3.0, -2.0, 0.5])
    spd[k:] *= 4.0
    mutated = dataclasses.replace(world, events=[e for e in world.events if e["onset_ns"] <= T], position_m=pos, speed_mps=spd)
    alt, res1 = _run(R.ARM_B, mutated, th, f_rec)
    pre = lambda rows, key: [r for r in rows if r[key] < T]
    assert pre(base["placements"], "time_ns") == pre(alt["placements"], "time_ns")          # every decision before T
    assert [u for u in res0.detector_updates if u["time_ns"] < T] == [u for u in res1.detector_updates if u["time_ns"] < T]
    assert [a for a in res0.alarms_ns if a < T] == [a for a in res1.alarms_ns if a < T]


# ----------------------------------------------------------------------------------------- forecast semantics

def _step_forecast(n, i0, i1, p=0.9, age=0.01):
    ps, ag = np.zeros(n), np.full(n, 1e9)
    ps[i0:i1], ag[i0:i1] = p, age
    return ps, ag, 10_000_000


def test_missing_and_expired_forecasts_reduce_b_to_the_sensing_only_schedule(world, th):
    n = world.duration_ns // 10_000_000 + 1
    a, _ = _run(R.ARM_A, world, th, _step_forecast(n, 0, 0))
    b_missing, _ = _run(R.ARM_B, world, th, _step_forecast(n, 0, 0))
    stale = _step_forecast(n, 0, n, age=5.0)                                  # a confident but expired forecast everywhere
    b_expired, _ = _run(R.ARM_B, world, th, stale)
    for arm in (b_missing, b_expired):
        assert arm["looks"] == a["looks"] and arm["alarms_ns"] == a["alarms_ns"] and arm["look_ledger"] == a["look_ledger"]
        assert not any(p.get("trigger") for p in arm["placements"])


def test_repeated_forecast_triggers_once_and_the_first_cue_sets_the_trigger_time(world, th):
    n = world.duration_ns // 10_000_000 + 1
    b, _ = _run(R.ARM_B, world, th, _step_forecast(n, 1200, 1210))            # ten consecutive duplicate cues at 12.0 s
    trig = [p for p in b["placements"] if p.get("trigger")]
    assert len(trig) == 1 and 12 * NS <= trig[0]["time_ns"] < 12 * NS + 20_000_000
    reasons = {c["reason"] for c in b["cue_log"]}
    assert "triggered" in reasons and "ignored_pending" in reasons            # duplicates while a look is pending are ignored
    late = _step_forecast(n, 1200, 1210)
    shuffled = (late[0][::-1].copy(), late[1][::-1].copy(), late[2])          # a reordered series is read by time index, not by content
    b2, _ = _run(R.ARM_B, world, th, shuffled)
    t2 = [p for p in b2["placements"] if p.get("trigger")]
    assert t2 and all(abs(p["time_ns"] - (n - 1210) * 10_000_000) < 2 * 10_000_000 + 10_000_000 for p in t2[:1])


def test_h266_places_the_final_aperture_sample_at_the_horizon_after_the_decision(world, th):
    n = world.duration_ns // 10_000_000 + 1
    b, _ = _run(R.ARM_B, world, th, _step_forecast(n, 1200, 1201))
    tr = [p for p in b["placements"] if p.get("trigger") and p.get("start_slot") is not None]
    assert tr
    from isaclab.phase4_clock import chain_rows
    cfg = R.arm_cfg(ROOT, R.ARM_B, th)
    res = R.run_arm(world, cfg, R.ARM_B, None, _step_forecast(n, 1200, 1201), world.seed)
    rows = chain_rows(world, res, int(world.slot_duration_ns))
    assert rows and 264.0 <= rows[0]["last_sample_minus_decision_ms"] <= 270.0, rows[0]["last_sample_minus_decision_ms"]


# ----------------------------------------------------------------------------------------- scoring edge cases

def test_empty_world_scores_empty_and_edge_cases_are_classified():
    w = SimpleNamespace(events=[], duration_ns=40 * NS)
    sc = score_episode(w, [], 200.0, 2.0, matched_exposure=True)
    assert (sc.n_eligible, sc.timely, sc.late, sc.missed) == (0, 0, 0, 0)
    ev = [{"onset_ns": 5 * NS, "end_ns": 5 * NS + 400_000_000}, {"onset_ns": 5 * NS + 100_000_000, "end_ns": 6 * NS},      # repeated events
          {"onset_ns": 1 * NS, "end_ns": 1 * NS + 300_000_000},                                                            # inside warm-up
          {"onset_ns": 39 * NS, "end_ns": 41 * NS}]                                                                        # censored at the episode end
    w = SimpleNamespace(events=ev, duration_ns=40 * NS)
    sc = score_episode(w, [5 * NS + 200_000_000], 200.0, 2.0, matched_exposure=True)        # exactly on the deadline
    assert sc.n_eligible == 2 and sc.timely == 1 and sc.missed == 1
    dup = score_episode(w, [5 * NS + 150_000_000, 5 * NS + 180_000_000], 200.0, 2.0, matched_exposure=True)
    assert dup.timely == 2 or (dup.timely == 1 and dup.duplicate >= 1)
    w1 = SimpleNamespace(events=[ev[0]], duration_ns=40 * NS)
    at = score_episode(w1, [5 * NS + 200_000_000], 200.0, 2.0, matched_exposure=True)
    assert at.timely == 1                                                                     # the deadline itself is timely
    late = score_episode(w1, [5 * NS + 200_000_001], 200.0, 2.0, matched_exposure=True)      # one nanosecond after the deadline
    assert late.timely == 0 and late.late == 1


# ----------------------------------------------------------------------------------------- balance and alignment reducers

def _fake_row(seed, ev_ms, trig_b, trig_c):
    mk = lambda tr: [[int(t * 1e6), 0.9, 0.01, k, True] for k, t in enumerate(tr)]
    arm = lambda tr: {"look_ledger": [{"gid": k, "granted": 4} for k in range(len(tr))],
                      "cue_log": [{"n_ticks": 2, "reason": "triggered"} for _ in tr], "scheduler": {"realized_fraction": 0.01},
                      "alarms_ns": []}
    st = {"n_usable_valid": 30, "runs": [[500, 5]], "step_ns": 10_000_000, "warm_ns": 2 * NS}
    return {"seed": seed, "events": [{"onset_ns": int(t * 1e6)} for t in ev_ms], "duration_ns": 40 * NS, "warmup_ns": 2 * NS,
            "cue_traces": {"B": mk(trig_b), "C": mk(trig_c)}, "arms": {"B": arm(trig_b), "C": arm(trig_c)}, "streams": {"recipient": st, "donor": st}}


def test_balance_gate_alignment_histogram_and_zero_rate_is_uninformative():
    rows = [_fake_row(k, [10_000 + 1000 * k], [9_700 + 1000 * k, 20_000], [15_000 + 37 * k, 20_000 + k]) for k in range(20)]
    idx = np.random.default_rng(1).integers(0, 20, size=(200, 20))
    bal = E.balance(rows, idx)
    assert bal["balance_ok"] and abs(bal["gate_relative_difference"]) < 1e-12 and bal["manipulation_informative"]
    al = E.alignment(rows)
    assert al["events"] == 20
    assert al["fraction_of_events_with_trigger_in_minus400_to_0ms"]["B"] == 1.0           # B triggers 300 ms before each onset
    assert al["fraction_of_events_with_trigger_in_minus400_to_0ms"]["C"] < 0.2            # C is misaligned
    uneven = [_fake_row(k, [10_000], [9_700, 12_000, 13_000], [9_700]) for k in range(20)]
    assert not E.balance(uneven, idx)["balance_ok"]
    zero = [_fake_row(k, [10_000], [], []) for k in range(20)]
    bz = E.balance(zero, idx)
    assert not bz["manipulation_informative"] and not bz["balance_ok"]


def test_independent_verifier_agrees_with_primary_reducers_on_a_fixture(tmp_path, th):
    """Run the real engine on four smoke units with the stub forecast model, reduce with the primary code, recount with the
    standalone verifier, and compare. Engineering fixture only: no statement about arm performance is made."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("p5v", ROOT / "scripts" / "p5_independent_verify.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    st = {"root": str(ROOT), "model": StubModel()}
    units = [{"index": i, "recipient_seed": 70010 + i, "donor_seed": 70110 + i} for i in range(4)]
    R.run_units(units, tmp_path / "rec", 1, st, th, R.extra(ROOT))
    rows = [S._read_gz(tmp_path / "rec" / f"seed_{u['recipient_seed']}.json.gz") for u in units]
    tab = E3.event_table(rows, R.ARMS, th)
    for r in rows:
        for x in "ABC":
            stored = v.classes_from_stored(r["arms"][x], len(r["events"]))
            assert stored.count("timely") == r["arms"][x]["score"]["timely"]
    k = 0
    for r in rows:
        for x in "ABC":
            n = len(r["events"])
            assert list(tab["cls"][x][k:k + n]) == v.classes_from_stored(r["arms"][x], n)      # re-scored looks == stored scoring
        k += len(r["events"])
    if len(tab["w"]):
        f = {x: tab["cls"][x] != "timely" for x in "ABC"}
        pa = E.paired(f["A"], f["B"])
        lo, hi = v.newcombe(pa["both_fail"], pa["comparator_fail_candidate_timely"], pa["comparator_timely_candidate_fail"], pa["both_timely"])
        assert abs(100 * lo - pa["ci95_low_pp"]) < 1e-9 and abs(100 * hi - pa["ci95_high_pp"]) < 1e-9
        assert v.mcnemar_two_sided(pa["comparator_fail_candidate_timely"], pa["comparator_timely_candidate_fail"]) == pytest.approx(pa["p_mcnemar_exact"])


def test_dress_rehearsal_reduce_figures_and_independent_verifier_end_to_end(tmp_path, th):
    """The complete analysis path (reducers, tables, figures, standalone verifier) on twelve stub-model engineering units
    written to a temporary evidence tree, so that no analysis code is exercised for the first time on the locked records."""
    import csv
    import importlib.util
    spec = importlib.util.spec_from_file_location("p5v", ROOT / "scripts" / "p5_independent_verify.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    st = {"root": str(ROOT), "model": StubModel()}
    units = [{"index": i, "recipient_seed": 70020 + i, "donor_seed": 70120 + i} for i in range(12)]
    rec_dir = tmp_path / "eval" / "records"
    R.run_units(units, rec_dir, 1, st, th, R.extra(ROOT))
    rows = [S._read_gz(rec_dir / f"seed_{u['recipient_seed']}.json.gz") for u in units]
    man = [{**u, "eligible_events": len(r["events"]), "exogenous_hash": r["exogenous_hash"]} for u, r in zip(units, rows)]
    res, tabs = E.analyse_rows(rows, man, th, 1, "dress")
    assert res["identity_V_A_B_eq_V_C_B_plus_V_A_C"]["exact"]
    bad = [k for k, x in res["integrity"].items() if isinstance(x, bool) and not x]
    assert sorted(bad) == ["ok", "target_met"], bad                    # twelve worlds cannot meet the 2,500-world minimum; nothing else fails
    assert res["one_event_sample"] == res["event_bearing_worlds"] and res["verdict"]["primary_table_row"]
    ev = tmp_path / "ev"
    (ev / "manifests").mkdir(parents=True)
    (ev / "results").mkdir()
    for name, rows_ in (("recipient_manifest.csv", [{"index": m["index"], "recipient_seed": m["recipient_seed"], "eligible_events": m["eligible_events"],
                                                      "exogenous_hash": m["exogenous_hash"]} for m in man]),
                        ("donor_pairing_manifest.csv", [{"index": m["index"], "recipient_seed": m["recipient_seed"], "donor_seed": m["donor_seed"]} for m in man])):
        P5.write_csv(ev / "manifests" / name, rows_)
    P5.write_json(tmp_path / "eval" / "raw_manifest.json", {f.name: {"sha256": P5.sha_file(f), "bytes": f.stat().st_size} for f in sorted(rec_dir.glob("seed_*.json.gz"))})
    lock = {"files": {"recipient_manifest": P5.sha_file(ev / "manifests" / "recipient_manifest.csv"),
                      "donor_pairing_manifest": P5.sha_file(ev / "manifests" / "donor_pairing_manifest.csv")},
            "analysis": {"select_salt": P5.SELECT_SALT, "bootstrap_b": P5.BOOT_B, "bootstrap_seed": P5.BOOTSTRAP_NAMESPACE["seed"]}}
    P5.write_json(ev / "lock.json", lock)
    P5.write_json(ev / "results" / "summary.json", res)
    for name, trows in tabs.items():
        P5.write_csv(ev / "results" / f"{name}.csv", trows)
    figs = E.make_figures(res, ev / "figures")
    assert all((ev / "figures" / f).stat().st_size > 5_000 for f in figs["figures"])
    assert (ev / "figures" / "fig1_primary_effects_source.csv").exists() and (ev / "figures" / "fig2_alignment_and_balance_source.csv").exists()
    import sys
    argv = sys.argv
    sys.argv = ["p5v", "--raw", str(rec_dir), "--evidence", str(ev), "--out", str(tmp_path / "verify.json")]
    try:
        rc = v.main()
    finally:
        sys.argv = argv
    report = json.loads((tmp_path / "verify.json").read_text())
    assert rc == 0 and report["all_ok"], [c for c in report["checks"] if not c["ok"]]
    with open(ev / "results" / "per_event.csv", newline="") as f:
        assert sum(1 for r in csv.DictReader(f) if r["selected_primary"] == "True") == res["one_event_sample"]
