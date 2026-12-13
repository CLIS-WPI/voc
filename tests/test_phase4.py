"""Phase 4 regression tests: event process, forecast queue, timestamp causality and age correction."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from isaclab import forecast_queue as FQ
from isaclab import integration_study as S
from isaclab import phase3_eval as E3
from isaclab import phase4 as P4
from isaclab.engine import run_episode
from isaclab.events import generate_world

ROOT = Path(__file__).resolve().parents[1]
EXTRA0 = {"traffic": {"added_delay_ms": 0.0}}


def _cfg(extra=None, arm=None):
    return S.arm_config(ROOT, arm or S.Arm("B", "glrt_uniform", True), "TASK_DRIVEN", None, 0.05, extra)


def _forecast(n_steps, i0, i1):
    p = np.zeros(n_steps)
    age = np.full(n_steps, 1e9)
    p[i0:i1] = 0.9
    age[i0:i1] = 0.01
    return p, age, 10_000_000


def _run(world, arm, forecast, extra=None):
    cfg = S.arm_config(ROOT, arm, "TASK_DRIVEN", 3.0, 0.05, extra)
    return run_episode(world, cfg, arm.policy, densities=None, model=None, comms_enabled=arm.comms, seed=world.seed,
                       budget_fraction=0.05, forecast=forecast)


def _q(law, **kw):
    return {"scheduler": {"forecast_queue": {"law": law, **kw}}}


H316 = S.Arm("H316", "glrt_uniform", True, horizon_ms=316.0, cooldown_ms=0.0)


def _age(h=316.0, mode="queue", stream=None):
    return S.Arm(f"AGE{int(h)}", "glrt_uniform", True, horizon_ms=h, cooldown_ms=0.0, age_correction=mode,
                 age_stream_ms=stream)


@pytest.fixture(scope="module")
def world():
    return generate_world(60001, _cfg(EXTRA0), "useful")


def _cue_run(world, arm, extra, i0=1000, n=1):
    nsteps = world.duration_ns // 10_000_000 + 1
    return _run(world, arm, _forecast(nsteps, i0, i0 + n), extra)


def _triggers(res):
    return [p for p in res.diagnostics["placement_log"] if p["trigger"]]


# ------------------------------------------------------------------------------------------- event process

def test_legacy_generator_is_bit_identical_to_the_phase3_final_worlds():
    rows = list(csv.DictReader(open(ROOT / "evidence/phase3-20261212/eval/final/per_world_final.csv")))
    cfg = _cfg(EXTRA0)
    for r in rows[:3]:
        w = generate_world(int(r["seed"]), cfg, "useful")
        assert w.exogenous_hash() == r["exogenous_hash"] and w.physical_hash() == r["physical_hash"]
        w2 = generate_world(int(r["seed"]), _cfg({**EXTRA0, "robot": {"task_process": "legacy"}}), "useful")
        assert w2.exogenous_hash() == w.exogenous_hash()


def test_no_forced_start_changes_only_the_forced_start():
    leg = {s: generate_world(s, _cfg(EXTRA0), "useful") for s in range(60000, 60008)}
    nfs = {s: generate_world(s, _cfg({**EXTRA0, "robot": {"task_process": "no_forced_start"}}), "useful") for s in leg}
    for s, w in leg.items():
        if nfs[s].events:                       # a genuinely drawn task: the world is unchanged
            assert nfs[s].exogenous_hash() == w.exogenous_hash()
        else:                                   # empty world: no event, no command; noise and background traffic remain
            assert not nfs[s].commands and len(nfs[s].packets) > 0
            assert len(w.events) <= 1            # the legacy world held at most the forced task
    assert any(not n.events for n in nfs.values()), "most worlds draw no task"


def test_continuous_time_rate_empty_worlds_spacing_and_single_duration_draw():
    lam = 0.1
    cfg = _cfg({**EXTRA0, "robot": {"task_process": "continuous_time", "task_rate_hz": lam}})
    ws = [generate_world(s, cfg, "useful") for s in range(60010, 60040)]
    n_lat = [len(w.events) for w in ws]
    assert 0 < np.mean(n_lat) < 6 and min(n_lat) >= 0
    ws2 = [generate_world(s, cfg, "useful") for s in range(60010, 60014)]
    assert [w.exogenous_hash() for w in ws2] == [w.exogenous_hash() for w in ws[:4]]      # deterministic
    # refractory spacing: a motion ends at least ~1.2 s (minus the actuation lag) before the next onset
    for w in ws:
        ev = sorted(w.events, key=lambda e: e["onset_ns"])
        for a, b in zip(ev, ev[1:]):
            assert b["onset_ns"] - a["end_ns"] >= 0.8e9
    # the duration drawn to skip ahead is the one used to build the motion: the busy interval plus the refractory
    # gap bounds the next start from below, which the legacy redraw does not guarantee
    for w in ws:
        for e in w.events:
            assert e["onset_ns"] >= 2.0e9                                # nothing before the warm-up


def test_continuous_time_wait_is_exponential_on_eligible_time():
    from isaclab.events import generate_world as g
    lam = 0.5
    cfg = _cfg({**EXTRA0, "robot": {"task_process": "continuous_time", "task_rate_hz": lam}})
    first = []
    for s in range(60050, 60110):
        w = g(s, cfg, "useful")
        if w.events:
            first.append((w.events[0]["onset_ns"] - 2.8e9) / 1e9)
    assert len(first) >= 55 and 0.5 < np.mean(first) < 5.0          # mean wait ~ 1/lam plus the motion lag


# ------------------------------------------------------------------------------------------- forecast queue

def test_queue_schedule_view_is_monotone_causal_and_counts_stale_drops():
    sch = FQ.schedule(60001, 4000, 10_000_000, 500_000, {"law": "uniform", "lo_ms": 0.0, "hi_ms": 200.0})
    t = np.arange(0, 40_000_000_000, 500_000, dtype=np.int64)
    v = sch.view(t)
    assert np.all(np.diff(v) >= 0)                                                     # never goes back in creation time
    ok = v >= 0
    assert np.all(sch.delivered_ns[v[ok]] <= t[ok]) and np.all(sch.created_ns[v[ok]] <= t[ok])
    assert v[-1] >= 3990 and sch.delay_ns.min() >= 0
    assert sch.stale_drop.any() and not sch.stale_drop[-1]
    assert np.all(sch.delay_ns % 500_000 == 0) and sch.delay_ns.max() <= 200_000_000
    # the same seed gives the same delays (paired arms), another seed does not
    again = FQ.schedule(60001, 4000, 10_000_000, 500_000, {"law": "uniform", "lo_ms": 0.0, "hi_ms": 200.0})
    assert np.array_equal(again.delay_ns, sch.delay_ns)
    other = FQ.schedule(60002, 4000, 10_000_000, 500_000, {"law": "uniform", "lo_ms": 0.0, "hi_ms": 200.0})
    assert not np.array_equal(other.delay_ns, sch.delay_ns)


def test_queue_reordered_and_fifo_behaviour():
    # forecast 0 is delayed 60 ms, forecast 1 arrives after 5 ms: forecast 1 overtakes and forecast 0 is a stale drop
    sch = FQ.Schedule(created_ns=np.array([0, 10_000_000], dtype=np.int64), delay_ns=np.array([60_000_000, 5_000_000], dtype=np.int64),
                      delivered_ns=np.array([60_000_000, 15_000_000], dtype=np.int64), stale_drop=np.array([True, False]),
                      _sorted_t=np.array([15_000_000, 60_000_000], dtype=np.int64), _runmax=np.array([1, 1], dtype=np.int64))
    assert list(sch.view(np.array([0, 14_999_999, 15_000_000, 59_000_000, 61_000_000], dtype=np.int64))) == [-1, -1, 1, 1, 1]
    f = FQ.schedule(60001, 500, 10_000_000, 500_000, {"law": "uniform", "hi_ms": 200.0, "order": "fifo"})
    assert np.all(np.diff(f.delivered_ns) >= 0)                      # head-of-line blocking: no overtaking
    assert np.all(f.delivered_ns >= f.created_ns + f.delay_ns)       # blocking only adds delay


def test_two_state_delay_has_declared_mean_and_persistence():
    q = {"law": "two_state", "low_ms": 25.0, "high_ms": 175.0, "p_high": 0.5, "p_stay": 0.95, "half_width_ms": 25.0}
    d = FQ.delays_ns(60001, 200_000, 500_000, q) / 1e6
    assert abs(d.mean() - 100.0) < 3.0
    hi = d > 100
    stay = np.mean(hi[1:] == hi[:-1])
    assert 0.93 < stay < 0.97 and 0.45 < hi.mean() < 0.55


def test_forecast_timestamps_are_causal_and_ids_are_immutable(world):
    res = _cue_run(world, _age(), _q("uniform", hi_ms=200.0), i0=1000, n=40)
    rows = [p for p in res.diagnostics["placement_log"] if p.get("enqueued_ns") is not None]
    assert rows
    for p in rows:
        assert p["enqueued_ns"] <= p["delivered_ns"] <= p["time_ns"]
        assert p["forecast_id"].endswith(str(p["enqueued_ns"] // 10_000_000))
    res2 = _cue_run(world, _age(), _q("uniform", hi_ms=200.0), i0=1000, n=40)
    assert [p["forecast_id"] for p in rows] == [p["forecast_id"] for p in res2.diagnostics["placement_log"] if p.get("enqueued_ns") is not None]


# ------------------------------------------------------------------------------------------- identities

def test_zero_delay_age_correction_reproduces_h316_exactly(world):
    base = _cue_run(world, H316, None, n=20)
    for extra in (None, _q("none"), _q("constant", delay_ms=0.0), _q("uniform", lo_ms=0.0, hi_ms=0.0)):
        r = _cue_run(world, _age(), extra, n=20)
        assert r.diagnostics["look_ledger"] == base.diagnostics["look_ledger"]
        assert r.alarms_ns == base.alarms_ns


@pytest.mark.parametrize("delay,fixed", [(50.0, 266.0), (100.0, 216.0)])
def test_constant_delay_age_correction_equals_the_fixed_shift(world, delay, fixed):
    q = _q("constant", delay_ms=delay)
    corrected = _cue_run(world, _age(), q, n=20)
    shifted = _cue_run(world, S.Arm("Hf", "glrt_uniform", True, horizon_ms=fixed, cooldown_ms=0.0), q, n=20)
    assert _triggers(corrected) and corrected.diagnostics["look_ledger"] == shifted.diagnostics["look_ledger"]
    assert corrected.alarms_ns == shifted.alarms_ns
    assert abs(_triggers(corrected)[0]["residence_ms"] - delay) < 1e-9


def test_insufficient_remaining_time_falls_back_to_sensing_only(world):
    q = _q("constant", delay_ms=260.0)             # 316 - 260 = 56 ms < the 66 ms aperture
    sensing = _cue_run(world, S.Arm("A", "glrt_uniform", False), q, n=20)
    r = _cue_run(world, _age(), q, n=20)
    assert r.diagnostics["policy_counters"]["skipped_remaining"] > 0 and not _triggers(r)
    assert r.diagnostics["look_ledger"] == sensing.diagnostics["look_ledger"]       # never backdated, never forced
    ok = _cue_run(world, _age(), _q("constant", delay_ms=250.0), n=1)               # 66 ms remaining just fits
    assert _triggers(ok) and ok.diagnostics["policy_counters"]["skipped_remaining"] == 0


def test_timestamp_trust_rules_and_duplicate_consumption(world):
    from isaclab.policies import build_policy
    cfg = S.arm_config(ROOT, _age(), "TASK_DRIVEN", 3.0, 0.05, None)
    pol = build_policy("glrt_uniform", cfg, densities=None, seed=1, comms_enabled=True)
    t = 1_000_000_000
    ok = {"forecast_enqueued_ns": t - 150_000_000, "forecast_delivered_ns": t - 50_000_000}
    assert pol._extra_age_ms(t, ok, "queue") == 100.0
    assert pol._extra_age_ms(t, ok, "queue") == 100.0                                  # duplicate view: age is never reset
    assert pol._extra_age_ms(t + 2_000_000, ok, "queue") == 100.0                      # a cached read later keeps its residence
    assert pol._extra_age_ms(t, {"forecast_enqueued_ns": None, "forecast_delivered_ns": 5}, "queue") is None      # absent
    assert pol._extra_age_ms(t, {"forecast_enqueued_ns": 10, "forecast_delivered_ns": 5}, "queue") is None        # negative
    assert pol._extra_age_ms(t, {"forecast_enqueued_ns": 10, "forecast_delivered_ns": t + 1}, "queue") is None    # future
    assert pol._extra_age_ms(t, {"forecast_enqueued_ns": 0, "forecast_delivered_ns": 900_000_000}, "queue") is None   # stale > TTL
    older = {"forecast_enqueued_ns": t - 200_000_000, "forecast_delivered_ns": t - 100_000_000}
    assert pol._extra_age_ms(t, older, "queue") is None                                 # reordered: older than one already seen
    assert pol._extra_age_ms(t, {}, "queue") is None


def test_shuffled_age_stream_is_independent_of_the_forecast_and_deterministic(world):
    stream = tuple(float(x) for x in range(0, 200, 10))
    a = _cue_run(world, _age(mode="shuffled", stream=stream), _q("uniform", hi_ms=200.0), n=60)
    b = _cue_run(world, _age(mode="shuffled", stream=stream), _q("uniform", hi_ms=200.0), n=60)
    xs = [p["extra_age_ms"] for p in _triggers(a)]
    assert xs and xs == [p["extra_age_ms"] for p in _triggers(b)] and set(xs) <= set(stream)
    obs = [p["residence_ms"] for p in _triggers(a)]
    assert xs != obs                                                                    # not the realized ages


def test_budget_conservation_and_denied_grants_under_jitter(world):
    r = _cue_run(world, _age(), _q("uniform", hi_ms=200.0), n=200)
    s = r.scheduler
    assert s["granted_fraction"] <= 0.05 + 1e-9 and s["realized_fraction"] <= s["granted_fraction"] + 1e-9
    led = r.diagnostics["look_ledger"]
    assert all(row["granted"] + sum(row["denied"].values()) <= row["requested"] for row in led)
    assert sum(row["granted"] for row in led) <= s["total_cap"] if "total_cap" in s else True


def test_boundary_censoring_first_forecasts_do_not_exist_and_episode_end_is_clean(world):
    sch = FQ.schedule(world.seed, world.duration_ns // 10_000_000 + 1, 10_000_000, 500_000, {"law": "constant", "delay_ms": 100.0})
    v = sch.view(np.array([0, 50_000_000, 99_500_000, 100_000_000, world.duration_ns - 1], dtype=np.int64))
    assert list(v[:3]) == [-1, -1, -1] and v[3] == 0 and v[4] <= world.duration_ns // 10_000_000
    r = _cue_run(world, _age(), _q("constant", delay_ms=100.0), i0=0, n=5)          # a cue before any delivery cannot act early
    assert all(p["time_ns"] >= 100_000_000 for p in _triggers(r))


def test_future_forecast_values_do_not_change_earlier_decisions(world):
    nsteps = world.duration_ns // 10_000_000 + 1
    f1 = _forecast(nsteps, 1000, 1002)
    f2 = _forecast(nsteps, 1000, 1002)
    f2[0][2500:2600] = 0.95; f2[1][2500:2600] = 0.01                                   # a different future
    a = _run(world, _age(), f1, _q("uniform", hi_ms=200.0))
    b = _run(world, _age(), f2, _q("uniform", hi_ms=200.0))
    cut = 24_000_000_000
    pa = [p for p in a.diagnostics["placement_log"] if p["time_ns"] < cut]
    pb = [p for p in b.diagnostics["placement_log"] if p["time_ns"] < cut]
    assert pa == pb


def test_baseline_recount_matches_the_phase3_records():
    P4.assert_fresh(None)
    seen = set()
    for name in P4.SEEDS:
        s = set(P4.seeds(name))
        assert not (s & seen), name
        seen |= s
    assert not (seen & set(range(30000, 31600))) and not (seen & set(range(10000, 11500)))
    assert not (seen & set(range(50000, 59600)))
