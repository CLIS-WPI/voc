"""Phase 2: intervention-ready traffic, lead audit, drift model and compensation (CPU, offline).

All worlds use test-only seeds (24500+), outside every study cohort.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from isaclab import integration_study as S
from isaclab import lead_audit as LA
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.glrt import OFFSET_GRID_HZ, score_glrt
from isaclab.radio import RadioConfig, RadioLink

ROOT = Path(__file__).resolve().parents[1]
NS = 1_000_000_000
MS = 1_000_000
SHORT = {"study": {"duration_s": 14.0}}


class HotModel:
    """A forecast that always says 'event soon'."""

    def predict(self, x):
        return np.full(len(x), 0.99)


class CountModel:
    """A forecast that depends on the causal packet-count feature (25 ms window)."""

    def predict(self, x):
        return np.where(np.atleast_2d(x)[:, 0] >= 2.0, 0.9, 0.05)


def _cfg(**traffic):
    extra = {"study": {"duration_s": 14.0},
             "traffic": {"stream_version": 2, **traffic}}
    return S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE", None, 0.05, extra)


def _seed_with_events(n=1):
    cfg = _cfg()
    out = []
    for s in range(24500, 24800):
        w = generate_world(s, cfg, "useful")
        if sum(1 for e in w.events if 2 * NS <= e["onset_ns"] and e["end_ns"] <= w.duration_ns) >= 1:
            out.append(s)
        if len(out) == n:
            return out if n > 1 else out[0]
    raise AssertionError("no test seed with events")


def _packets(world, kind):
    return [(p, m) for p, m in zip(world.packets, world.packet_meta) if m["kind"] == kind]


# ------------------------------------------------------------------ traffic streams

def test_legacy_stream_is_default_and_carries_provenance():
    cfg = S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE", None, 0.05, SHORT)
    s = _seed_with_events()
    w = generate_world(s, cfg, "useful")
    assert len(w.packet_meta) == len(w.packets)
    assert {m["kind"] for m in w.packet_meta} <= {"idle", "cue_burst", "false_cue", "background"}
    # provenance is not part of the exogenous identity
    h = w.exogenous_hash()
    w2 = copy.copy(w)
    w2.packet_meta = []
    assert w2.exogenous_hash() == h


def test_lead_shift_is_a_pure_time_shift_of_the_cue_burst_only():
    s = _seed_with_events()
    w0 = generate_world(s, _cfg(lead_ms=100.0), "useful")
    w1 = generate_world(s, _cfg(lead_ms=0.0), "useful")
    b0, b1 = _packets(w0, "cue_burst"), _packets(w1, "cue_burst")
    assert len(b0) == len(b1) > 0
    key = lambda p: (p["length_bytes"], p["direction"], p["protocol"])
    by_event = lambda L: sorted(L, key=lambda pm: (pm[1]["event"], pm[0]["observed_ns"]))
    for (p0, m0), (p1, m1) in zip(by_event(b0), by_event(b1)):
        assert m0["event"] == m1["event"] and key(p0) == key(p1)
        assert p0["observed_ns"] - p1["observed_ns"] == -100 * MS
        assert p0["available_ns"] - p1["available_ns"] == -100 * MS
    # nothing else moves with the lead
    for kind in ("idle", "false_cue", "background"):
        a = sorted((p["observed_ns"], p["available_ns"], p["length_bytes"]) for p, _ in _packets(w0, kind))
        b = sorted((p["observed_ns"], p["available_ns"], p["length_bytes"]) for p, _ in _packets(w1, kind))
        assert a == b
    # the event record itself is unchanged
    assert [(e["onset_ns"], e["end_ns"]) for e in w0.events] == [(e["onset_ns"], e["end_ns"]) for e in w1.events]


def test_reliability_thinning_is_nested_and_leaves_other_processes_alone():
    s = _seed_with_events()
    ev = {r: {m["event"] for _, m in _packets(generate_world(s, _cfg(cue_reliability=r), "useful"), "cue_burst")}
          for r in (0.0, 0.25, 0.5, 0.75, 1.0)}
    assert ev[0.0] == set()
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)):
        assert ev[lo] <= ev[hi]
    full = generate_world(s, _cfg(cue_reliability=1.0), "useful")
    none = generate_world(s, _cfg(cue_reliability=0.0), "useful")
    for kind in ("idle", "false_cue", "background"):
        assert sorted(p["observed_ns"] for p, _ in _packets(full, kind)) == \
               sorted(p["observed_ns"] for p, _ in _packets(none, kind))
    # the exogenous world (motion, events) is identical
    assert full.physical_hash() == none.physical_hash()
    assert full.exogenous_hash() != none.exogenous_hash()   # the packet stream does differ


def test_false_cue_multiplier_is_nested_and_event_bursts_do_not_change():
    s = _seed_with_events()
    fb = {m: {mm["burst"] for _, mm in _packets(generate_world(s, _cfg(false_cue_multiplier=m), "useful"), "false_cue")}
          for m in (0.0, 1.0, 2.0)}
    assert fb[0.0] == set() and fb[0.0] <= fb[1.0] <= fb[2.0]
    a = generate_world(s, _cfg(false_cue_multiplier=0.0), "useful")
    b = generate_world(s, _cfg(false_cue_multiplier=2.0), "useful")
    assert sorted(p["observed_ns"] for p, _ in _packets(a, "cue_burst")) == \
           sorted(p["observed_ns"] for p, _ in _packets(b, "cue_burst"))


def test_added_delay_moves_only_availability_and_readiness():
    s = _seed_with_events()
    a = generate_world(s, _cfg(added_delay_ms=0.0), "useful")
    b = generate_world(s, _cfg(added_delay_ms=50.0), "useful")
    assert len(a.packets) == len(b.packets)
    for p, q in zip(a.packets, b.packets):
        assert q["observed_ns"] == p["observed_ns"] and q["length_bytes"] == p["length_bytes"]
        assert q["available_ns"] == p["available_ns"] + 50 * MS
        assert q["feature_ready_ns"] == p["feature_ready_ns"] + 50 * MS
        assert q["observed_ns"] <= q["available_ns"] <= q["feature_ready_ns"]


def test_stream_v2_is_refused_outside_the_controlled_useful_cue():
    cfg = _cfg()
    with pytest.raises(ValueError):
        generate_world(24500, cfg, "delayed")


# ------------------------------------------------------------------ lead rows

def test_world_cue_rows_cover_eligible_events_missing_cues_and_late_cues():
    s = _seed_with_events()
    warm = 2 * NS
    # lead -100 ms: the cue burst starts after onset -> late (negative input lead)
    w = generate_world(s, _cfg(lead_ms=-100.0, cue_reliability=1.0), "useful")
    rows = LA.world_cue_rows(w, warm)
    assert rows and all(r["n_assoc_packets"] > 0 for r in rows)
    late = [r for r in rows if r["input_lead_ns"] < 0]
    assert late, "a -100 ms lead must give late cues"
    assert all(r["actionable_tick_ns"] % LA.FORECAST_STEP_NS == 0 for r in rows)
    assert all(r["actionable_lead_ns"] <= r["input_lead_ns"] for r in rows)
    # no cue at all: missing is missing, not a lead of zero
    w0 = generate_world(s, _cfg(cue_reliability=0.0), "useful")
    rows0 = LA.world_cue_rows(w0, warm)
    assert all(r["first_ready_ns"] is None and r["input_lead_ns"] is None for r in rows0)
    av = LA.lead_availability(rows0, "input_lead_ns")
    assert all(a["events_at_least"] == 0 and a["events_all"] == len(rows0)
               for a in av if a["at_least_ms"] != "quantiles")


def test_lead_availability_keeps_missing_events_in_the_denominator():
    rows = [{"input_lead_ns": 120 * MS}, {"input_lead_ns": 40 * MS}, {"input_lead_ns": None},
            {"input_lead_ns": -10 * MS}]
    av = {a["at_least_ms"]: a for a in LA.lead_availability(rows, "input_lead_ns")}
    assert av[50]["fraction_of_all_eligible"] == 0.25
    assert av[50]["fraction_of_those_with_a_cue"] == pytest.approx(1 / 3)
    assert av[0]["events_at_least"] == 2 and av[0]["events_all"] == 4


def test_duplicate_vintages_use_the_first_feature_ready_packet():
    # An event with several packets: the usable lead is set by the earliest feature-ready one.
    s = _seed_with_events()
    w = generate_world(s, _cfg(lead_ms=100.0), "useful")
    rows = LA.world_cue_rows(w, 2 * NS)
    for r in rows:
        idx = LA._associated(w, r["truth_index"])
        assert r["first_ready_ns"] == min(w.packets[i]["feature_ready_ns"] for i in idx)


def test_provenance_ignores_unrelated_bursts_and_external_motion_is_missing_in_task_driven():
    cfg = S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "TASK_DRIVEN", None, 0.05, SHORT)
    n_ext = n_all = 0
    for s in range(24500, 24560):
        w = generate_world(s, cfg, "useful")
        for r in LA.world_cue_rows(w, 2 * NS):
            n_all += 1
            if r["external"]:
                n_ext += 1
                assert r["n_assoc_packets"] == 0       # no command -> no cue, never borrowed
    assert n_all > 0


# ------------------------------------------------------------------ audit on real episodes

@pytest.fixture(scope="module")
def mini_v2(tmp_path_factory):
    out = tmp_path_factory.mktemp("p2")
    arms = [S.Arm("A", "glrt_uniform", False),
            S.Arm("B", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0),
            S.Arm("S", "glrt_uniform", True, sham=True, placement="immediate", cooldown_ms=0.0, role="sham")]
    th = {a.group: 3.0 for a in arms}
    seeds = _seed_with_events(2)
    extra = {"study": {"duration_s": 14.0}, "traffic": {"stream_version": 2, "lead_ms": 100.0}}
    state = {"root": str(ROOT), "mode": "CONTROLLED_CUE", "model": HotModel()}
    rows = S.run_cohort(seeds, arms, th, out / "run", 1, 0.05, state, extra=extra)
    return rows, arms


def test_run_rows_carry_the_audit_inputs_and_gids_link_placements_to_the_ledger(mini_v2):
    rows, _ = mini_v2
    for r in rows:
        assert "cue_rows" in r and "bursts" in r and "false_bursts" in r
        for arm_id, a in r["arms"].items():
            gids = {L["gid"] for L in a["look_ledger"]}
            for p in a["placements"]:
                if p.get("gid") is not None:
                    assert p["gid"] in gids
            for L in a["look_ledger"]:
                assert L["sample_times_ns"] == sorted(L["sample_times_ns"])
                assert set(L["sample_times_ns"]) <= set(L["granted_ns"])


def test_event_rows_partition_into_one_path_and_cue_disabled_arm_has_no_triggers(mini_v2):
    rows, arms = mini_v2
    for r in rows:
        for arm in arms:
            ev, stream = LA.arm_event_rows(r["cue_rows"], r["false_bursts"], arm.id, arm.comms,
                                           arm.sham, r["arms"][arm.id], r["deadline_ns"], r["seed"])
            assert len(ev) == len(r["cue_rows"])
            assert all(x["path"] in LA.PATH_ORDER + ("cue_disabled",) for x in ev)
            c = LA.path_counts(ev)
            assert sum(c[f"path_{p}"] for p in LA.PATH_ORDER + ("cue_disabled",)) == c["eligible_events"]
            assert c["timely"] + c["failed"] == c["eligible_events"]
            if not arm.comms:
                assert all(x["path"] == "cue_disabled" for x in ev) and not stream
            for x in ev:
                if x["trigger_time_ns"] is not None:
                    assert x["placement_lead_ns"] == x["onset_ns"] - x["trigger_time_ns"]
                    # a trigger is only credited to a cue that was ready by then
                    assert x["first_ready_ns"] <= x["trigger_time_ns"]


def _episode(world, arm, extra, model):
    from isaclab.engine import run_episode
    cfg = S.arm_config(ROOT, arm, "CONTROLLED_CUE", 3.0, 0.05, extra)
    return run_episode(world, cfg, arm.policy, model=model, comms_enabled=arm.comms, seed=world.seed,
                       budget_fraction=0.05)


def test_scheduling_only_arms_do_not_feed_cue_priors_into_the_detector():
    s = _seed_with_events()
    extra = {"study": {"duration_s": 14.0}, "traffic": {"stream_version": 2, "lead_ms": 100.0}}
    w = generate_world(s, S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE",
                                       None, 0.05, extra), "useful")
    B = S.Arm("B", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0)
    res = _episode(w, B, extra, CountModel())
    assert res.detector_updates
    assert all(u["prior_logodds"] == 0.0 for u in res.detector_updates)
    # the statistic of a look depends on its samples only: replay with the cue model swapped
    res2 = _episode(w, B, extra, HotModel())
    z1 = {u["time_ns"]: u["z"] for u in res.detector_updates}
    for u in res2.detector_updates:
        if u["time_ns"] in z1:          # identical look timing -> identical statistic
            assert u["z"] == z1[u["time_ns"]]


def test_actions_before_a_cut_do_not_depend_on_future_packets_labels_or_motion():
    import dataclasses
    s = _seed_with_events()
    extra = {"study": {"duration_s": 14.0}, "traffic": {"stream_version": 2, "lead_ms": 100.0}}
    cfg0 = S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE", None, 0.05, extra)
    w = generate_world(s, cfg0, "useful")
    cut = 8 * NS
    keep = [i for i, p in enumerate(w.packets) if p["observed_ns"] < cut]
    pos = np.array(w.position_m, copy=True)
    pos[int(cut // w.dt_ns):] = 0.0                       # future motion destroyed
    evs = [dict(e, onset_ns=e["onset_ns"] + (400 * MS if e["onset_ns"] >= cut else 0),
                end_ns=e["end_ns"] + (400 * MS if e["onset_ns"] >= cut else 0)) for e in w.events]
    w2 = dataclasses.replace(w, packets=[w.packets[i] for i in keep],
                             packet_meta=[w.packet_meta[i] for i in keep], position_m=pos, events=evs)
    for arm in (S.Arm("B", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0),
                S.Arm("D", "glrt_endpoint", True, placement="horizon", cooldown_ms=0.0),
                S.Arm("A", "glrt_uniform", False)):
        r1, r2 = _episode(w, arm, extra, CountModel()), _episode(w2, arm, extra, CountModel())
        pre = lambda r: [{k: v for k, v in p.items()} for p in r.diagnostics["placement_log"]
                         if p["time_ns"] < cut - NS // 2]
        assert pre(r1) == pre(r2)
        assert [c for c in r1.diagnostics["cue_log"] if c["end_ns"] < cut - NS // 2] == \
               [c for c in r2.diagnostics["cue_log"] if c["end_ns"] < cut - NS // 2]
        assert [a for a in r1.alarms_ns if a < cut - NS // 2] == [a for a in r2.alarms_ns if a < cut - NS // 2]


def _fake_world(events, packets, meta, event_meta=None, duration_ns=14 * NS):
    from types import SimpleNamespace
    return SimpleNamespace(events=events, packets=packets, packet_meta=meta,
                           event_meta=event_meta or [{"external": False, "command_ref": None}] * len(events),
                           duration_ns=duration_ns)


def _pk(obs, ready):
    return {"observed_ns": obs, "available_ns": ready, "feature_ready_ns": ready}


def test_lead_rows_edge_cases_warmup_right_edge_rounding_multiple_and_late():
    ev = [{"onset_ns": 1 * NS, "end_ns": 1 * NS + 300 * MS},          # inside warm-up: not eligible
          {"onset_ns": 5 * NS, "end_ns": 5 * NS + 300 * MS},
          {"onset_ns": 9 * NS, "end_ns": 9 * NS + 300 * MS},
          {"onset_ns": 13 * NS + 900 * MS, "end_ns": 14 * NS + 200 * MS}]   # cut by the episode end
    pk = [_pk(5 * NS - 90 * MS, 5 * NS - 80 * MS + 1),        # event 1: first packet, 1 ns past a grid line
          _pk(5 * NS - 60 * MS, 5 * NS - 50 * MS),            #          a later duplicate vintage
          _pk(9 * NS + 20 * MS, 9 * NS + 30 * MS)]            # event 2: arrives after onset (late)
    meta = [{"kind": "cue_burst", "event": 1}, {"kind": "cue_burst", "event": 1},
            {"kind": "cue_burst", "event": 2}]
    w = _fake_world(ev, pk, meta)
    assert LA.eligible_indices(w, 2 * NS) == [1, 2]
    rows = LA.world_cue_rows(w, 2 * NS)
    assert [r["truth_index"] for r in rows] == [1, 2]
    r1, r2 = rows
    assert r1["n_assoc_packets"] == 2 and r1["first_ready_ns"] == 5 * NS - 80 * MS + 1
    assert r1["input_lead_ns"] == 80 * MS - 1
    assert r1["actionable_tick_ns"] == 5 * NS - 70 * MS            # rounded up to the 10 ms grid
    assert r1["actionable_lead_ns"] == 70 * MS
    assert r2["input_lead_ns"] == -30 * MS and r2["actionable_lead_ns"] == -30 * MS
    # an exact grid time is not pushed to the next tick
    w2 = _fake_world(ev[1:2], [_pk(5 * NS - 90 * MS, 5 * NS - 80 * MS)], [meta[0] | {"event": 0}])
    assert LA.world_cue_rows(w2, 2 * NS)[0]["actionable_tick_ns"] == 5 * NS - 80 * MS


def test_cancelled_command_traffic_is_an_unmatched_cue_not_an_event_cue():
    ev = [{"onset_ns": 5 * NS, "end_ns": 5 * NS + 300 * MS}]
    pk = [_pk(3 * NS, 3 * NS + 10 * MS), _pk(5 * NS - 50 * MS, 5 * NS - 40 * MS),
          _pk(8 * NS, 8 * NS + 10 * MS)]
    meta = [{"kind": "command_window", "command": 0},       # cancelled command: no event
            {"kind": "command_window", "command": 1},       # the command that moved the robot
            {"kind": "false_cue", "burst": 800}]
    w = _fake_world(ev, pk, meta, [{"external": False, "command_ref": 1}])
    rows = LA.world_cue_rows(w, 2 * NS)
    assert rows[0]["n_assoc_packets"] == 1 and rows[0]["input_lead_ns"] == 40 * MS
    kinds = sorted(b["kind"] for b in LA.world_bursts(w))
    assert kinds == ["command_window", "command_window", "false_burst"]
    ext = _fake_world(ev, pk, meta, [{"external": True, "command_ref": None}])
    assert LA.world_cue_rows(ext, 2 * NS)[0]["first_ready_ns"] is None


# ------------------------------------------------------------------ drift

def _link(model, drift, seed=777):
    cfg = load_config(ROOT / S.CONFIG_REL, overrides={"radio": {"drift_hz": drift, "drift_model": model}})
    return RadioLink(RadioConfig.from_cfg(cfg), seed), cfg


def test_legacy_explicit_zero_activates_a_random_default_and_new_models_do_not():
    legacy, _ = _link("legacy", 0.0)
    assert legacy.drift_hz != 0.0
    for model in ("clutter_rotation", "common_lo"):
        link, _ = _link(model, 0.0)
        assert link.drift_hz == 0.0
    # explicit non-zero is honoured by every model, and the legacy stream is unchanged
    assert _link("legacy", 0.5)[0].drift_hz == 0.5
    assert _link("common_lo", 0.5)[0].drift_hz == 0.5
    assert _link("legacy", 0.0, seed=1)[0].drift_hz == _link("legacy", 0.0, seed=1)[0].drift_hz


def test_clutter_rotation_leaves_the_echo_alone_and_common_lo_rotates_both():
    cfg = load_config(ROOT / S.CONFIG_REL, overrides={"study": {"duration_s": 14.0}})
    w = generate_world(_seed_with_events(), cfg, "useful")
    on = next(e["onset_ns"] for e in w.events if e["onset_ns"] > 2 * NS) + 60 * MS
    t = int(on)
    delta = 0.5
    rot = np.exp(2j * np.pi * delta * t / NS)
    y0 = _link("clutter_rotation", 0.0)[0].sample(t, w)
    yc = _link("clutter_rotation", delta)[0].sample(t, w)
    yl = _link("common_lo", delta)[0].sample(t, w)
    lk = _link("common_lo", delta)[0]
    clutter0 = lk.clutter_amp * np.exp(1j * lk.clutter_phase)
    # clutter-only: differs from the stationary-oscillator sample by clutter*(rot-1) exactly
    assert np.allclose(yc - y0, clutter0 * (rot - 1), atol=1e-4)
    # common offset: the difference to the clutter-only model is echo*(rot-1), which is nonzero
    d = yl - yc
    assert np.linalg.norm(d) > 1e-3
    # and the noise (keyed by time) is the same in all three samples
    p = w.position_at_ns(t)
    from isaclab.radio import path_length
    from isaclab.constants import SPEED_OF_LIGHT
    exc = path_length(p, lk.cfg.tx, lk.cfg.rx) - lk.d0
    ph = 2 * np.pi * lk.cfg.fc_hz / SPEED_OF_LIGHT * exc
    echo = lk.echo_amp * np.exp(1j * (ph - 2 * np.pi * lk.freqs * exc / SPEED_OF_LIGHT))
    assert np.allclose(d, echo * (rot - 1), atol=1e-4)


# ------------------------------------------------------------------ compensation

def _tone(n, k, times, freq, amp, clutter=6.0, noise=1.0, seed=0, delta=0.0):
    g = np.random.default_rng(seed)
    y = np.zeros((n, k), dtype=complex)
    for i in range(k):
        c = clutter * np.exp(1j * g.uniform(0, 2 * np.pi))
        e = amp * np.exp(1j * (2 * np.pi * freq * times + g.uniform(0, 2 * np.pi)))
        y[:, i] = (c + e) * np.exp(2j * np.pi * delta * times) \
            + noise * (g.normal(size=n) + 1j * g.normal(size=n)) / np.sqrt(2)
    return y


def test_default_compensation_is_the_original_statistic_bit_for_bit():
    times = np.linspace(0, 0.066, 6)
    y = _tone(6, 64, times, -0.9, 10 ** 0.5, seed=5, delta=0.3)
    a = score_glrt(y, times)
    b = score_glrt(y, times, compensation="none")
    assert (a.value, a.nlp, a.n_usable_bins) == (b.value, b.nlp, b.n_usable_bins)
    with pytest.raises(ValueError):
        score_glrt(y, times, compensation="bogus")


def test_offset_profile_makes_the_null_statistic_insensitive_to_a_common_offset():
    # The profile maximises over a family that contains the uncorrected statistic, so it can
    # only raise a score. What matters is the SHIFT of the null distribution caused by drift:
    # large for the original statistic, small for the profile.
    times = np.linspace(0, 0.066, 6)

    def med(delta, comp):
        v = [score_glrt(_tone(6, 64, times, 0.0, 0.0, seed=s, delta=delta), times,
                        compensation=comp).nlp for s in range(40)]
        return float(np.median(v))

    raw_shift = med(0.5, "none") - med(0.0, "none")
    prof_shift = med(0.5, "offset_profile") - med(0.0, "offset_profile")
    assert raw_shift > 0.5, raw_shift
    assert abs(prof_shift) < 0.25 * raw_shift, (raw_shift, prof_shift)
    # a tone is still found after derotation, whatever the offset
    for delta in (0.0, -0.5, 0.5):
        y = _tone(12, 64, np.linspace(0, 0.066, 12), -9.0, 10 ** 0.5, seed=3, delta=delta)
        s = score_glrt(y, np.linspace(0, 0.066, 12), compensation="offset_profile")
        assert s.reason == "ok" and s.nlp > 10.0, (delta, s)


def test_offset_grid_is_symmetric_and_contains_zero():
    g = np.asarray(OFFSET_GRID_HZ)
    assert g.size == 17 and 0.0 in g and np.allclose(g, -g[::-1])


def test_scheduling_and_looks_do_not_depend_on_the_alarm_threshold():
    """Alarms never feed back, so one stored run can be rescored at any threshold."""
    s = _seed_with_events()
    extra = {"study": {"duration_s": 14.0}, "traffic": {"stream_version": 2, "lead_ms": 100.0}}
    w = generate_world(s, S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE",
                                       None, 0.05, extra), "useful")
    B = S.Arm("B", "glrt_uniform", True, placement="horizon", cooldown_ms=0.0)
    from isaclab.engine import run_episode
    outs = []
    for thr in (1.5, 3.0, 9.0):
        cfg = S.arm_config(ROOT, B, "CONTROLLED_CUE", thr, 0.05, extra)
        r = run_episode(w, cfg, B.policy, model=CountModel(), comms_enabled=True, seed=w.seed,
                        budget_fraction=0.05)
        outs.append(([(u["time_ns"], u["z"]) for u in r.detector_updates],
                     [(p["time_ns"], p.get("start_slot"), p.get("end_slot")) for p in r.diagnostics["placement_log"]]))
    assert outs[0] == outs[1] == outs[2]
    assert outs[0][0]


def test_cue_horizon_override_defaults_to_the_traffic_horizon_and_shifts_the_placement():
    s = _seed_with_events()
    extra = {"study": {"duration_s": 14.0}, "traffic": {"stream_version": 2, "lead_ms": 100.0}}
    w = generate_world(s, S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE",
                                       None, 0.05, extra), "useful")
    from dataclasses import replace
    from isaclab.engine import run_episode

    def starts(arm):
        cfg = S.arm_config(ROOT, arm, "CONTROLLED_CUE", 3.0, 0.05, extra)
        r = run_episode(w, cfg, arm.policy, model=HotModel(), comms_enabled=True, seed=w.seed,
                        budget_fraction=0.05)
        return [p["start_slot"] for p in r.diagnostics["placement_log"] if p["trigger"] and p.get("start_slot") is not None]

    B = S.Arm("B", "glrt_uniform", True, placement="horizon", cooldown_ms=0.0)
    base = starts(B)
    assert base and starts(replace(B, horizon_ms=200.0)) == base          # traffic horizon is 200 ms
    shifted = starts(replace(B, horizon_ms=100.0))
    assert shifted and shifted[0] == base[0] - int(round(0.1 / float(w.slot_duration_ns * 1e-9)))
