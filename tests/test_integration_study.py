"""Study plumbing, scoring reference, resume and report-staleness tests (CPU, offline)."""

from __future__ import annotations

import copy
import gzip
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from isaclab import integration_study as S
from isaclab import verify_dev as V
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"study": {"duration_s": 14.0}}
NS = 1_000_000_000


class HotModel:
    """A forecast that always says 'event soon', to make cue paths observable."""

    def predict(self, x):
        return np.full(len(x), 0.99)


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    out = tmp_path_factory.mktemp("mini")
    state = {"root": str(ROOT), "mode": "CONTROLLED_CUE", "model": HotModel()}
    arms = [S.Arm("A", "glrt_uniform", False),
            S.Arm("B", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0),
            S.Arm("D", "glrt_endpoint", True, placement="horizon", cooldown_ms=0.0),
            S.Arm("S", "glrt_endpoint", True, sham=True, cooldown_ms=0.0, role="sham"),
            S.Arm("P0", "glrt_uniform", False, gap_ms=0.0, role="curve")]
    th = {a.group: 3.0 for a in arms}
    cfg = S.arm_config(ROOT, arms[0], "CONTROLLED_CUE", None, 0.05, SHORT)
    seeds = []
    for s in range(24500, 24700):  # test-only seeds, outside every study cohort
        w = generate_world(s, cfg, "useful")
        if any(2 * NS <= e["onset_ns"] and e["end_ns"] <= w.duration_ns for e in w.events):
            seeds.append(s)
        if len(seeds) == 3:
            break
    assert len(seeds) == 3
    rows = S.run_cohort(seeds, arms, th, out / "run", 1, 0.05, state, extra=SHORT)
    return {"rows": rows, "arms": arms, "th": th, "out": out, "state": state, "seeds": seeds}


def test_seed_plan_is_disjoint_from_every_excluded_range_and_config():
    S.assert_disjoint(ROOT)
    fresh = {s for name in S.FRESH for s in S.seeds_of(name)}
    for a, b in S.SEED_PLAN["excluded"].values():
        assert not fresh & set(range(a, b + 1))


def test_seed_collision_is_rejected(monkeypatch):
    plan = copy.deepcopy(S.SEED_PLAN)
    plan["development_evaluation"] = [11000, 11010]
    monkeypatch.setattr(S, "SEED_PLAN", plan)
    with pytest.raises(RuntimeError):
        S.assert_disjoint()


def test_reference_scorer_agrees_with_production_scorer_on_random_cases():
    rng = np.random.default_rng(7)
    dur, warm, dl = 40 * NS, 2 * NS, 200_000_000
    for _ in range(300):
        events, t = [], warm + int(rng.uniform(0.2, 2.0) * NS)
        while t < dur - 2 * NS and len(events) < 8:
            d = int(rng.uniform(0.4, 1.6) * NS)
            events.append({"onset_ns": t, "end_ns": t + d})
            t += d + int(rng.uniform(1.3, 4.0) * NS)  # generator spacing is >= 1.2 s
        alarms = sorted(int(x) for x in rng.integers(0, dur, size=int(rng.integers(0, 14))))
        world = SimpleNamespace(events=events, duration_ns=dur)
        prod = score_episode(world, alarms, dl / 1e6, warm / NS, matched_exposure=True)
        ref = V.reference_score(events, alarms, dl, warm, dur)
        assert (ref["timely"], ref["late"], ref["missed"], ref["false_alarms"], ref["n_eligible"]) == \
            (prod.timely, prod.late, prod.missed, prod.false_alarms, prod.n_eligible)
        assert abs(ref["idle_s"] - prod.idle_s) < 1e-9


def test_reference_scorer_censors_warmup_and_drops_events_cut_by_the_episode_end():
    ev = [{"onset_ns": 1 * NS, "end_ns": 2 * NS}]       # before warm-up: not eligible
    assert V.reference_score([], [int(0.5 * NS)], 200_000_000, 2 * NS, 40 * NS)["false_alarms"] == 0
    world = SimpleNamespace(events=ev, duration_ns=40 * NS)
    assert score_episode(world, [], 200, 2.0).n_eligible == 0


def test_refractory_replay_is_independent_of_the_stored_alarms():
    looks = [[1 * NS, 5.0, 6, "ok"], [1_200_000_000, 6.0, 6, "ok"], [2_100_000_000, 7.0, 6, "ok"],
             [3 * NS, None, 2, "insufficient_samples"], [4 * NS, 1.0, 6, "ok"]]
    assert V.reference_alarms(looks, 4.0) == [1 * NS, 2_100_000_000]
    assert S._alarm_times(looks, 4.0) == [1 * NS, 2_100_000_000]


def test_a_stationary_world_has_no_events():
    cfg = load_config(ROOT / S.CONFIG_REL, overrides={"robot": {"stationary": True}})
    w = generate_world(24600, cfg, "useful")
    assert w.events == []


def test_resume_reuses_complete_worlds_and_recomputes_interrupted_or_stale_ones(mini, tmp_path):
    arms, th, state, seeds = mini["arms"], mini["th"], mini["state"], mini["seeds"]
    d = tmp_path / "run"
    first = S.run_cohort(seeds, arms, th, d, 1, 0.05, state, extra=SHORT)
    files = sorted(d.glob("seed_*.json.gz"))
    assert len(files) == 3
    stamp = {f.name: f.stat().st_mtime_ns for f in files}
    # complete files are reused untouched
    again = S.run_cohort(seeds, arms, th, d, 1, 0.05, state, extra=SHORT)
    assert {f.name: f.stat().st_mtime_ns for f in files} == stamp
    assert again == first
    # an interrupted (truncated) write is recomputed, and a stray .tmp is ignored
    raw = files[1].read_bytes()
    files[1].write_bytes(raw[: len(raw) // 2])
    (d / f"seed_{seeds[2]}.json.gz.tmp").write_bytes(b"junk")
    assert S._read_gz(files[1]) is None
    healed = S.run_cohort(seeds, arms, th, d, 1, 0.05, state, extra=SHORT)
    assert healed == first
    assert files[0].stat().st_mtime_ns == stamp[files[0].name]
    # stale thresholds are never reused
    other = {k: v + 1.0 for k, v in th.items()}
    redo = S.run_cohort(seeds, arms, other, d, 1, 0.05, state, extra=SHORT)
    assert all(r["thresholds"] == other for r in redo)


def test_counters_and_ledger_reconcile_in_every_arm(mini):
    for r in mini["rows"]:
        for aid, p in r["arms"].items():
            c, led = p["counters"], p["look_ledger"]
            assert c["n_detector_attempted"] == c["n_detector_invalid"] + c["n_detector_scored"]
            assert c["n_detector_scored"] == c["n_detector_threshold_tested"]
            assert len(p["alarms_ns"]) + c["n_refractory_suppressed"] <= c["n_detector_threshold_tested"]
            assert len(led) == c["n_look_requests"]
            assert sum(L["outcome"] != "expired_at_episode_end" for L in led) == c["n_detector_attempted"]
            assert sum(L["outcome"] == "scored" for L in led) == c["n_detector_scored"]
            for L in led:
                assert L["granted"] + L["shared"] + sum(L["denied"].values()) == L["requested"]


def test_replayed_alarms_equal_engine_alarms_and_scores_match_the_reference(mini):
    for r in mini["rows"]:
        for aid, p in r["arms"].items():
            arm = next(a for a in mini["arms"] if a.id == aid)
            assert V.reference_alarms(p["looks"], mini["th"][arm.group]) == sorted(p["alarms_ns"])
            ref = V.reference_score(r["events"], p["alarms_ns"], r["deadline_ns"], r["warmup_ns"],
                                    r["duration_ns"])
            for k in ("timely", "late", "missed", "false_alarms"):
                assert ref[k] == p["score"][k]


def test_an_inactive_cue_changes_nothing_and_an_active_one_places_looks(mini):
    for r in mini["rows"]:
        assert not any(p["trigger"] for p in r["arms"]["A"]["placements"])
        assert not any(p["trigger"] for p in r["arms"]["P0"]["placements"])
        assert any(p["trigger"] for p in r["arms"]["B"]["placements"])
        assert any(p["trigger"] for p in r["arms"]["S"]["placements"])  # sham fires too


def test_cost_never_exceeds_the_cap_and_requests_reconcile_with_the_bucket(mini):
    for r in mini["rows"]:
        for p in r["arms"].values():
            s = p["scheduler"]
            assert s["realized_fraction"] <= 0.05 + 1e-3
            assert s["used"] + s["reserved_unused"] <= s["granted"]


def test_strict_order_policy_never_books_retroactive_slots(mini):
    for r in mini["rows"]:
        for p in r["arms"].values():
            for L in p["look_ledger"]:
                assert "retroactive" not in L["denied"]


def test_report_numbers_go_stale_when_the_data_change():
    summary = {"tag": "t", "n_evaluation_worlds": 3,
               "arms": [{"arm": "A", "timely": 1, "eligible": 4, "false_alarms": 0, "idle_s": 60.0,
                         "used_slot_fraction_mean": 0.01}],
               "paired": [{"contrast": "B-A", "difference_pp": -5.0, "ci95_pp": [-9.0, -1.0]}]}
    text = V.render_results(summary)
    assert "-5.0 pp" in text
    stale = copy.deepcopy(summary)
    stale["paired"][0]["difference_pp"] = -7.5
    assert V.render_results(stale) != text
    assert V.snippet_current(text, summary) and not V.snippet_current(text, stale)


def test_verify_catches_a_tampered_summary(mini, tmp_path):
    ev = tmp_path / "evidence/integration-20261212/t"
    ev.mkdir(parents=True)
    arms = mini["arms"]
    manifest = {"raw_dir": str(mini["out"] / "run"), "budget_fraction": 0.05}
    (ev / "manifest_before_generation.json").write_text(json.dumps(manifest))
    (mini["out"] / "run").rename(mini["out"] / "evaluation")
    manifest["raw_dir"] = str(mini["out"])
    (ev / "manifest_before_generation.json").write_text(json.dumps(manifest))
    try:
        red = S.reduce_evaluation(mini["rows"], arms, b=200)
        summary = {"tag": "t", "thresholds": mini["th"], "arms": red["reduced"]["arms"],
                   "paired": red["reduced"]["paired"], "n_evaluation_worlds": 3}
        (ev / "summary.json").write_text(json.dumps(summary, default=str))
        (ev / "calibration_map.json").write_text(json.dumps({"arms": [a.__dict__ for a in arms]}))
        S._csv(ev / "per_world.csv", red["worlds"])
        good = V.verify_run(tmp_path, "t")
        assert good["ok"], good["problems"]
        summary["arms"][0]["timely"] += 1
        (ev / "summary.json").write_text(json.dumps(summary, default=str))
        bad = V.verify_run(tmp_path, "t")
        assert not bad["ok"]
    finally:
        (mini["out"] / "evaluation").rename(mini["out"] / "run")


def test_a_wrong_source_hash_is_reported_not_ignored(monkeypatch):
    from isaclab.studies import doctor
    monkeypatch.setenv("ISAC_TREE_HASH", "0" * 64)
    assert doctor(ROOT, load_config())["source_tree_match"] is False
    monkeypatch.setenv("ISAC_TREE_HASH", "")
    assert doctor(ROOT, load_config())["source_tree_match"] is False


def test_fallback_phase_is_random_per_world_shared_by_paired_arms_and_can_be_disabled():
    from isaclab.policies import build_policy
    cfgs = {a.id: S.arm_config(ROOT, a, "CONTROLLED_CUE", 3.0, 0.05)
            for a in (S.Arm("A", "glrt_uniform", False), S.Arm("B", "glrt_uniform", True),
                      S.Arm("D", "glrt_endpoint", True))}
    phase = {}
    for aid, arm in (("A", "glrt_uniform"), ("B", "glrt_uniform"), ("D", "glrt_endpoint")):
        comms = aid != "A"
        phase[aid] = [build_policy(arm, cfgs[aid], seed=s, comms_enabled=comms).phase_ns
                      for s in (24700, 24701, 24702, 24703)]
    assert phase["A"] == phase["B"] == phase["D"]          # paired arms share the phase
    assert len(set(phase["A"])) == 4                       # but worlds differ
    span = 180e6 + 66e6
    assert all(0 <= p < span for p in phase["A"])
    off = S.arm_config(ROOT, S.Arm("A", "glrt_uniform", False), "CONTROLLED_CUE", 3.0, 0.05,
                       {"detector": {"fallback_random_phase": False}})
    assert build_policy("glrt_uniform", off, seed=24700, comms_enabled=False).phase_ns == 0


def test_no_look_before_the_phase_and_the_cadence_is_the_max_gap_after(mini):
    for r in mini["rows"]:
        d = [L["decision_ns"] for L in r["arms"]["A"]["look_ledger"]]
        assert d and d[0] >= 0
        gaps = np.diff(d)
        assert gaps.min() >= 180_000_000  # completion + max gap; never earlier


def test_aliasing_diagnostic_flags_a_locked_cadence_and_not_a_random_one():
    rng = np.random.default_rng(3)
    def world(first):
        led = [{"decision_ns": first + k * 250_000_000} for k in range(10)]
        return led
    locked, loose = [], []
    for i in range(80):
        onset = 3_100_000_000 + int(rng.integers(-10_000_000, 10_000_000))
        locked.append({"events": [{"onset_ns": onset}], "arms": {"A": {"look_ledger": world(0)}}})
        loose.append({"events": [{"onset_ns": onset}],
                      "arms": {"A": {"look_ledger": world(int(rng.integers(0, 250_000_000)))}}})
    a = S.aliasing_diagnostic(locked, ["A"])[0]
    b = S.aliasing_diagnostic(loose, ["A"])[0]
    assert a["onset_phase_resultant"] > 0.6 and a["rayleigh_p_approx"] < 1e-6
    assert b["onset_phase_resultant"] < 0.3
