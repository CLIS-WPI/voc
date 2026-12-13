"""Hand-constructed unit tests for the audit library (no experiment data, no simulation).

Run inside the project image:  bash evidence/audit-phase4-independent/run_audit.sh -m pytest ...  (see replay.sh).
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_lib as L  # noqa: E402

NS = 1_000_000


def table(fail: dict[str, list[int]], worlds: list[int], n_worlds: int | None = None, onset=None) -> L.EventTable:
    w = np.array(worlds, int)
    e = np.zeros(len(w), int)
    for i in range(len(w)):
        e[i] = int((w[:i] == w[i]).sum())
    on = np.arange(len(w), dtype=float) if onset is None else np.array(onset, float)
    n = (max(worlds) + 1) if n_worlds is None else n_worlds
    return L.EventTable(w, e, on, {k: np.array(v, bool) for k, v in fail.items()}, n, list(range(1000, 1000 + n)))


def rand_table(seed=1, n_worlds=40, per_world=3):
    rng = np.random.default_rng(seed)
    worlds = [w for w in range(n_worlds) for _ in range(per_world)]
    n = len(worlds)
    return table({a: rng.random(n) < p for a, p in (("X", .5), ("Y", .4), ("Z", .3))}, worlds, n_worlds)


# ------------------------------------------------------------------------------------------ sign reversal
def test_sign_reversal_swaps_wins_losses_and_flips_interval():
    t = rand_table()
    idx = L.boot_index(t.W, 7, 2000)
    a, b = L.paired(t, "X", "Y", idx), L.paired(t, "Y", "X", idx)
    assert a["V_pp"] == pytest.approx(-b["V_pp"])
    assert (a["wins"], a["losses"]) == (b["losses"], b["wins"])
    assert a["ci95_low"] == pytest.approx(-b["ci95_high"]) and a["ci95_high"] == pytest.approx(-b["ci95_low"])
    assert a["p_orig_style"] == pytest.approx(b["p_orig_style"])
    assert L.mcnemar_exact(a["wins"], a["losses"]) == L.mcnemar_exact(b["wins"], b["losses"])


def test_V_equals_100_wins_minus_losses_over_events():
    t = table({"C": [1, 1, 0, 0, 1, 0], "K": [0, 1, 1, 0, 0, 0]}, [0, 0, 1, 1, 2, 2])
    r = L.paired(t, "C", "K", L.boot_index(3, 1, 500))
    assert (r["wins"], r["losses"], r["events"]) == (2, 1, 6)
    assert r["V_pp"] == pytest.approx(100 * 1 / 6)


# ------------------------------------------------------------------------------------------ repeated events
def test_repeated_event_rows_are_rejected():
    with pytest.raises(ValueError, match="repeated events"):
        L.EventTable(np.array([0, 0]), np.array([3, 3]), np.array([1., 1.]), {"A": np.array([1, 0], bool)}, 1, [1000])


def test_one_event_per_world_is_earliest_regardless_of_row_order():
    t = table({"A": [1, 0, 1, 0, 1]}, [1, 0, 0, 1, 1], onset=[500, 700, 100, 300, 900])
    m = t.first_event_mask()
    assert m.sum() == 2 and list(np.flatnonzero(m)) == [2, 3]            # world 0 -> onset 100, world 1 -> onset 300


def test_scoring_counts_each_event_once_and_repeated_alarms_do_not_double_count():
    ev = [{"onset_ns": 5_000 * NS, "end_ns": 5_400 * NS}]
    s = L.score(ev, [5_050 * NS, 5_100 * NS, 5_150 * NS], 20_000 * NS)       # three alarms, one event
    assert s["classes"] == ["timely"] and s["false_alarms"] == 0
    s2 = L.score(ev, [5_050 * NS, 12_000 * NS], 20_000 * NS)                  # second alarm is a false alarm
    assert s2["false_alarms"] == 1
    s3 = L.score(ev, [5_300 * NS], 20_000 * NS)                               # after the 200 ms deadline, inside the event
    assert s3["classes"] == ["late"]


def test_alarm_refractory_suppresses_repeats():
    looks = [[3_000 * NS, 9.0], [3_500 * NS, 9.0], [4_001 * NS, 9.0], [5_000 * NS, None]]
    assert L.alarm_times(looks, 5.0) == [3_000 * NS, 4_001 * NS]


# ------------------------------------------------------------------------------------------ missing pairs
def test_missing_pair_is_rejected():
    with pytest.raises(ValueError, match="missing pair"):
        L.EventTable(np.array([0, 1]), np.array([0, 0]), np.array([1., 2.]), {"A": np.array([1, 0], bool), "B": np.array([1], bool)}, 2, [1, 2])
    rows = [{"seed": "1", "arm": "A"}, {"seed": "2", "arm": "A"}, {"seed": "1", "arm": "B"}]
    L.require_complete(rows, [1, 2], "A")
    with pytest.raises(ValueError, match="missing"):
        L.require_complete(rows, [1, 2], "B")
    with pytest.raises(ValueError, match="duplicated"):
        L.require_complete(rows + [{"seed": "1", "arm": "A"}], [1, 2], "A")


# ------------------------------------------------------------------------------------------ empty worlds
def test_empty_worlds_do_not_enter_event_or_world_weighted_estimates():
    t = table({"C": [1, 1, 0], "K": [0, 1, 0]}, [0, 0, 3], n_worlds=6)       # worlds 1, 2, 4, 5 carry no event
    idx = L.boot_index(6, 3, 4000)
    ev, wo = L.paired(t, "C", "K", idx, "event"), L.paired(t, "C", "K", idx, "world")
    assert ev["V_pp"] == pytest.approx(100 * 1 / 3) and ev["event_bearing_worlds"] == 2
    assert wo["V_pp"] == pytest.approx(100 * (0.5 + 0.0) / 2)
    assert ev["empty_resamples"] == int((~np.isin(idx, [0, 3]).any(1)).sum())   # draws with no event-bearing world are dropped, not zeroed


def test_no_events_at_all_is_an_error_not_a_zero():
    t = L.EventTable(np.array([], int), np.array([], int), np.array([]), {"C": np.array([], bool), "K": np.array([], bool)}, 3, [1, 2, 3])
    with pytest.raises(ValueError, match="no eligible events"):
        L.paired(t, "C", "K", L.boot_index(3, 1, 100))


def test_world_without_events_is_scored_as_pure_idle_exposure():
    s = L.score([], [10_000 * NS], 40_000 * NS)
    assert s["n"] == 0 and s["false_alarms"] == 1 and s["idle_s"] == pytest.approx(38.0)   # 40 s minus the 2 s warm-up


# ------------------------------------------------------------------------------------------ bootstrap pairing
def test_bootstrap_resamples_whole_worlds_with_a_common_index_for_both_arms():
    t = table({"C": [1, 1, 0, 0], "K": [0, 0, 0, 0]}, [0, 0, 1, 1])
    idx = np.array([[0, 0], [1, 1], [0, 1]])                                 # explicit draws
    r = L.paired(t, "C", "K", idx)
    # draw 1: world 0 twice -> both events are wins (V=100); draw 2: world 1 twice -> V=0; draw 3: V=50
    assert r["boot_mean"] == pytest.approx(50.0) and r["V_pp"] == pytest.approx(50.0)
    d = L.joint_boot(t, [("C", "K")], idx)[:, 0]
    assert list(d) == pytest.approx([100.0, 0.0, 50.0])


def test_identical_arms_have_a_degenerate_interval_because_pairing_is_preserved():
    t = rand_table()
    t.fail["Y2"] = t.fail["Y"].copy()
    r = L.paired(t, "Y", "Y2", L.boot_index(t.W, 11, 3000))
    assert (r["V_pp"], r["ci95_low"], r["ci95_high"], r["boot_sd"]) == (0.0, 0.0, 0.0, 0.0)


def test_bootstrap_interval_contains_the_estimate_for_a_well_powered_contrast():
    t = rand_table(n_worlds=200)
    r = L.paired(t, "X", "Z", L.boot_index(t.W, 5, 5000))
    assert r["ci95_low"] < r["V_pp"] < r["ci95_high"] and r["ci95_low"] > 0


# ------------------------------------------------------------------------------------------ Holm
def test_holm_known_values_and_monotonicity():
    h = L.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert L.holm({"F1": 0.8980, "F2": 0.0276}) == pytest.approx({"F2": 0.0552, "F1": 0.8980})   # the original two-test family
    assert L.holm({"a": 0.6, "b": 0.7, "c": 0.9})["c"] == 1.0
    p = {k: v for k, v in zip("abcde", [0.2, 0.001, 0.04, 0.5, 0.012])}
    h = L.holm(p)
    order = sorted(p, key=p.get)
    assert [h[k] for k in order] == sorted(h[k] for k in order) and all(h[k] >= p[k] for k in p)


# ------------------------------------------------------------------------------------------ decomposition identity
def test_decomposition_identity_holds_for_the_point_estimate_and_every_draw():
    t = rand_table(seed=9, n_worlds=60)
    idx = L.boot_index(t.W, 21, 3000)
    tot, a, b = (L.paired(t, "X", "Z", idx), L.paired(t, "X", "Y", idx), L.paired(t, "Y", "Z", idx))
    assert tot["V_pp"] == pytest.approx(a["V_pp"] + b["V_pp"], abs=1e-12)
    d = L.joint_boot(t, [("X", "Z"), ("X", "Y"), ("Y", "Z")], idx)
    assert np.nanmax(np.abs(d[:, 0] - d[:, 1] - d[:, 2])) < 1e-12


def test_decomposition_file_identity_if_present():
    f = Path("/audit/baseline_decomposition.csv")
    if not f.exists():
        pytest.skip("decomposition table not generated yet")
    for r in csv.DictReader(open(f)):
        assert float(r["V_N5_vs_cand_pp"]) == pytest.approx(float(r["V_A_vs_cand_pp"]) + float(r["V_baseline_gap_pp"]), abs=1e-7)   # CSV stores 9 decimals
        assert int(r["net_N5_vs_cand"]) == int(r["net_A_vs_cand"]) + int(r["net_baseline_gap"])


# ------------------------------------------------------------------------------------------ determinism
def test_seeded_resampling_is_deterministic_and_seed_sensitive():
    assert (L.boot_index(50, 123, 400) == L.boot_index(50, 123, 400)).all()
    assert not (L.boot_index(50, 123, 400) == L.boot_index(50, 124, 400)).all()
    t = rand_table()
    assert L.signflip_p(t, "X", "Y", 5, 2000) == L.signflip_p(t, "X", "Y", 5, 2000)
    r1 = L.paired(t, "X", "Y", L.boot_index(t.W, 3, 1000))
    r2 = L.paired(t, "X", "Y", L.boot_index(t.W, 3, 1000))
    assert r1 == r2


def test_mcnemar_and_signflip_basic_properties():
    assert L.mcnemar_exact(0, 0) == 1.0
    assert L.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    t = table({"C": [1] * 12, "K": [0] * 12}, list(range(12)))
    assert L.signflip_p(t, "C", "K", 1, 4000) < 0.01
    t0 = table({"C": [1, 0] * 6, "K": [1, 0] * 6}, list(range(12)))
    assert L.signflip_p(t0, "C", "K", 1, 100) == 1.0


def test_poisson_upper_bound_matches_garwood_zero_count():
    assert L.poisson_ub(0, 10.0) == pytest.approx(-np.log(0.05) / 10.0, rel=1e-6)


def test_sha256_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert L.sha256_file(f) == hashlib.sha256(b"abc").hexdigest()
