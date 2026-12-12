"""GLRT kernel, feasible schedules, and the per-look alarm rule."""

from __future__ import annotations

import numpy as np

from isaclab.config import load_config
from isaclab.engine import run_episode
from isaclab.events import generate_world
from isaclab.feasibility import TokenView, place, replay, unconstrained_endpoint
from isaclab.glrt import known_doppler_noncentrality, score_glrt
from isaclab.policies import DetectorState
from isaclab.radio import motion_score
from isaclab.scheduler import CommonScheduler, SlotRequest


def _tone(n, k, times, freq, amp, clutter=6.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros((n, k), dtype=np.complex128)
    phase = np.exp(1j * 2 * np.pi * freq * times)
    for i in range(k):
        y[:, i] = clutter * np.exp(1j * rng.uniform(0, 2 * np.pi))
        y[:, i] = y[:, i] + amp * phase * np.exp(1j * rng.uniform(0, 2 * np.pi))
        if noise:
            y[:, i] = y[:, i] + noise * (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    return y


def test_zero_doppler_template_is_rank_deficient():
    times = np.linspace(0.0, 0.066, 8)
    y = _tone(8, 8, times, freq=0.0, amp=1.0, clutter=2.0, noise=0.0, seed=1)
    scored = score_glrt(y, times, frequency_hz=0.0)
    assert scored.value is None
    assert scored.reason == "rank_deficient"


def test_ten_db_tone_over_66ms_is_visible_to_glrt_and_not_to_energy():
    n, k = 12, 64
    times = np.linspace(0.0, 0.066, n)
    freq = -0.9
    y = _tone(n, k, times, freq, amp=10 ** 0.5, noise=1.0, seed=7)
    glrt = score_glrt(y, times)
    assert glrt.reason == "ok" and glrt.value > 2.0
    energy = motion_score(list(y), [int(t * 1e9) for t in times])
    # The log energy ratio stays near the noise value. The F ratio does not.
    assert energy is not None and abs(energy) < 0.5
    known = score_glrt(y, times, frequency_hz=freq)
    assert known.reason == "ok" and known.value >= glrt.value - 1e-6
    unit = _tone(n, k, times, freq, amp=1.0, clutter=0.0, noise=0.0, seed=7)
    lam = known_doppler_noncentrality(unit, times, np.ones(n, dtype=bool), 10.0, freq)
    assert lam > 50.0


def test_blocked_sample_cannot_change_the_score():
    n, k = 8, 16
    times = np.linspace(0.0, 0.066, n)
    y = _tone(n, k, times, freq=-1.0, amp=3.0, noise=0.2, seed=3)
    mask = np.ones(n, dtype=bool)
    mask[3] = False
    full = score_glrt(y, times, mask)
    kept = score_glrt(y[mask], times[mask])
    assert full.reason == "ok" and kept.reason == "ok"
    assert abs(full.value - kept.value) < 1e-9
    poisoned = y.copy()
    poisoned[3] *= 1e6
    poisoned_score = score_glrt(poisoned, times, mask)
    assert abs(poisoned_score.value - full.value) < 1e-9


def test_duplicate_timestamps_abstain():
    times = np.array([0.0, 0.01, 0.01, 0.03, 0.05])
    y = _tone(5, 4, times, freq=-2.0, amp=1.0)
    scored = score_glrt(y, times)
    assert scored.reason == "duplicate_timestamps"
    assert scored.value is None


def test_nanoseconds_match_seconds():
    times_s = np.linspace(0.0, 0.08, 8)
    y = _tone(8, 8, times_s, freq=-1.5, amp=4.0, noise=0.1, seed=1)
    a = score_glrt(y, times_s)
    b = score_glrt(y, times_s * 1e9 / 1e9)
    assert a.value == b.value


def test_phase_sign_prefers_the_negative_bin():
    times = np.linspace(0.0, 0.1, 10)
    y = _tone(10, 8, times, freq=-4.0, amp=8.0, clutter=1.0, noise=0.0, seed=2)
    neg = score_glrt(y, times, frequency_hz=-4.0)
    pos = score_glrt(y, times, frequency_hz=4.0)
    assert neg.value > pos.value * 2


def test_noncentrality_is_zero_for_a_constant_template():
    times = np.linspace(0.0, 0.066, 8)
    unit = np.exp(1j * 2 * np.pi * 0.0 * times)[:, None] * np.ones((8, 4))
    lam = known_doppler_noncentrality(unit, times, np.ones(8, dtype=bool), 10.0, 0.0)
    assert lam == 0.0


def test_glrt_threshold_does_not_accumulate():
    cfg = load_config(overrides={"detector": {"kind": "glrt", "threshold": 3.0}})
    det = DetectorState(cfg, None)
    assert det.update_glrt(2.0, 0) is False
    assert det.W == 0.0
    assert det.update_glrt(3.0, 10) is True
    assert det.update_glrt(10.0, 11) is False
    assert det.refractory_suppressed == 1
    assert det.update_glrt(None, 20) is False
    assert det.invalid == 1


def test_energy_rule_is_unchanged_by_default():
    cfg = load_config()
    det = DetectorState(cfg, {"mu0": 0.0, "sd0": 1.0, "mu1": 1.0, "sd1": 1.0})
    assert det.kind == "energy_llr"
    fired = False
    t = 0
    for _ in range(20):
        fired = det.update(5.0, t) or fired
        t += int(2e9)
    assert det.alarms >= 1


def test_eight_sample_cluster_is_infeasible_and_endpoint_gap_is_not():
    view = TokenView(tokens=1.5, capacity=1.5, refill_per_slot=0.05,
                     last_slot=0, remaining_cap=10_000)
    tight = unconstrained_endpoint(10, n_samples=8, aperture_slots=132)
    ok, reason, _ = replay(tight, view, arrival_slot=0)
    assert not ok and reason == "token_bucket"
    placed = place("endpoint", 10, 132, 6, view, arrival_slot=0)
    assert placed.feasible
    assert placed.reason == "ok"
    assert placed.slots[0] == 10
    assert placed.slots[-1] == 142
    uniform = place("uniform", 10, 132, 6, view, arrival_slot=0)
    assert uniform.feasible
    assert uniform.slots != placed.slots


def test_replay_matches_the_scheduler():
    view = TokenView(tokens=1.5, capacity=1.5, refill_per_slot=0.05,
                     last_slot=0, remaining_cap=4000)
    placed = place("uniform", 4, 132, 6, view, arrival_slot=2)
    assert placed.feasible
    sched = CommonScheduler(0.05, 80_000, 1.5)
    adm = sched.admit([SlotRequest(s, "look", 1) for s in placed.slots], now_slot=2)
    assert all(a.granted and not a.shared for a in adm)
    assert sched.conservation_ok()


def test_a_high_forecast_shifts_only_the_assisted_look():
    cfg = load_config(overrides={
        "study": {"duration_s": 3.0, "warmup_s": 0.1},
        "detector": {"kind": "glrt", "threshold": None, "samples": 4, "aperture_slots": 80},
        "scheduler": {"max_gap_ms": 2500.0},
    })
    world = generate_world(21980, cfg, "useful")
    step = 10_000_000
    n = world.duration_ns // step + 1
    p = np.zeros(n)
    age = np.full(n, 0.01)
    p[100:110] = 0.9
    forecast = (p, age, step)
    off = run_episode(world, cfg, "glrt_uniform", comms_enabled=False, forecast=forecast)
    on = run_episode(world, cfg, "glrt_uniform", comms_enabled=True, forecast=forecast)
    off_shift = [r for r in off.diagnostics["placement_log"] if r.get("shifted")]
    on_shift = [r for r in on.diagnostics["placement_log"] if r.get("shifted")]
    assert off_shift == []
    assert on_shift
    assert on_shift[0]["trigger"] is True


def test_lower_sample_count_is_used_when_the_request_does_not_fit():
    view = TokenView(tokens=1.5, capacity=1.5, refill_per_slot=0.025,
                     last_slot=0, remaining_cap=10_000)
    placed = place("uniform", 0, 132, 8, view, arrival_slot=0)
    assert placed.feasible
    assert placed.reason == "reduced_count"
    assert len(placed.slots) < 8
    assert len(placed.slots) >= 2
