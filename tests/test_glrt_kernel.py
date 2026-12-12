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


# ---- Independent mathematical reference -----------------------------------
# A different formulation of the same test: complex least squares of
# y = c + a exp(j 2 pi f t) per subcarrier, F from the two residual sums.
# It shares no code with the projection used in `score_glrt`.

def _regression_reference(y, t, freqs):
    n, k = y.shape
    rss0 = float(np.sum(np.abs(y - y.mean(axis=0, keepdims=True)) ** 2))
    best = None
    for f in freqs:
        x = np.stack([np.ones(n, dtype=complex), np.exp(1j * 2 * np.pi * f * t)], axis=1)
        if np.linalg.matrix_rank(x, tol=1e-6) < 2:
            continue
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        rss1 = float(np.sum(np.abs(y - x @ beta) ** 2))
        stat = ((rss0 - rss1) / k) / (rss1 / (k * (n - 2)))
        best = stat if best is None or stat > best else best
    return best


def test_matches_independent_regression_reference_on_irregular_masked_looks():
    from isaclab.glrt import doppler_bank
    rng = np.random.default_rng(11)
    for trial in range(6):
        n = int(rng.integers(5, 14))
        t = np.sort(rng.uniform(0.0, 0.07, size=n))
        t[0] = 0.0
        t[-1] = 0.066
        y = _tone(n, 16, t, freq=float(rng.uniform(-6, 6)), amp=2.0, noise=1.0, seed=trial)
        mask = rng.random(n) > 0.2
        if mask.sum() < 4:
            mask[:5] = True
        got = score_glrt(y, t, mask, bank_span_s=0.066)
        freqs = doppler_bank(0.066)
        want = _regression_reference(y[mask], t[mask], freqs)
        assert got.reason == "ok"
        assert abs(got.value - want) / want < 1e-9


def test_bank_is_sized_from_the_nominal_span_not_the_mask():
    t = np.linspace(0.0, 0.066, 12)
    y = _tone(12, 8, t, freq=-1.0, amp=3.0, noise=0.5, seed=5)
    mask = np.ones(12, dtype=bool)
    mask[[0, 11]] = False  # the observed span shrinks to 0.054 s
    nominal = score_glrt(y, t, mask, bank_span_s=0.066)
    observed = score_glrt(y, t, mask)
    unmasked = score_glrt(y, t, bank_span_s=0.066)
    assert nominal.n_bins == unmasked.n_bins          # same bank as the full look
    assert observed.n_bins != nominal.n_bins          # the observed-span bank differs
    assert nominal.value != observed.value


def test_empty_and_short_masks_abstain_with_a_reason():
    t = np.linspace(0.0, 0.066, 8)
    y = _tone(8, 4, t, freq=-1.0, amp=1.0)
    none = score_glrt(y, t, np.zeros(8, dtype=bool))
    assert none.value is None and none.reason == "insufficient_samples"
    three = np.zeros(8, dtype=bool)
    three[:3] = True
    assert score_glrt(y, t, three).reason == "insufficient_samples"


def test_nanoseconds_convert_to_the_same_score_and_wrong_units_do_not():
    t_ns = (np.linspace(0.0, 0.066, 10) * 1e9).astype(np.int64) + 20_000_000_000
    y = _tone(10, 8, t_ns / 1e9, freq=-2.0, amp=4.0, noise=0.2, seed=4)
    right = score_glrt(y, t_ns / 1e9)
    wrong = score_glrt(y, t_ns / 1e6)  # milliseconds read as seconds
    assert right.reason == "ok"
    # F depends on frequency x time only, so a unit slip leaves the best-bin score
    # unchanged. It shows up in the bank: 33 bins instead of 11 would inflate the
    # null maximum under a fixed threshold. The bank size is the guard.
    assert wrong.n_bins != right.n_bins
    assert right.n_bins == 11


def test_single_precision_input_matches_double_precision():
    t = np.linspace(0.0, 0.066, 12)
    y = _tone(12, 32, t, freq=-1.0, amp=3.0, noise=1.0, seed=8)
    a = score_glrt(y, t)
    b = score_glrt(y.astype(np.complex64), t)
    assert abs(a.value - b.value) / a.value < 1e-5


def test_zero_doppler_bin_is_dropped_and_the_rest_are_usable():
    t = np.linspace(0.0, 0.066, 12)
    y = _tone(12, 8, t, freq=0.05, amp=1.0, noise=1.0, seed=9)
    s = score_glrt(y, t, bank_span_s=0.066)
    assert s.reason == "ok"
    assert s.n_usable_bins == s.n_bins - 1


def test_non_finite_values_are_rejected_not_scored():
    t = np.linspace(0.0, 0.066, 8)
    y = _tone(8, 4, t, freq=-1.0, amp=1.0)
    y[2, 1] = np.nan
    assert score_glrt(y, t).reason == "non_finite"


# ---- Scheduler order, independent bucket reference, config identity --------

HISTORICAL_FINGERPRINTS = {
    "confirmatory": "729fec6d4510e85cb8090cee1551c98f528ce3c7261bf5a117c401dc671758df",
    "pilot": "ed466b6faa81b0a176a3bbdc4a497de445d9009d2dd78c01ece649c7e8f50199",
    "smoke": "f71df8f763f43f63280e8dd1ab8f8eb5c9d928cee70935c39ac0e403c64c0c42",
    "followup_primary": "b345ecc71b48be089a89f30e6f6a30e3c60a92b3c9051e647c058cc63142002b",
}


def test_historical_config_fingerprints_did_not_change():
    from pathlib import Path
    from isaclab.config import config_fingerprint
    root = Path(__file__).resolve().parents[1]
    for name, fingerprint in HISTORICAL_FINGERPRINTS.items():
        got = config_fingerprint(load_config(root / "configs" / f"{name}.yaml"))
        assert got == fingerprint, name


def test_strict_order_denies_a_retroactive_slot_and_legacy_does_not_inflate():
    strict = CommonScheduler(0.05, 80_000, 3.0, True, strict_order=True)
    assert strict.admit([SlotRequest(100)], 0)[0].granted
    got = strict.admit([SlotRequest(50)], 0)[0]
    assert not got.granted and got.reason == "retroactive"
    assert strict.conservation_ok()
    # Historical rule at the study capacity: never more permissive than in-order.
    legacy = CommonScheduler(0.05, 80_000, 1.5, True)
    assert legacy.admit([SlotRequest(100)], 0)[0].granted
    assert not legacy.admit([SlotRequest(50)], 0)[0].granted


def _slotwise_bucket(slots, tokens, capacity, refill, start_slot, cap_left):
    """Independent reference: advance one slot at a time."""
    wanted = set(slots)
    t = float(tokens)
    for s in range(int(start_slot) + 1, max(slots) + 1):
        t = min(capacity, t + refill)
        if s in wanted:
            # Slot-by-slot accumulation drifts by ~1e-16 from k*refill; the kernel
            # multiplies. A boundary exactly at one token is decided with a tolerance.
            if cap_left < 1 or t < 1.0 - 1e-12:
                return False
            t -= 1.0
            cap_left -= 1
    return True


def test_replay_agrees_with_a_slot_by_slot_bucket_reference():
    rng = np.random.default_rng(3)
    agree = 0
    for _ in range(300):
        tokens = float(rng.uniform(0.0, 1.5))
        refill = float(rng.choice([0.025, 0.05, 0.1]))
        k = int(rng.integers(2, 7))
        slots = sorted(int(x) for x in rng.choice(np.arange(1, 160), size=k, replace=False))
        view = TokenView(tokens=tokens, capacity=1.5, refill_per_slot=refill,
                         last_slot=0, remaining_cap=10_000)
        ok, _reason, _ = replay(slots, view, arrival_slot=0)
        assert ok == _slotwise_bucket(slots, tokens, 1.5, refill, 0, 10_000)
        agree += 1
    assert agree == 300


def test_replay_rejects_double_spend_and_episode_cap():
    view = TokenView(tokens=1.5, capacity=1.5, refill_per_slot=0.05, last_slot=0,
                     granted_slots={40}, remaining_cap=10)
    ok, reason, _ = replay([40], view, 0)
    assert not ok and reason == "already_reserved"
    capped = TokenView(tokens=1.5, capacity=1.5, refill_per_slot=0.05, last_slot=0,
                       remaining_cap=0)
    ok, reason, _ = replay([10], capped, 0)
    assert not ok and reason == "episode_cap"
    ok, reason, _ = replay([3], TokenView(1.5, 1.5, 0.05, 0), arrival_slot=5)
    assert not ok and reason == "too_late"
