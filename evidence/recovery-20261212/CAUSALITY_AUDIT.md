# Causality and Time Contract Audit (Section 2)

**Branch:** `recovery/e2e-20261212`  
**Historical evidence preserved.** The frozen study still uses its stored
artifacts. The repaired generator is a new code path and does not rewrite the
historical study.

## C01 — Time contract

Every generated packet now carries integer nanosecond fields:

`issue_ns <= observed_ns <= available_ns <= feature_ready_ns`.

The false-cue generator previously drew `observed_ns` independently after
setting `available_ns`, producing 69/8,297 packets with availability before
observation. The draw order is repaired: observation is drawn first and
availability is derived with nonnegative transport/jitter. Corrupt records are
rejected with `ValueError`; no corrupt record is silently used.

`window_features` now requires all of `feature_ready_ns`, `observed_ns` and
`available_ns` to be at or before the decision time, and the trailing window is
applied to the observed timestamp. Command records carry issue, observed,
arrival, availability and feature-ready timestamps.

## C02 — Causal invariance

Tests added in `tests/test_time_contract.py`:

- packet time-contract validation in controlled and task-driven worlds;
- feature readiness cutoff;
- future-packet mutation leaves earlier features unchanged;
- future packet and label mutation leaves earlier fused-S2 decisions and alarms
  unchanged.

The repository's existing cutoff, policy-invariance and data-integrity tests
remain in the suite. The full host suite passes **46 tests**.

## C03 — Simulation modes

`study.simulation_mode` now accepts:

- `CONTROLLED_CUE` — the historical synthetic cue construction, explicitly
  labelled as controlled;
- `TASK_DRIVEN` — traffic intensity is driven by command/transport windows,
  including cancelled commands, command-without-motion and background traffic;
  the packet generator does not read event truth. Events expose observed
  `cue_lead_ms` where a command exists.

The task-driven mode is implemented and tested for time-contract integrity but
is not used by the historical confirmatory study or by the frozen follow-up.

## Historical timestamp defect impact

From the preserved historical records:

- 69/8,297 packets had availability before observation.
- 35 packets crossed an earlier 10 ms forecast grid cell in 13 worlds.
- 27 forecast steps and 135 two-millisecond decision ticks were exposed.
- Maximum probability change: `1.65e-08`.
- Fused-S2 decision rows changed: 0.
- Alarms changed: 0.

The defect was real but negligible in this fixture; it is fixed rather than
ignored. Post-fix generation has 0/8,297 availability violations and 0
early-grid packets.

## Residual scope

- The task-driven process is a first implementation, not a measured network or
  actuator model.
- No new confirmatory outcomes are claimed from the repaired generator.
- Historical world hashes are intentionally not reproduced by the repaired
  generator; historical reconstruction uses the stored records.
