# Phase 2 development protocol (written before any `dev_primary` outcome was read)

Status: development study. Confirmatory execution stays on HOLD. Study `study-68b55a0ec461da283d6b`
stays closed. This file, `primary_freeze.json` (thresholds, model hashes, seed cohorts, config hashes)
and the code at the commit that adds this file are the frozen protocol.

## Design

* Detector: production clutter-cancelling F-ratio GLRT, no compensation (Gate A decision: the
  compensated detector is not adopted; the qualified regime is |LO offset| <= 0.1 Hz, nominal drift 0).
* Arms: A (cue disabled), B (scheduling-only cues, horizon placement, cooldown 0), S (uniform sham:
  the forecast of 2 s earlier), continuous sensing (P0) and the sensing-only frontier P0..P360 (the
  strongest comparator is the frontier interpolated at equal realized cost).
* Primary setting: 10 dB, 200 ms deadline, 5% cap, uniform sampling, 40 s episodes, 2 s warm-up.
* One threshold per calibration group (group = geometry_n_gap, max over arms), calibrated on fresh
  worlds (events + event-free) to a Garwood 95% upper bound of 0.75 false alarms per idle minute.
  Cells re-use the frozen thresholds; no threshold is chosen after reading a grid outcome.
* Stream: `traffic.stream_version 2` (independent keyed streams: lead is a pure time shift of the
  event burst; delivery uses a shared uniform per burst, so thinning is nested; false cues use a shared
  uniform per 10 ms bin, so multipliers are nested). Task-driven mode keeps the legacy stream and adds
  `added_delay_ms` (availability and feature-ready shift only).

## Cohorts (development only; all prior and reserved seeds excluded)

| Use | Seeds |
|---|---|
| forecast training / validation | 45000-45019 / 45020-45029 |
| threshold calibration (events) / stationary calibration | 44000-44399 / 41140-41199 |
| task-driven calibration (events) / stationary | 44400-44799 / 44800-44919 |
| pilot (invariants, small reliability slice) | 41400-41599 |
| primary grid, slices, budget panel, ablation (200 worlds) | 41200-41399 |
| task-driven natural stream and added delays (200 worlds) | 42500-42699 |
| held-out boundary-model validation, controlled cue (400 worlds) | 42000-42399 |
| held-out boundary-model validation, task-driven (200 worlds) | 42700-42899 |

Forbidden: 1000-1029, 2000-2009, 3000-3009, 4000-4119, 4200-4239, 4300-4419, 5000-5029, 7000-7002,
9000-9002, 10000-11499, 20000-20149, 21000-24399, 24500+, reserved 30000-31599.

## Cells

* Lead sweep (3A): leads -100, -50, 0, 25, 50, 75, 100, 125, 150, 200, 250 ms, delivery 1.
* Reliability (3B): delivery 0, 0.25, 0.5, 0.75, 1 x all 11 leads (the full 11 x 5 grid); false-trigger
  slice at leads 50 and 150 ms with false-cue multiplier 0, 1, 2.
* Budget and deadline (3C): caps 2.5% and 5%, deadlines 100, 200, 300 ms (rescoring only: alarms do
  not feed back), leads 0, 50, 100, 200 ms, delivery 0.5 and 1.
* Task-driven (3A): natural stream (= added delay 0), then added delays 25, 50, 100 ms.
* Ablation (disclosed deviation, added after reading the 200-world *pilot*, never the primary cohort):
  the fixed heuristic places a cue-triggered look to end 200 ms after the cue. This is only
  correct for a 200 ms lead, so a fixed-horizon gain conflates "no useful information" with
  "mis-tuned placement". To separate the realized gain of a fixed heuristic from the value of the
  information, a second B ("tuned": placement horizon set to the true lead of the cell, max(lead, 0))
  and its matching sham are run on the lead sweep at delivery 0.5 and 1. The tuned arm is an
  oracle-tuned member of the same policy family, not a deployable comparator.

## Endpoint and statistics

* V_pp = 100 (P_fail,A - P_fail,B) on pooled eligible events (positive: assistance helps), with
  paired world-cluster bootstrap, 10,000 replicates, ratios recomputed within each replicate.
* Direct cost match: |cost_B - cost_A| <= 0.1 pp and <= 5% relative. Otherwise the contrast uses the
  sensing-only frontier interpolated at B's realized cost, inside the observed overlap only, refit
  within each replicate, no extrapolation.
* Simultaneous 95% sup-t band over each reported grid. Cell classes: `supported_benefit` (band low > 0),
  `supported_harm` (band high < 0), `unresolved`, plus `unqualified` (FA upper bound > 1/min for A or B)
  and `infeasible` (realized cost exceeds the cap).
* Identity: V = P(A fails, B succeeds) - P(A succeeds, B fails), computed per event.
* Boundary model fitted on `dev_primary` only, coefficients and signs locked in
  `boundary_lock.json` before `dev_heldout` is read; evaluated in pp error and sign accuracy against a
  constant baseline.

## Amendment 1 (recorded after reading the end-aligned ablation; primary grid unchanged)

The first "tuned" definition (look *ends* at the nominal onset, horizon = max(lead, 0)) was mis-specified:
a look that ends at the onset contains almost no post-onset samples, so it was worse than the fixed
heuristic at long leads. The mechanistically correct tuned placement starts the 66 ms look at the nominal
onset (horizon = max(lead, 0) + 66 ms). The first result is kept as
`results/value_surface_tuned_end_aligned_SUPERSEDED.csv` (raw cells `*_tuned` are untouched); the
start-aligned ablation (`*_tunedstart`) replaces it. This is an exploratory secondary arm; it does not
change any primary endpoint, threshold, cohort or cell.

## Known interaction (task-driven added delay)

`window_features` keys its trailing windows (25, 100, 500 ms) on observation time. An added delay moves
availability only, so a delay of at least a window length removes the packets from that window: delay
100 ms empties the 25 and 100 ms windows and almost no cue fires. The delayed task-driven cells therefore
test "stale features", not a pure time shift; the controlled stream (v2) is the clean lead manipulation.

## Amendment 2 (task-driven placement horizon; written before the sweep is run)

At the natural task-driven stream the cue lead is about 250 ms (median input lead, manipulation check;
no outcome), outside the fixed heuristic's window. To ask whether the natural stream can help at all, the
placement horizon is swept on `dev_task_driven` (natural stream, no added delay) over
{200 (default), 266, 316, 366, 416} ms; the horizon with the largest V_pp is chosen (ties: the smaller)
and is then evaluated once on the untouched `dev_heldout_td` worlds against the held-out baseline. No
other quantity is tuned. The selection uses development outcomes by design; the held-out cohort is the test.
