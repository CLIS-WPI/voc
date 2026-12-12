# Methods, Results and Limitations snippets (development evidence only)

## Methods
Looks of up to six CSI samples are requested over a 66 ms aperture and scored by a clutter-
cancelling F-ratio GLRT over a symmetric Doppler bank (at most 33 bins, spacing 0.5/T), reported
as -log10 of the central-F tail. A look with fewer than four usable samples abstains. One
threshold per calibration group (geometry, sample count, maximum gap) is the smallest value whose
Garwood 95% upper bound on false alarms per idle minute is at most 1, fitted on a fresh
60-world calibration cohort; the assisted arms use the maximum over the group so they are never
calibrated looser than their sensing-only twin. Four paired cells share worlds and the per-world
random fallback phase: A (cue disabled, uniform), B (cue enabled, uniform), C (cue disabled,
nonuniform) and D (cue enabled, same nonuniform), plus a sham-trigger control, periodic
sensing-only baselines, and a validation-selected sensing-only baseline. Samples are placed by
deterministic token-bucket replay (capacity 1.5, refill equal to the budget), so every schedule
is grantable before the radio is called. Design variables (cue placement and cooldown) are chosen
on a separate 140-world validation cohort; evaluation is 200 fresh worlds (170 eligible events,
SNR 10 dB, 200 ms deadline, 5% cap, then 2.5%). Contrasts are event-weighted differences in
deadline failure with a 10,000-resample whole-world paired bootstrap, and only cost-matched
contrasts (within 0.1 pp realized cost) are interpreted. False-alarm exposure is certified only
when the one-sided 95% bound, also checked with a world-clustered bound, is at most 1 per idle
minute.

## Results (CONTROLLED_CUE, 5% cap, 170 eligible events, realized cost 0.96% for all core arms)
Deadline failure was 52.9% for A, 39.4% for B, 52.9% for C, 37.6% for D and 54.1% for the sham
arm S. The cue lowered failure by 13.5 pp (95% CI 5.2 to 21.8) without the nonuniform schedule
and by 15.3 pp (6.6 to 24.0) with it; the difference between the two is not distinguishable
from zero (interaction -1.8 pp, -8.5 to +5.3), and nonuniform sampling alone did not change
failure (C-A 0.0 pp, -3.6 to +3.6). At matched cost the assisted curve beats the sensing-only
curve (for example 35.3% versus 63.5% at 0.75% slot use), but continuous sensing-only at 3.33%
cost reaches 7.6% failure. Core false-alarm upper bounds were 0.66 to 0.81 per idle minute.
At the 2.5% cap (4-sample grants) the cue effect was -10.0 pp (B-A) and -6.5 pp (D-C, CI
includes 0). Under TASK_DRIVEN traffic the cue did not help (B-A +6.5 pp, -1.7 to +14.5; median
effective lead 38 ms versus 107 ms in the controlled branch).

## Limitations
- The simulator, the forecast model and the cue timing are synthetic. The controlled cue gives a
  mean lead of about 150 ms by construction; the realistic branch does not.
- About 0.85 eligible events per world and 170 events per run give wide intervals; nonuniform
  sampling and interaction are underpowered.
- Calibration on 60 worlds does not hold on 40-world stationary controls (bounds 1.0 to 1.2),
  and doubling clutter raises the sensing-only bound to 1.26.
- 0.5 Hz oscillator drift breaks calibration (about 54 false alarms per minute). The detector
  needs phase-stable sensing.
- The physical check is a synthetic known-geometry fixture on GPU ray tracing. No Aerial or field
  trace was replayed, and NeuralMTI was not run.
- Development cohorts only. No confirmatory seed was used, and none of these numbers is a
  confirmatory result.
