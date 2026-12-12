# Detector Calibration and Acquisition-Duration Audit (Section 3, D03)

**Development-only result.** Seeds 2000–2009, 9 eligible events. Not
confirmatory, not a basis for a test-set claim.

Durations are implemented by changing the number of 6 ms-spaced samples.
Actual span and Doppler resolution are derived from the sample times.

| Target (ms) | Samples | Actual span (ms) | Coherent gain vs 12 samples | Doppler resolution (Hz) | Fused p_fail | Prior-detector p_fail | Usable-window probability | Realized cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3 | 12 | −6.02 dB | 83.33 | 1.000 | 1.000 | 0.000 | 0.311% |
| 20 | 4 | 18 | −4.77 dB | 55.56 | 0.889 | 1.000 | 0.222 | 0.452% |
| 33 | 7 | 36 | −2.34 dB | 27.78 | 0.889 | 0.889 | 0.889 | 0.706% |
| 50 | 9 | 48 | −1.25 dB | 20.83 | 0.778 | 1.000 | 1.000 | 0.803% |
| 66 | 12 | 66 | 0.00 dB | 15.15 | 0.667 | 0.778 | 1.000 | 1.017% |
| 100 | 17 | 96 | +1.51 dB | 10.42 | 0.667 | 0.889 | 1.000 | 1.276% |

- Thresholds were selected only on validation seeds 2000–2005 under a 1/min
  point-rate development criterion.
- The conventional detector and a causal communication-prior detector were fit
  separately per duration. The prior detector adds the forecast log-odds to the
  RF LLR; this heuristic can repeatedly count a persistent cue and is not claimed
  to be a coherent sequential Bayes update.
- Shorter windows lose integration gain and have poor usable-window coverage;
  longer windows improve coverage and integration but degrade Doppler resolution
  and increase realized cost. The 66 ms window is a reasonable compromise, not
  an optimum.
- The prior detector did not consistently improve over the conventional detector
  in this development fixture.

Sources: `joint_duration/duration_comparison.csv`,
`joint_duration/selected_thresholds.csv`, `joint_duration/duration_assets.json`.
These are under `artifacts/audit/study-0ba4f0ea665f4eb300d1/` and are copied into
the package supplement.
