

- Results are conditional on the synthetic channel, traffic, motion and geometry;
  they do not predict real traffic or measured hardware performance.
- Sionna RT, the NVIDIA Aerial ISAC SDK and NeuralMTI are not installed in this
  environment.  RAY_TRACED/OTA_REPLAY/HYBRID/PAIRED_REAL claims are therefore
  blocked where they require those components; the analytic single-reflector
  radio is the only implemented physical model.
- The traffic forecast is a designed synthetic signal; calibration and lead time
  are properties of that design, not measured cross-layer relationships.
- Only GPU 0 is authorized for this project; GPU 1 is left untouched.  Two-worker evidence is
  limited to deterministic CPU workers in this run.
- The default false-alarm target is not certified.  At 5% with a useful cue,
  fused has 17 and no-comms 16 false alarms over 1124.79 eligible idle seconds.
  Point rates are 0.907/min and 0.853/min, but the one-sided 95% upper bounds are
  1.360/min and 1.296/min, above the 1/min target.
- The validation-selected threshold was A=8.  The test set contains only 24
  eligible events in 23 event-bearing worlds; both reported primary intervals
  include zero.  The primary result is descriptive and no benefit claim is made.
- The oracle knows onset times but is a scheduling reference, not a proved
  optimum.  In the stored trace the look spanning the onset has statistic
  -0.048; the following post-onset look has statistic 0.194 (LLR about 7.36).
  With the accumulator at -2, that look reaches about 5.36 and does not cross
  A=8.  No single look can reach 8 from a negative accumulator (LLR is capped at
  8), and 10 observed alarms were late.  This is a detector/threshold and
  burst-geometry limitation, not an upper bound on achievable benefit.
- The provenance recorded in the freeze manifest controls whether this run is
  final.  A run whose `git_sha` is `UNKNOWN` or differs from the committed source
  is provisional and must be refrozen before confirmatory use.
