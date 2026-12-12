# Methods (study study-0ba4f0ea665f4eb300d1)

Evidence class: SYNTHETIC.  A deterministic synthetic world generates a latent
stop-start robot task, separate command/network/actuation/motion processes,
independent traffic streams, radio opportunities and receiver noise.  Random
streams are keyed separately for motion, traffic, queueing, channel, receiver and
policy exploration.  Physical onsets use the prespecified pilot rule: first
crossing above 0.10 m/s sustained 100 ms after at least 500 ms below 0.03 m/s;
end after 300 ms below 0.03 m/s.  Labels are derived from the sampled speed trace,
never from policy decisions.

Communication features use only packets whose `available_ns <= t`; payloads and
persistent identities are excluded.  S1 uses trailing metadata in a regularized
logistic predictor.  S2 adds a 64-bit random-hyperplane LSH representation fitted
on standardized training vectors with Hamming similarity to training prototypes.
Probabilities are Platt-calibrated on held-out validation sessions; the prior-only
control is reported.  S0 uses radio evidence and the common resource state alone.

All non-oracle policies share the same scalar RF temporal-difference score, the
same regularized Gaussian pre/post log-likelihood ratio, DE-CuSum recurrence,
alarm threshold, reset and refractory settings.  Traffic can schedule
acquisitions but never emit an alarm.  Oracle knows onset times for scheduling
only and must acquire and detect through the same receiver.

The scheduler is a common causal token bucket with a declared capacity, refill,
episode cap and shared admission.  Realized acquisition cost is the union of
occupied resource elements divided by eligible resource elements in the same
time-frequency region; overlaps are counted once.  No conversion from processed
frames or replay selection to radio savings is made.

Primary comparison is fused S2 versus the same controller with communication
disabled (fused_s2_nocomms) at 5% budget with a useful cue, repeated at 2.5%.
The disabled-fusion controller is behaviorally identical to the sensing-only S0
DE-CuSum reference; S0 is also reported separately.  Paired inference resamples
whole world seeds 10,000 times.  Both the mean of per-world failure rates and
the pooled event-weighted failure rate are reported.  Secondary sensitivity is
one-factor at a time, not a full Cartesian product.

At 5%, fused S2 has 6/24 timely detections versus 4/24 for no-comms.  The
world-mean failure difference is -8.70 percentage points (95% CI -21.74 to 0.00)
and the pooled difference is -8.33 points (CI -21.05 to 0.00); the interval
includes zero, so this is inconclusive.  At 2.5% the direction reverses:
fused has 3/24 timely versus 5/24, with a world-mean difference of +8.70 points
(CI 0.00 to 21.74).  Realized cost is 1.007% versus 0.999% at 5%, a difference
of 0.0079 percentage points, inside the 0.1-point equal-cost tolerance.  There
are 30 worlds, of which 23 contain eligible events (24 events total); the seven
event-free worlds contribute idle exposure and cost but not failure rates.

## Limitations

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
