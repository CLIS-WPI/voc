# Scientific and engineering decisions

1. **Evidence class.** The executed branch is `SYNTHETIC`.  OTA replay is
   limited to metadata/label validation of NVIDIA runs 002/008 (CC-BY-4.0);
   no full 16 GB trace is downloaded and no OTA motion claim is made.
2. **World model.** A deterministic stop-start robot proxy on a bounded path.
   An onset is the first crossing above 0.10 m/s sustained for 100 ms after a
   quiet run of at least 500 ms below 0.03 m/s.  The preceding quiet window is
   searched before the acceleration ramp, not required to be adjacent to the
   threshold crossing, because physical acceleration is finite.
3. **Bistatic radio.** One specular target plus static clutter; delay is the
   absolute tx–target–rx path length divided by c.  No monostatic factor of two
   is applied.  The delay–Doppler map performs a 2-D FFT and its axes are signed
   to match the analytic path-delay and `-d(path)/dt / lambda` conventions.
4. **Clock discipline.** Marker offsets/drift are fitted in nanoseconds/ppm and
   alignment is never selected by prediction accuracy.
5. **Traffic model.** Causal metadata-only features on pre-decision packet
   arrivals, a 64-bit random-hyperplane LSH representation on standardized
   vectors, and a separate logistic onset predictor calibrated on held-out
   validation sessions.  Zero vectors and single-class calibration folds have
   explicit fallbacks.  A forecast is a calibrated probability, not device
   identity or mutual information.
6. **Detector and scheduler.** Shared token bucket with budget fraction and
   capacity; shared acquisitions are charged once.  DE-CuSum follows the frozen
   recurrence, keeps RF-only updates, and uses the common reset/refractory rules.
   Missing or denied measurements never become zero-valued observations.
7. **Policy family.** Periodic, randomized budget-matched, fixed burst,
   DE-CuSum S0, traffic-only, fused S2 and oracle.  Fused S2 keeps the S0 base,
   can start an early burst when calibrated probability exceeds theta within the
   TTL, and retains a maximum-gap request.  A latched trigger ensures a short
   forecast peak is not lost while a previous look is pending.
8. **Threshold selection.** DE-CuSum `A` is selected only on validation worlds
   from the frozen grid; selection prefers the lowest failure among thresholds
   meeting the <=1 false-alarm/minute target.  Test worlds are never used for
   selection.
9. **Statistics.** Primary comparison is paired `fused_s2` minus
   `fused_s2_nocomms` at 5% budget with a useful cue; repeat at 2.5%.
   `s0_decusum` is reported separately as the sensing-only reference.  Cluster
   bootstrap resamples whole world seeds, not rows.  Report both the mean of
   per-world failure rates and the pooled event-weighted rate; negative
   differences favor fused S2.
10. **Known limitation from the pilot.** With the frozen S0 recurrence, S0
    already requests whenever W >= 0, so the trigger can only change actions
    when W < 0 or when it bypasses the cooldown with an early burst.  In the
    pilot the useful cue sometimes made fused S2 worse because early probes
    ended before onset and the subsequent cooldown delayed the look that could
    have caught it.  This is reported as a negative/limitation, not smoothed
    away.  A future controller should align a burst with the predicted onset
    rather than firing immediately at the first high probability.
11. **Baseline.** MDSense is a read-only external baseline at commit `003e177`
    (MIT).  The DE-CuSum here is a reimplementation; no reproduction of its
    reported results is claimed.
12. **Unavailable branches.** Sionna RT, Aerial ISAC SDK, NeuralMTI and G08
    private paired data are `BLOCKED`; no substitute data or synthetic stand-in
    is scored for those claims.

13. **Confirmatory result (synthetic).** With A=8 selected on validation, the
    5% useful-cue comparison has 6/24 timely for fused S2 and 4/24 for
    `fused_s2_nocomms`.  The world-mean difference is -0.0870 (95% CI
    [-0.2174, 0.0000]) over 23 event-bearing worlds; the pooled event-weighted
    difference is -0.0833 (CI [-0.2105, 0.0000]).  Both intervals include zero,
    so the result is inconclusive.  At 2.5% the direction reverses: 3/24 versus
    5/24 timely, world-mean +0.0870 (CI [0.0000, 0.2174]).  Realized cost is
    1.007% versus 0.999%, a 0.0079 percentage-point difference within the
    0.1-point equal-cost tolerance.  No cost saving is claimed.
14. **Oracle caveat.** The oracle is a truth-scheduled reference that still uses
    the common RF detector, threshold and burst geometry.  It performed poorly
    at 5% budget and is not an upper bound; its role is diagnostic only.
15. **False-alarm uncertainty.** Test point estimates are below the 1/min target
    for the primary policies, but the one-sided 95% upper bound exceeds 1/min.
    The target is therefore not certified from this run, and sensitivity/stress
    results must be read with that limitation.


16. **Disabled-fusion identity.** `fused_s2_nocomms` strips the communication
    input, disables trigger/latch/stale scheduling, and uses the same detector,
    scheduler, admission and exogenous worlds as `s0_decusum`.  All 30 stored
    pairs are episode-identical in alarms, scheduler counters, detector state and
    decision rows.  The earlier `fused S2 minus S0` claim is therefore the same
    numerical comparison, but it is relabeled as the communication-disabled
    comparison; S0 remains a separate reference label.
17. **Two estimands.** The per-world mean gives each event-bearing world equal
    weight; the pooled event-weighted rate gives each event equal weight.  They
    answer different questions and are both reported.  Seven of 30 worlds have
    no eligible events; they contribute idle exposure and cost but not either
    failure estimand.  This explains 23 paired worlds despite 30 planned runs.
18. **Oracle diagnosis.** In the stored trace the look spanning the onset has
    statistic -0.048; the following post-onset look has statistic 0.194 (LLR
    about 7.36).  With W=-2 it reaches about 5.36 and cannot cross A=8; one look
    cannot cross from a negative accumulator because LLR is capped at 8.  Ten
    observed alarms were late and none timely.  The oracle is diagnostic only and
    is not an upper bound; no tuning to test outcomes is permitted.
19. **Final provenance.** The original `study-d7cb97256544f7018e43` freeze
    recorded `git_sha=UNKNOWN`; keep its run artifacts as provisional.  The
    corrected final study is `study-0ba4f0ea665f4eb300d1`, frozen from commit
    `761403c9bb841082c561c38d84f72b5aa9ae78c1` with image
    `sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617`.
    `verify` passed on 1,080 runs; same-seed reproduction matched recorded alarms;
    sensitivity (384) and stress (48) rows were regenerated.  An attempted
    refreeze before the container could see `.git` rewrote the original study's
    metadata but not its run artifacts; use the final study for evidence.  If a
    future correction changes policy or analysis after seeing test results, use
    untouched seeds for independent confirmatory evidence.
