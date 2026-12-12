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
9. **Statistics.** Primary comparison is paired `fused_s2` minus `s0_decusum`
   at 5% budget with a useful cue; repeat at 2.5%.  Cluster bootstrap resamples
   worlds, not rows.  Negative differences favor fused S2.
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
    primary test paired difference in `p_fail` (fused S2 minus S0, useful cue,
    5% budget) was -0.087 with a 95% cluster-bootstrap interval [-0.217, 0.000]
    over 23 worlds.  The point estimate favors fusion slightly but the interval
    includes zero; this is reported as no detectable benefit, not a positive
    result.  Realized cost was effectively equal (about 1% of eligible resource).
14. **Oracle caveat.** The oracle is a truth-scheduled reference that still uses
    the common RF detector, threshold and burst geometry.  It performed poorly
    at 5% budget and is not an upper bound; its role is diagnostic only.
15. **False-alarm uncertainty.** Test point estimates are below the 1/min target
    for the primary policies, but the one-sided 95% upper bound exceeds 1/min.
    The target is therefore not certified from this run, and sensitivity/stress
    results must be read with that limitation.
