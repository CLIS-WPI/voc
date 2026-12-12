# Detector feasibility

The 10 dB failure of the published motion score is the detector. It is not a failure of the echo, and it is not fixed by giving the scheduler the onset time.

On the same 100 evaluation events, the same noise draws, and a fully sampled 66 ms look, the differential-energy score detects **0/100**. A generalized likelihood ratio that keeps the complex samples, the acquisition times, and a per-subcarrier clutter constant detects **99/100**. A single-frequency version of that test, pointed at the path Doppler of about 0.9 Hz, detects **100/100**, and the noncentral-F formula for that same frequency predicts 0.993. The measurement and the formula agree.

The energy score does become reliable if the echo is 25 to 30 dB above the noise, or if the same weak echo is allowed to accumulate phase across a much longer gap. Both of those are changes in the statistic’s operating point. Neither is available to the 6 ms difference used by the current detector.

## The 48 ms reporting correction

In the previous development audit, continuous sensing with the 48 ms aperture (9 symbols at 6 ms) detected **16/105** events. The false-alarm point rate was 0.79 per idle minute and the one-sided 95% upper bound was **0.98 per minute**. That cell meets the false-alarm rule. It does not meet a 50% detection target. A sentence in that audit’s prose said the best false-alarm-feasible continuous result was 7/105. That sentence was wrong. Seven out of 105 is the 66 ms row of the same table (upper bound 0.084). The 48 ms row is the best one, and it is still a weak detector.

## What the configured SNR is

Three different ratios are in play. Only the first is the number in the configuration file.

| Quantity | Definition at the configured 10 dB point |
|---|---|
| Echo SNR | \(10\log_{10}(\mathrm{E}|a|^2 / \mathrm{E}|w|^2)\) on one subcarrier, clutter left out of the denominator. The simulator sets \(\|a\| = \sigma\,10^{\mathrm{SNR}/20}\) with \(\sigma = 1\), so this ratio is exactly the configured value. |
| Signal-to-clutter ratio | Clutter amplitude is 6, so clutter power is about 15.6 dB above the noise. At a 10 dB echo, the echo is **5.6 dB below the clutter**. A raw snapshot is clutter-dominated. |
| Post-processing SNR | After a 6 ms difference, the 0.9 Hz tone moves the mean energy ratio from 1.000 to a value that this sample cannot separate from the idle standard deviation of 0.045. After clutter cancellation and a matched Doppler template, the same look has noncentrality \(\lambda \approx 259\) and a predicted detection probability of 0.993. |

The echo is there. Differencing adjacent 6 ms samples throws almost all of it away, because the phase step is \(2\pi \times 0.9\,\mathrm{Hz} \times 6\,\mathrm{ms} \approx 0.03\) radian. The power in that difference is a fraction of a percent of the noise difference.

## How the comparison was run

Calibration seeds 4200–4239 (30 events, 1,500 idle seconds) set every threshold. Evaluation seeds 4300–4419 (100 events, 4,489 idle seconds, 74.8 minutes) were not used to choose a threshold, a delay, or a spacing. Seeds 1000–1029, 2000–2009, 3000–3009, 4000–4119, 5000–5029, 7000–7002, 9000–9002, and 10000–11499 were not read.

Every detector saw the same trajectories, the same clutter and noise, and the same acquisition mask. SNR enters only as a scale on the unit echo. A look alarms only if its statistic exceeds the calibration threshold and the look completes within 200 ms of the onset, including the 1.5 ms processing delay. False alarms are counted on non-overlapping idle looks with a 1 s refractory, and the upper bound is the one-sided 95% Garwood limit.

The Doppler bank is calibrated on its maximum, so the extra frequencies are paid for in the threshold. The known-Doppler row is not a scheduler. It is the same likelihood ratio at the one frequency implied by the path over that look.

## What each detector does at 10 dB

Full grant, onset aligned, 66 ms, 12 symbols at 6 ms. One hundred events.

| Detector | Detections | False alarms per idle minute | 95% upper bound |
|---|---:|---:|---:|
| Differential energy, one-sided, recalibrated | 0 | 0.52 | 0.68 |
| Gap-normalized energy | 0 | 0.52 | 0.68 |
| Frozen two-sided likelihood, threshold 8 | 0 | 0 | 0.04 |
| Coherent nonuniform DFT, known noise variance | 99 | 0.87 | 1.07 |
| GLRT bank, unknown clutter, amplitude, and variance | 99 | 1.03 | 1.24 |
| Polynomial subspace, Doppler and acceleration | 100 | 1.03 | 1.24 |
| Zero-filled FFT, holes treated as zeros | 61 | 1.55 | 1.81 |
| GLRT at the path Doppler | 100 | 0.78 | 0.96 |

The bank’s evaluation upper bound sits just above 1 per minute. The calibration set is only 25 idle minutes, so a threshold that meets the rule there can land slightly over it on the evaluation exposure. The single-frequency GLRT, which does not pay for a search, finishes at 100/100 with an upper bound of 0.96. Lengthening the same bank to the 96 ms aperture (17 symbols at 6 ms) also clears the bound: **100/100**, upper bound **0.85**.

A 12 ms look is a different story. The phase drift over 12 ms is small enough that, after a constant clutter term is removed, the known-Doppler statistic has noncentrality 0 in this geometry. Coherent processing does not invent Doppler that the aperture cannot see. Detection at 10 dB begins between 48 ms (GLRT 15/100, known-Doppler 27/100, analytic prediction 0.31) and 66 ms.

Chaining looks from the onset until the deadline, still with the per-look threshold, uses the fact that the target is still accelerating. A chain of 36 ms GLRT looks reaches **91/100** with an idle upper bound of 0.04 per minute, because that short test had no evaluation false alarms and the later looks in the chain see a larger Doppler. One 36 ms look at the onset detects 0/100. The information arrives during the 200 ms, not at the first sample.

## Minimum SNR and minimum aperture

These are the smallest grid points whose **point estimate** meets the reliability target and whose evaluation false-alarm upper bound is at most 1 per minute. A Wilson lower bound below the target is marked. No cell confirms 99%: 100/100 has a lower bound of 0.963 on 100 events.

| Target | GLRT bank, full grant | Differential energy, full grant |
|---|---|---|
| 50% | −5 dB on a 150 ms look, 91/100, Wilson lower bound 0.84 | 15 dB on a 150 ms look, 50/100, lower bound 0.40, not confirmed |
| 80% | same −5 dB, 150 ms cell; the lower bound still clears 80% | 20 dB, 150 ms, 87/100, lower bound 0.79, not confirmed |
| 90% | point estimate clears at −5 dB, 150 ms; the lower bound is 0.84 and does not | 25 dB, 96 ms, 94/100, lower bound 0.88, not confirmed |
| 95% | 5 dB on a 96 ms look, 100/100, lower bound 0.963 | 25 dB, 150 ms, 100/100, lower bound 0.963 |
| 99% | not established | not established |

The energy detector at 10 dB does not reach 50% on any fully sampled 6 ms grid, including 150 ms (7/100).

## Why partial grants looked better

Five mechanisms were separated on the saved 10 dB scores.

**Longer gaps raise the energy of a slow tone.** Four samples spread across 66 ms, with its own calibrated threshold, detect 44/100. Twelve samples at 6 ms detect 0/100. The phase step really is larger. This is not an artifact.

**Fewer samples are not helpful once the gap is held fixed.** For the GLRT at a fixed 66 ms aperture, 4 uniform samples detect 39/100, 8 detect 86/100, and 12 detect 99/100. Integration length helps the coherent test. The energy detector’s apparent gain from “fewer samples” in the old study was the wider gap those surviving samples happened to have.

**The wide-gap null is wider, so it needs its own threshold.** The 12-sample, 6 ms energy threshold is 1.155. The 4-sample endpoint statistic needs 1.266 to stay near one false alarm per minute.

**A mismatched threshold inflates both alarms and apparent detections.** Scoring the 4-sample endpoint looks with the 6 ms threshold produces 1,564 idle alarms, about 21 per minute, and 67/100 event alarms. The matched threshold on the same looks produces 102 idle alarms, about 1.4 per minute, and 44/100 detections. Most of the old gap between “partial grant” and “full grant” is this mismatch, including the two-sided likelihood that treats a large negative score as evidence of motion. On a single fully sampled 66 ms look the frozen likelihood now detects 0/100 and has an upper bound of 0.04 per minute. It was never a test of a 0.9 Hz tone.

**False-alarm inflation is avoidable.** The GLRT at 8 endpoint samples over 66 ms detects **100/100** with an evaluation upper bound of **0.95** per minute. Sparse sampling helps when the statistic uses the timestamps. It does not have to be paid for with uncontrolled false alarms. Dividing each squared difference by \(\Delta t^2\), which is what the gap-normalized energy score does, is the wrong correction for clustered samples: the tiny gaps inside a cluster dominate the average, and that score detects 0/100 on the same endpoint design where the GLRT detects 100/100.

The busy mask (about one sample in five removed) and the 5% token bucket (8 of 12 symbols granted) leave the GLRT at 81/100 and 87/100, both with upper bounds at or under 1 per minute for the bucket case (0.95) and the busy case (0.94). Dropping an extra 20% at random, down to 9.6 samples, leaves the GLRT at 82/100 with an upper bound of 0.82. The same masks leave the energy score at 0 to 2 detections out of 100.

## Uniform and nonuniform schedules

At a fixed sample count and a fixed aperture, samples placed in two clusters at the ends beat uniform spacing, because the Doppler baseline is the aperture rather than the mean gap. At 10 dB and 66 ms with 8 samples, uniform spacing detects 86/100 (upper bound 0.76) and endpoint clusters detect 100/100 (upper bound 0.95). At 36 ms with 12 samples the same comparison is 1/100 against 38/100, with both upper bounds at 0.04 and 0.08.

The rule that picked a design from the calibration grid used the false-alarm upper bound on only 25 idle minutes. That bound rejected every 66 ms and 150 ms GLRT cell, including cells that later met the bound on the 75-minute evaluation exposure, and it returned the 36 ms, 12-sample endpoint design (calibration 9/30, evaluation 38/100). That is what the predeclared rule selected. It is not the best cell in the evaluation grid. The grid is a reference. It is not a proof that 38% is the optimum, and it is not a license to quote the best evaluation cell as if it had been chosen in advance.

A 5 ms delay search has the same status. For the GLRT at 66 ms and 10 dB, the delay chosen on calibration (30 ms) and the genie that peeks at the scores both detect 100/100, because the onset-aligned look was already sufficient. For the energy score, the calibration delay of 120 ms detects 17/100 and the score-aware genie detects 37/100. Moving the window later helps a little. It does not make the difference test reliable.

## Clutter, mismatch, and cost

Scaling the clutter amplitude to 0 or to 4 times nominal, and refitting the threshold, leaves the energy score at 0/100 at 10 dB and moves the GLRT from 97/100 to 90/100. Static clutter is cancelled by the difference and by the projection off the constant. It is not the reason the energy score fails.

Pointing the single-frequency test 10 Hz away from the path Doppler detects 95/100 at 10 dB on the 66 ms look. Forcing the template to 0.3 Hz still detects 100/100 on this sample: over 66 ms a 0.3 Hz template and a 0.9 Hz tone are not orthogonal. A 12 ms aperture remains blind for either template.

One look, all eight statistics, takes about 60 µs in a batch of 64 on this machine. The GLRT’s leading cost is one nonuniform inner product per frequency, 11 frequencies at 66 ms, 12 samples, and 64 subcarriers.

## What this does and does not settle

The published differential-energy detector cannot see the onset of these trajectories at 10 dB. A coherent test that treats clutter as an unknown constant and uses the sample times can, including under the 1-per-minute rule, once the aperture is long enough for a ~1 Hz tone (66 ms with the frequency known, or 96 ms with a small bank). The analytic noncentrality matches the Monte Carlo, so the result is the signal model rather than a scoring accident.

This is a development comparison, not the confirmatory holdout. One hundred events cannot support a 99% claim. The false-alarm upper bounds near 1 per minute are sensitive to the 25-minute calibration set, and a bank that is legal on that set can come out slightly over on evaluation. The known-Doppler row uses the path. A deployed filter bank does not.
