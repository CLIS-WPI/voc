# Minimum sensing cost

Development seeds 4000–4119, 105 eligible events, frozen detector \(A=8\), analytic channel at the configured 10 dB unless a row says otherwise. Deadline 200 ms. False-alarm point rate and its 95% Poisson upper bound use idle time outside annotated events (about 75 idle minutes; zero observed alarms imply an upper bound of 0.040 per minute).

## Answer

At 10 dB, no online schedule in this audit reaches a confirmed 50% timely-detection rate inside 200 ms, and none reaches 80%, 90%, 95%, or 99%.

Two observations have to be kept apart. The token bucket can grant every requested symbol. The channel still drops a symbol when the opportunity is busy, and `motion_score` then subtracts samples that are no longer 6 ms apart. The offline reference below keeps every symbol and applies no busy mask.

| Observation of one look, deadline 200 ms | Timely | Wilson 95% interval |
|---|---:|---|
| 66 ms, every symbol, started at the onset | 0/105 | 0 to 0.035 |
| 66 ms, genie placement after seeing the score | 5/105 | 0.021 to 0.107 |
| 148.5 ms, 12 symbols, every symbol, started at the onset | 28/105 | 0.191 to 0.358 |
| 148.5 ms, genie placement after seeing the score | 59/105 | 0.466 to 0.653 |
| Online, 148.5 ms, bucket grants all 12 requests, busy mask still on | 50/105 | 0.383 to 0.571 |

The online 50/105 cell has mean latency 150 ms, so the alarm is the first look, and its idle false-alarm upper bound is 0.040 per minute because the policy takes no idle samples. It exceeds the full-sample onset placement (28/105). Busy deletions are the difference: the same mechanism that raises the alarm rate when the bucket itself denies symbols.

The native online policy, with the bucket granting all 12 symbols of the 66 ms look, detects 4/105 (Wilson 0.015 to 0.094) at a mean latency of 137 ms. Those four alarms are second looks. The first look is the 0/105 row above.

The genie row of 59/105 is the highest single-look placement bound in the audit. Its point estimate is 56%, and its Wilson lower bound is 46.6%, so the sample does not confirm 50% even for a scheduler that sees the score before choosing the start. It leaves 80%, 90%, 95%, and 99% unmet. The genie is not an online policy.

## What “fully granted” means

The token bucket holds 1.5 probes and refills at the configured budget. Below about 10% for a 12-symbol look, some symbols are denied. Denied symbols widen the remaining gaps. `motion_score` does not account for the gap, and the likelihood was fit on regular 6 ms spacing, so a thinned look is a different statistic. Event-window alarm rates are higher in that regime and fall once every symbol is granted:

| Geometry | Budget | Symbols granted | Timely at 200 ms |
|---|---:|---|---:|
| 7 symbols, 6 ms step (36 ms) | 2.5% | 3 of 7 | 88/105 |
| same | ≥ 10% | 7 of 7 | 34/105 |
| 12 symbols, 6 ms step (66 ms) | 5% | 8 of 12 | 23/105 |
| same | ≥ 10% | 12 of 12 | 4/105 |
| 12 symbols over 148.5 ms | 2.5% | partial | 75/105 |
| same | ≥ 10% | 12 of 12 | 50/105 |

The 88/105 and 75/105 cells meet a literal reading of the scorer at a configured budget of 2.5%, with a realized episode fraction of about \(7.5 \times 10^{-5}\) to \(1.0 \times 10^{-4}\). They are the minimum configured budgets at which the point estimate exceeds 50% and 80% for the prespecified delay-0 policy. The Wilson lower bound on 88/105 is 0.756, so the sample confirms 50% and does not confirm 80%. Those cells are partial-grant statistics. They are not the cost of the detector that was calibrated.

## False-alarm constraint

The onset-gated scheduler does not sense during idle time, so its idle false-alarm count is zero and the Poisson upper bound is 0.040 per minute. That satisfies the numerical rule for this policy. It does not show that the detector satisfies the rule.

The same frozen detector, run continuously at 100% budget on the 6 ms symbol grid:

| Aperture | Timely | False alarms per idle minute | 95% upper bound |
|---|---:|---:|---:|
| 12 ms (3 symbols) | 20/105 | 54.8 | 56.3 |
| 18 ms | 24/105 | 46.7 | 48.0 |
| 36 ms | 29/105 | 7.19 | 7.72 |
| 48 ms | 16/105 | 0.79 | 0.98 |
| 66 ms | 7/105 | 0.027 | 0.084 |
| 96 ms | 0/105 | 0 | 0.040 |
| 150 ms | 0/105 | 0 | 0.040 |

The apertures whose onset-gated alarm rates look high are the ones that false-alarm many times per minute when sensing is left on. The 48 ms aperture is the best continuous cell whose upper bound still meets 1 per minute: 16/105 timely, point rate 0.79 per minute, upper bound 0.98. The 66 ms aperture detects 7/105 with an upper bound of 0.084. No continuous-sensing cell meets both 50% timely detection and 1 false alarm per minute.

## Targets at 200 ms and 10 dB

| Reliability target | Full-sample look at the onset | Score-aware genie, one look | Online policy, bucket grants every request | Literal scorer, partial grants allowed |
|---|---|---|---|---|
| 50% | not reached (0/105 at 66 ms; 28/105 at 148.5 ms) | point estimate 59/105 on the 148.5 ms look; Wilson lower bound 0.466 | not reached (4/105 at 66 ms; 50/105 at 148.5 ms, and that cell still drops busy symbols) | point estimate yes at 2.5%, 36 ms aperture, 88/105; Wilson lower bound 0.756 |
| 80% | not reached | not reached | not reached | point estimate 84/105 at a 12 ms aperture and ≥ 10% budget; Wilson lower bound 0.714; continuous false-alarm rate 55/min |
| 90% | not reached | not reached | not reached | not reached |
| 95% | not reached | not reached | not reached | not reached |
| 99% | not reached | not reached | not reached | not reached |

Even 105/105 would have a Wilson lower bound of 0.965 on this sample. A 99% claim is not available from 105 events.

## Where the cost would have to move

At a 30 dB echo, the fully granted native 66 ms look detects 105/105 events, every one at the 67.5 ms completion bound, with the onset-gated false-alarm upper bound of 0.040 per minute. At 20 dB the same cell detects 76/105 (Wilson 0.632 to 0.800). At 0 dB and −10 dB it detects 0/105. Continuous-sensing false alarms were not remeasured at 20 or 30 dB.

The binding quantity at the configured 10 dB point is the motion score, not the refill rate once the refill is high enough to buy the whole look. Raising the sensing budget from 10% to 100% does not add timely detections for a fully granted look.
