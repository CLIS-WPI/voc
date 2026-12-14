# Phase 5 Results and Limitations

Study branch `study/voc-phase5-cue-control`. Design lock commit `f692eda5c542576b209df37ce77be276659c7486` (pushed before any outcome existed). The locked evaluation was executed once (5,922 recipient worlds, 5,922 paired donor worlds, 355.6 s, not resumed).

## Results

The study compared three arms in the corrected Phase 4 continuous-time generator (TASK_DRIVEN, 10 dB, 200 ms deadline, 5% cap): A, the uniform sensing-only baseline (N6_G180); B, the fixed H266 cue policy fed the recipient world's own forecast stream; and C, the same H266 policy fed the causal forecast stream of an independent donor world. The reserved set contained 3,442 event-bearing worlds, which met the pre-registered target (exact McNemar power at least 90% for a 3 pp effect). The primary analysis used one event per event-bearing world, chosen by a pre-declared hash rule. V is the reduction in failure probability (late or missed) relative to B, in percentage points.

| Contrast | V (pp) | 95% interval | Net wins | Exact McNemar p | Holm p |
|---|---|---|---|---|---|
| B over A | +3.54 | [1.81, 5.27] | +122 | 6.8e-05 | 6.8e-05 |
| B over C | +4.59 | [2.69, 6.49] | +158 | 2.6e-06 | 5.1e-06 |
| C over A (descriptive) | -1.05 | [-2.29, 0.19] | -36 | 0.108 | not tested |

Failure probabilities in the primary sample were 51.3% (A), 52.4% (C) and 47.8% (B). Both pre-registered B comparisons met the joint advantage rule (both lower bounds above zero and both raw p below 0.05). All qualifying conditions held: the marginal balance gate between B and C (largest relative difference 3.1% against a 5% tolerance), cost match (realized sensing cost about 0.958% for each of A, B and C; the largest difference was 0.001 pp), the false-alarm upper bound (0.585 to 0.588 per valid idle minute against a limit of 1), and the integrity checks. The table-driven conclusion is therefore "B beats A and C": evidence of useful cue alignment and a net practical gain in this simulated setting.

Sensitivity analyses agreed in sign. Pooling all 4,807 eligible events gave +3.29 pp (B over A, interval [1.79, 4.80]) and +4.74 pp (B over C, [3.09, 6.39]) with a paired world-cluster bootstrap; world-weighted estimates were +3.20 and +4.39 pp. The pooled estimate for C over A was -1.46 pp ([-2.53, -0.42]), which is descriptive only. In an offline histogram, 43.0% of events had a B trigger within 400 ms before onset, against 0.35% for C and 0.46% for B triggers placed in another world, so the B advantage over C is accompanied by direct evidence of temporal alignment. The independent recount reproduced every count, interval, p value, bootstrap summary and the identity V(A,B) = V(C,B) + V(A,C) (`all_ok: true`).

## Limitations

- All evidence is from a simulator. The forecast stream and the motion that it anticipates come from the same generator, which specifies the traffic-to-motion lead. B minus C measures the value of correct pairing under that design. It is not a measurement of real traffic, real motion, real deployments or any hardware, and no external-validation claim is made.
- A single operating point was tested (10 dB, 200 ms deadline, 5% cap, 66 ms native aperture, zero added forecast queue delay, H266). The result does not extend to other settings.
- The effect is modest in absolute terms. Even with the cue, 47.8% of primary events were late or missed, and realized sensing cost was about 0.96% of the budget in all arms, far below the 5% cap.
- B produced 3.1% more triggers per valid minute than C (rate-ratio interval 0.98 to 1.09). This is inside the pre-declared tolerance, and the extra triggers are the event-aligned ones, so the difference is a consequence of alignment and not a separate confounder. The difference was not adjusted away.
- The sham arm C was slightly worse than A in the point estimate (-1.05 pp primary, -1.46 pp pooled). The primary interval includes zero and the pooled interval does not. This was not a pre-registered claim. A plausible reading is that misaligned cues displace uniform looks, and the study did not test it.
- The independent verifier recomputes counts, tests, intervals and bootstraps from the stored per-event classifications. It does not re-simulate or re-score the worlds, so scoring correctness rests on the engine's tests and on the 24-unit clean-checkout replay (all arms, streams and hashes identical), not on the verifier.
- The primary sample uses one event per world. The pooled all-event analysis is a sensitivity analysis and accounts for within-world clustering only through the bootstrap.
- The historical 1,500-world confirmation and earlier reserved studies remain on hold and were not run.
