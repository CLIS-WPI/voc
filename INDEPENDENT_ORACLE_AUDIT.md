# Independent Oracle audit

**Code audited:** commit `f51a1e57e8e99f0ac2d6bef77e94e54662295081` on `recovery/e2e-20261212`, in an isolated worktree. The recovery working tree was not modified.

**Question.** If the scheduler knows the physical onset exactly, what sensing cost is required to detect the event within 200 ms at a false-alarm rate of at most 1 per idle minute?

**Sample.** Development seeds 4000–4119 (120 worlds, 105 eligible events). Train seeds 1000–1029, validation 2000–2009, pilot 3000–3009, historical test 5000–5029, and the reserved range 10000–11499 were not used for evaluation. The frozen score densities and the frozen threshold \(A=8\) come from the historical study assets. This is a development diagnostic, not a confirmatory result.

## What the implemented Oracle actually does

`OraclePolicy` is allowed to see onset times and is still required to use the common detector. Four implementation choices dominate its behavior.

1. **The onset leaves the schedule 50 ms after it occurs.** The future list keeps an onset only while `onset > t - 50 ms`. After that, the event is no longer a reason to look. A 66 ms aperture plus the 1.5 ms processing delay already consumes that horizon.
2. **The look is centered on the onset.** The first symbol is placed near `onset - span/2`. For the native 66 ms look, about half of the symbols fall before the annotated onset, while the speed at onset is only the 0.10 m/s crossing.
3. **The Oracle never calls `DetectorState.recover`.** The drift `mu = 0.1` per decision tick is used by the DE-CuSum and fused policies. It does not lift the Oracle accumulator. After a negative update the state sits at the floor \(W=-h=-2\) until a later measurement moves it.
4. **Idle time is still probed.** When no event is near, a stale look is requested once the gap since the last completion reaches 180 ms, subject to the 250 ms cooldown. Those idle looks are real false-alarm opportunities, and a negative idle score pins \(W\) at \(-2\) before the event.

`OracleV2Policy` extends the post-onset list to 1 s and still centers the look. It is a longer search, not an optimal schedule. The package comment already says the Oracle is not a proved optimum. The measurements below agree.

On the native 66 ms geometry at a 200 ms deadline, the current Oracle detects 2/105 events at a 5% budget (29 false alarms in 4,488 idle seconds, 0.39 per minute) and 0/105 once the budget is 10% or higher. An onset-aligned online policy with the same aperture detects 4/105, at a mean latency of 137 ms. That latency is a second look: the first look completes at 67.5 ms. An offline evaluation that keeps every symbol, ignores the busy mask, and starts the same look at the onset detects 0/105 on that first look. A genie that may slide the look to any start inside the deadline, after seeing the score, detects 5/105. The centering and the 50 ms cutoff are real defects. A complete 66 ms observation placed on the onset still does not cross \(A=8\).

## Detector

The frozen likelihood is a pair of Gaussians fit on training windows:

| Class | Mean | SD | Count |
|---|---:|---:|---:|
| Idle | −0.001 | 0.047 | 35,226 |
| “Moving” | 0.106 | 0.145 | 744 |

A window is labeled moving when its start time falls inside an annotated event. The positive class therefore mixes the slow onset, the peak, and the stop. The alternative is wider than the null, so the log-likelihood ratio is two-sided. With the clip at \(\pm 8\):

- \(z=0\) gives LLR \(-1.40\).
- \(z \ge 0.202\) gives LLR \(+8\).
- \(z \le -0.228\) also gives LLR \(+8\). A score of \(z=-0.5\), which is a quiet window, saturates the alarm statistic.

The accumulator is \(W \leftarrow \max(-2, W+\ell)\) and alarms at \(W \ge A\). From the floor, one clipped update reaches at most 6. With the frozen \(A=8\), one update cannot alarm after any update that pinned the state at \(-2\). From the initial state \(W=0\), one update alarms only if the LLR is saturated.

`configs/confirmatory.yaml` and `frozen_plan.yaml` on this commit still contain `decusum_A: 4.0`. The historical frozen study parameter is \(A=8\). The audit uses \(A=8\). At \(A=4\), the same onset-aligned 66 ms policy detects 64/105 events at a 5% budget and 18/105 when the look is fully granted. Lowering the threshold does not produce a reliable full-look detector, and \(A=4\) has not been recalibrated to the 1/min rule on this sample.

`motion_score` sorts samples and averages squared consecutive differences. It does not divide by the time gap. Dropping symbols, or spreading the same 12 symbols over a longer aperture, changes the physical phase step while the likelihood still assumes the training gap. That is why partial admission can raise the event-window alarm rate: the retained pairs are farther apart, and the short or thinned score has a heavier tail.

## Scheduler and timing

The common scheduler refills `budget_fraction` tokens per 0.5 ms slot and holds at most 1.5 tokens. One probe costs one token, so the bucket cannot pay for a burst of probes saved earlier in the episode. Exact admission of one isolated look, starting from a full bucket:

| Aperture | Symbols | Spacing | Budget | Symbols granted | Score possible |
|---|---:|---:|---:|---:|---|
| 12 ms | 3 | 6 ms | 0.5% or 1% | 1 | no |
| 12 ms | 3 | 6 ms | 2.5% or 5% | 2 | yes |
| 12 ms | 3 | 6 ms | ≥ 10% | 3 | yes |
| 66 ms | 12 | 6 ms | 5% | 8 | yes |
| 66 ms | 12 | 6 ms | ≥ 10% | 12 | yes |
| 148.5 ms | 12 | 13.5 ms | ≥ 10% | 12 | yes |

“Score possible” means the grant count meets `max(2, L/3)`. Cells below that line produced 0 timely detections, which matches the admission identity.

A decision is evaluated every 2 ms. Control plus lead is 1 ms. The score is delivered 1.5 ms after the last symbol. A look that alarms only at completion cannot alarm earlier than the aperture plus 1.5 ms. For the native look that bound is 67.5 ms. It is achieved at 30 dB SNR: 105/105 events, every alarm at 67.5 ms.

The 250 ms cooldown, when it is enforced, forbids a second look inside a 200 ms deadline. The onset-aligned policy with cooldown on detects 1/105 events at 5% and 0/105 at 100%. The current Oracle skips the cooldown while an event is “near,” so the cooldown is not what limits the Oracle during the event. It does limit any policy that obeys it.

Busy opportunities are an independent 20% mask. Removing them at the native 66 ms look changed the 5% result from 23/105 to 11/105 and the full-grant result from 4/105 to 1/105. Lost probes are not the binding failure. Setting the processing delay to zero changed 23/105 to 16/105 at 5% and 4/105 to 3/105 at full grant. Processing delay is not the binding failure either.

## Resource accounting

Requested, granted, shared, and denied counts conserve in `CommonScheduler.conservation_ok`. The realized cost reported here is used slots divided by episode slots. An onset-gated policy that looks only for a few hundred milliseconds in a 40 s episode has a realized fraction near \(10^{-4}\) even when the configured budget is 10% or 100%. The configured budget is a refill rate. It is not the fraction of the episode that gets used. Both numbers are in `feasibility_results.csv`.

## Information available to each reference

| Reference | Onset time | Token bucket | Busy mask | Detector |
|---|---|---|---|---|
| Current Oracle | yes, with a 50 ms cutoff and a centered window | yes | yes | frozen \(A=8\) |
| Oracle v2 | yes, for 1 s, still centered | yes | yes | frozen \(A=8\) |
| Onset-gated chain | yes; first symbol at onset + delay; stops after the alarm | yes | yes | frozen \(A=8\) |
| Unlimited capacity | same chain | capacity \(10^6\), budget 100% | yes | frozen \(A=8\) |
| Continuous sensing | no | yes | yes | frozen \(A=8\) |
| Ideal sample coverage | yes | yes | a used sample must exist | ignored |
| Offline genie | yes, and the realized scores choose the window | no | no | frozen \(A=8\) |

The genie is an upper bound on placement. It is not a scheduler that can be run online.

Only three pairs of eligible events occur in these 120 worlds, none closer than the 1 s refractory period (median gap 24 s). This sample does not test refractory collisions between events.
