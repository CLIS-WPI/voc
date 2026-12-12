# Statistical Power Analysis

**Status:** design analysis for the next synthetic study; not confirmatory
evidence. The original `study-0ba4f0ea665f4eb300d1` remains unchanged.

## 1. What the current study provides

Primary comparison: `fused_s2` versus `fused_s2_nocomms`, useful cue, 5% budget,
200 ms deadline, 24 eligible events in 23 event-bearing worlds.

- fused timely: 6/24
- no-comms timely: 4/24
- world-mean failure difference: −8.70 percentage points
- pooled event-weighted difference: −8.33 percentage points
- 95% CI includes zero

The 30 policy-world runs do not equal 30 independent events. The independent
unit is the event; repeated policy runs and repeated observations of the same
trajectory do not increase the event count.

## 2. Event-level paired outcomes

The eligible-event analysis is 24 events. The observed discordance pattern is
approximately:

| Outcome | Count |
|---|---:|
| both timely | 12 |
| fused only timely | 2 |
| no-comms only timely | 0 |
| neither timely | 10 |

This is consistent with the reported two-event difference. It is a small
sample, and the confidence interval includes zero.

## 3. Normal-approximation power

Using a paired binary normal approximation with two-sided α = 0.05 and the
observed discordance proportions (2/24 vs 0/24):

| Target power | Required independent eligible events |
|---|---:|
| 80% | 92 |
| 90% | 122 |

These are approximate design numbers, not guarantees. They assume the observed
discordance is stable and that events are independent. A conservative design
should add margin for uncertainty in the event rate and for heterogeneity across
worlds.

## 4. False-alarm exposure

The observed 5% false-alarm count is 17 for fused and 16 for no-comms over
1,124.79 eligible idle seconds (18.75 min). The point rates are 0.907/min and
0.853/min, but the one-sided 95% upper bounds are 1.360/min and 1.296/min.

At an observed rate near 0.9/min, roughly **300 eligible idle minutes per arm**
are needed before a one-sided upper bound is expected to fall below 1/min. The
current 18.75 min is far short. A study with 1,000 events and a realistic event
rate provides ample idle exposure, but the exposure must be computed from the
actual worlds, not inferred from the number of policy runs.

## 5. Recommended next design

- At least **1,000 independent eligible events** for the primary comparison,
  exceeding both the 80% and 90% approximations.
- Fresh test seeds; retain the original 5000–5029 study as a separate result.
- Keep the primary operating point at 5% budget and 200 ms deadline.
- Prespecify secondary sweeps over lead, loss, load, SNR, budget and deadline.
- Size idle exposure to at least **300 min per arm** at the observed false-alarm
  rate; more if the observed rate is higher.
- Preserve event-level records and cluster by world/session, not by policy run.
- Report the paired effect with a confidence interval and both pooled and
  world-mean estimands.

## 6. Boundary

The 24-event confirmatory result is underpowered for a small effect. This does
not justify reusing the same events or tuning on the test set. The next study
must be frozen before execution, and its event count and idle exposure must be
reported independently of the number of policy runs.
