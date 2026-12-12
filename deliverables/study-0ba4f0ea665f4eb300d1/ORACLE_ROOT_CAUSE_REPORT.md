# Oracle Root-Cause Report

**Study:** `study-0ba4f0ea665f4eb300d1`  
**Frozen execution commit:** `761403c9bb841082c561c38d84f72b5aa9ae78c1`  
**Evidence class:** SYNTHETIC  
**Scope:** diagnostic investigation only; no confirmatory study was run or changed.

## 1. Question

The perfect-onset Oracle produced:

- timely: 0/24
- late: 10/24
- missed: 14/24

The question is whether this reflects a software/timestamp defect, a resource limit, or a legitimate physical/detector limit. A poor Oracle is not automatically an upper bound, but it must be explained before any algorithm is tuned against it.

## 2. Inputs and audit method

The original Oracle was rerun only as a diagnostic on the frozen test seeds
5000–5029 with the frozen parameters: 200 ms deadline, 5% budget, useful cue,
`A=8`, `h=2`, `mu=0.1`, and a 66 ms burst look. The runs are not new
confirmatory evidence and do not replace the frozen study.

Every eligible event was extracted with:

- ground-truth onset, end, and deadline;
- Oracle request and first grant timestamps;
- granted and denied acquisitions in the near-event window;
- acquisition duration and request-to-sample latency;
- detector update time, statistic, and accumulator before/after each update;
- alarm timestamp, outcome, and failure reason.

Source files:

- `artifacts/audit/study-0ba4f0ea665f4eb300d1/oracle_root_cause/oracle_event_diagnostics.csv`
- `.../oracle_traces.csv`
- `.../oracle_reference_comparison.csv`
- `.../oracle_v2_event_diagnostics.csv`
- `.../ideal_observation_by_seed.csv`

Reproduce:

```bash
cd /home/tanglab/Desktop/TheVOC
PYTHONPATH=src python3 scripts/oracle_root_cause.py
```

## 3. Quantitative result of the original Oracle

All 24 events are covered by a look, and all 24 have post-onset samples before
the deadline. The failure is not missing observations.

| Quantity | Value |
|---|---:|
| Eligible events | 24 |
| Events with a covering look | 24/24 |
| Events with post-onset samples before deadline | 24/24 |
| Near-event looks per event | exactly 2 |
| Covering looks per event | exactly 1 |
| Post-onset looks per event | exactly 2 |
| Post-onset samples per event | 11 |
| Request-to-first-sample latency | 0.5 ms |
| Acquisition duration | 66 ms |
| Processing delay | 1.5 ms |
| Detector threshold `A` | 8 |
| Max accumulator after onset, range | −2.000 to 7.118 |
| Max accumulator after onset, mean | 0.779 |
| Events crossing `A` before deadline | 0 |
| `threshold_not_crossed` | 13 |
| Late alarms | 11 |
| Late alarm latency after onset | 423.5–1063.5 ms |
| Late alarm delay after deadline | 223.5–863.5 ms |

The 11 late events are not a separate scheduling success: they cross threshold
only after the deadline. The 13 missed events never cross threshold before the
deadline.

### Budget is not globally exhausted

The episode cap is 4,000 resource elements. The Oracle used 762–822 elements
(mean 790.7), leaving 3,178–3,238 (mean 3,209.3) unspent. Near each event it
requested 24 slots, was granted 15, and was denied 9 by the local token bucket.
The event is therefore not failing because the whole episode budget is gone;
local admission reduces the look from 24 to 15 samples but still leaves 11
post-onset samples.

### Processing and timestamps are not the primary cause

The request-to-first-sample latency is 0.5 ms, processing is 1.5 ms, and the
look duration is 66 ms. Removing processing delay raises timely detections only
from 0 to 1. Unlimited budget also gives 0 timely. Neither is the dominant
bottleneck.

## 4. Per-event evidence

Full records are in `oracle_event_diagnostics.csv`. The compact table below
shows the onset, first grant, post-onset sample bounds, maximum accumulator,
alarm, and classification.

| Seed | Onset (s) | First grant (s) | Post samples (s) | max W | Alarm (s) | Outcome |
|---:|---:|---:|---|---:|---:|---|
| 5000 | 13.292 | 13.259 | 13.295–13.395 | 5.362 | — | missed; threshold |
| 5003 | 24.097 | 24.064 | 24.100–24.199 | 5.879 | 24.521 | late |
| 5005 | 3.129 | 3.096 | 3.132–3.231 | −2.000 | — | missed; threshold |
| 5006 | 3.125 | 3.092 | 3.128–3.227 | −2.000 | 4.189 | late |
| 5007 | 3.124 | 3.091 | 3.127–3.227 | −1.694 | — | missed; threshold |
| 5009 | 3.133 | 3.100 | 3.136–3.235 | −1.397 | — | missed; threshold |
| 5010 | 3.169 | 3.136 | 3.172–3.271 | −1.123 | — | missed; threshold |
| 5011 | 3.125 | 3.092 | 3.128–3.227 | −1.767 | — | missed; threshold |
| 5012 | 3.118 | 3.085 | 3.121–3.221 | −2.000 | — | missed; threshold |
| 5013 | 3.108 | 3.075 | 3.111–3.211 | −1.355 | — | missed; threshold |
| 5014 | 3.103 | 3.070 | 3.106–3.205 | 0.520 | 3.527 | late |
| 5017 | 3.114 | 3.081 | 3.117–3.217 | −1.625 | — | missed; threshold |
| 5018 | 3.105 | 3.072 | 3.108–3.207 | −0.459 | 3.849 | late |
| 5020 | 3.114 | 3.081 | 3.117–3.217 | −1.468 | 3.859 | late |
| 5021 | 29.491 | 29.458 | 29.494–29.593 | 3.571 | 29.915 | late |
| 5022 | 17.000 | 16.967 | 17.003–17.103 | 2.272 | — | missed; threshold |
| 5022 | 36.384 | 36.351 | 36.387–36.487 | 6.000 | 36.809 | late |
| 5023 | 3.086 | 3.053 | 3.089–3.189 | 6.000 | 3.511 | late |
| 5024 | 3.507 | 3.474 | 3.510–3.609 | −0.654 | — | missed; threshold |
| 5025 | 35.097 | 35.064 | 35.100–35.199 | 7.118 | 35.521 | late |
| 5026 | 3.126 | 3.093 | 3.129–3.229 | −0.066 | 3.871 | late |
| 5027 | 3.109 | 3.076 | 3.112–3.211 | −2.000 | — | missed; threshold |
| 5028 | 3.174 | 3.141 | 3.177–3.277 | −0.799 | — | missed; threshold |
| 5029 | 3.132 | 3.099 | 3.135–3.235 | 2.382 | 3.877 | late |

## 5. Representative timeline: seed 5000

| Time (ms) | Event |
|---:|---|
| 13,226 | Oracle requests the covering look |
| 13,258.5 | Request reaches admission |
| 13,259–13,325 | Eight granted samples acquired (66 ms look) |
| 13,265 | First detector update: `z=-0.0477`, `W=-2` |
| 13,292 | Motion onset |
| 13,295 | First post-onset sample |
| 13,325 | Last sample of the covering look |
| 13,328 | Oracle requests the post-onset look |
| 13,335–13,395 | Seven granted post-onset samples |
| 13,396.5 | Detector update: `z=0.1938`, `W=5.362` |
| 13,492 | Deadline |
| 13,716.5 | Next detector update; after the deadline |
| — | No alarm; reason `threshold_not_crossed` |

The covering look straddles the onset: about 33 ms of its 66 ms window is
pre-onset. Its statistic is negative. The second look is productive, with an LLR
of about 7.36, but the accumulator starts at −2 and reaches only 5.36. Since the
LLR is capped at about 8, a single look cannot cross `A=8` from a negative
accumulator.

## 6. Root causes, in order

1. **Scheduling horizon is too short after onset.** The original Oracle removes
   an event from `upcoming` 50 ms after onset. That permits exactly two near-event
   looks: one covering look and one post-onset look. No third look is requested
   before the deadline. This is the first correctable defect and is versioned as
   `oracle_v2` (1 s post-onset horizon) rather than changing the frozen Oracle.
2. **The detector threshold requires more than one productive look when W<0.**
   `A=8`, the LLR is capped at about 8, and the accumulator is often −2. One
   covering/post look cannot reach threshold. The best post-onset LLR observed in
   seed 5000 is 7.36; the maximum accumulator over all events is 7.118, still
   below 8.
3. **The look window is centered on onset and partly wasted on pre-onset
   samples.** The covering look uses only part of its 66 ms window after onset;
   its statistic can be negative even though the event is real. Starting at or
   just before onset and reserving a full post-onset window is preferable to
   centering.
4. **Local token-bucket denial reduces the measurement burst.** Nine of 24
   requested near-event slots are denied. The episode budget is not exhausted
   (only about 20% used), so this is a local admission/refractory interaction,
   not a global budget shortage.
5. **Processing and timestamps are small effects.** The 1.5 ms processing delay
   and 0.5 ms request-to-sample latency are too small to explain 423–1063 ms
   late alarms. There is no evidence of timestamp misalignment.
6. **Detector calibration is not transferable to dense observation.** The
   continuous-sensing reference detects 9/24 timely but produces 1,154 false
   alarms. The frozen threshold is calibrated for sparse looks; it is not a
   dense-sensing detector. This is a separate calibration problem, not a reason
   to tune the threshold on test data.

## 7. Diagnostic references

| Reference | Timely | Late | Missed | False alarms | Interpretation |
|---|---:|---:|---:|---:|---|
| Perfect-onset Oracle, 5% | 0 | 10 | 14 | 7 | Frozen reference |
| Unlimited-budget Oracle | 0 | 5 | 19 | 1 | Budget is not the primary limit |
| Zero-processing Oracle | 1 | 8 | 15 | 13 | Processing is not the primary limit |
| Pre-onset Oracle | 0 | 10 | 14 | 7 | Reservation alone is insufficient |
| Oracle v2, 1 s horizon | 7 | 12 | 5 | 8 | Corrects the horizon defect; still detector-limited |
| Continuous sensing, 100% | 9 | 6 | 9 | 1,154 | Dense sensing exposes threshold/FA calibration |
| Ideal-observation detector | 24 | 0* | 0* | — | Every onset has pre-deadline samples; ideal detector would see all |

\* The ideal-observation row is an offline counterfactual that treats any
post-onset sample before the deadline as immediately detectable. It does not
claim a physically realizable detector; it isolates scheduling coverage.

## 8. Corrections implemented

- **`oracle_v2`**: a separately named, versioned diagnostic Oracle with a 1 s
  post-onset search horizon. It preserves causality: it uses only the known
  onset time, never future motion evidence, and still uses the common detector.
  It improves timely detections from 0/24 to 7/24 and reduces missed detections
  from 14 to 5, but remains detector-limited (12 late, 5 missed). It is not
  presented as a finished algorithm.
- **`uses_onsets` policy flag**: the engine previously supplied onset context
  only when the literal policy name was `oracle`. Subclasses and versioned
  Oracles silently received no onsets. The flag fixes this diagnostic
  implementation defect; the frozen Oracle's behavior is unchanged.
- **Detector-update trace**: `EpisodeResult.detector_updates` now records time,
  look id, sample count, statistic, `W_before`, `W_after`, and alarm flag. This
  makes the accumulator shortfall auditable.
- **Regression tests**:
  - `test_oracle_requests_a_look_covering_onset`
  - `test_oracle_detector_trace_records_updates`
  - `test_oracle_v2_extends_post_onset_search`

The original Oracle and the frozen study remain unchanged. `oracle_v2` is a
diagnostic/candidate for the next study, not a replacement result.

## 9. Scientific interpretation

Perfect onset knowledge removes uncertainty about *when* to look. It does not
remove the need to acquire enough physical evidence and to accumulate it above a
false-alarm-controlled threshold. In this study the limiting quantity is the
number of productive post-onset looks, not the timestamp, the global budget, or
the processing delay. The Oracle is therefore a poor reference, not a bug in the
event clock and not an upper bound on achievable performance.

The correct next step is not to tune `A` on the test set. It is to design a new
study with a prespecified post-onset acquisition policy, a threshold selected on
development data, and an event count sized for the paired effect and
false-alarm bound. That work belongs to the next phase.

## 10. Limits of this diagnosis

- The diagnostic reruns use the frozen synthetic channel, traffic and motion
  model; they do not establish measured-radio behavior.
- The ideal-observation counterfactual is not a physical detector and is not a
  claim of achievable performance.
- The continuous-sensing reference is a diagnostic policy, not a calibrated
  production policy; its high false-alarm count is evidence of calibration
  sensitivity, not a deployment result.
- No new confirmatory seeds were used. The original study remains the only
  confirmatory synthetic result.
