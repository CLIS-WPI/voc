# Paused status after independent review

Execution paused at the user's request. No new experiments were started after
the pause request. The prior-audit development command was interrupted before
writing a result; no `prior_audit.json` was produced.

## Continuous sensing correction

Both references now produce actual detector updates in all 150 development
worlds.

| Reference | Looks | Granted slots | Updates | Valid | Invalid | Alarms | Timely | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Physical aperture | 1,500,000 | 3,000,000 | 1,500,000 | 960,182 | 539,818 | 5,848 | 70 | 20.00% |
| Budgeted 5% | 333,300 | 555,600 | 333,300 | 142,121 | 191,179 | 4,795 | 34 | 3.70% |

The budgeted reference uses a 20-slot sample spacing and a 10-slot initial
offset so both samples can be granted under the token capacity. Explicit checks
`all_worlds_have_updates=True` and `all_worlds_have_valid=True` pass.

## Negative communication value

Independent paired cluster bootstrap over the 150 development worlds, using the
same event records:

- fused minus no-comms failure: **+0.146757** (95% CI +0.0625 to +0.2302)
- fused minus sham failure: **+0.116631** (95% CI +0.0310 to +0.2016)
- negative pairs: 26 of 129
- cause labels: 21 `late_detector`, 5 `scheduling_displacement`
- timeline: fused sees more post-onset samples but evidence arrives late or is
  displaced after an early cue-triggered look; no-comms acquires a later,
  stronger look that alarms before deadline.

Per-event timelines are in `negative_value_events.csv` and
`negative_value_timelines.csv`.

## Prior audit

Forecast identity now uses `forecast_id` plus `forecast_created_ns`, and detector
updates record the prior forecast ID. Cached cue log-odds are applied only to a
new forecast vintage. The attempted 50-world prior audit was interrupted; its
script is preserved as `scripts/prior_audit.py`, but no result is claimed.

## State

- Release: HOLD.
- No confirmatory execution.
- Existing historical studies preserved.
- The previous 1,500-world plan remains unusable after the code corrections.
- The main image `sha256:75b5cad...` predates the latest uncommitted code
  corrections; a new image/freeze is required before any future run.
