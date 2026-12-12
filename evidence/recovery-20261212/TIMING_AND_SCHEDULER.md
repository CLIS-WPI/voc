# Timing and Scheduler Audit (Section 3, D02/D04)

## Timing contract

- Decision tick: 2 ms (`tick_slots=4`, slot 0.5 ms).
- Control + lead delay: 1 ms.
- Processing delay: 1.5 ms; acquisition: 66 ms basic look.
- Cooldown: 250 ms; maximum gap: 180 ms; deadline: 200 ms.
- Detector recovery: `mu=0.1` per decision tick. From `W=-2`, zero is reached
  after exactly 20 recoveries (40 ms). This is covered by
  `tests/test_scheduler_timing.py`.
- The observed no-comms request spacing is 320 ms (mode/median) for both
  budgets. The spacing is not enforced by random jitter.

## State precedence

The implemented precedence is: pending look > hard token/episode cap > cue
trigger/latch > fallback maximum-gap > cooldown. If a hard constraint denies a
request, the denied request still receives one terminal decision row and the
next fallback remains governed by the same clock. The former duplicate completion
row for a completely denied look was confirmed and fixed; the decision list is
now deduplicated by look GID. Regression: `test_completely_denied_look_still_completes_once`.

## Atomic ledger fields

Each admission now carries `tokens_before` and `tokens_after`; the resource
ledger writes both, including denied/shared requests. A rejected request can
refill tokens before denial, so token balance is not assumed monotone. Regression:
`test_ledger_records_tokens_before_and_after`.

## Every-request reconciliation

A completely denied look now has exactly one terminal decision row; a granted
look has one completion/decision row. Ledger conservation is:
`requested = granted + shared + denied_budget + denied_other`.
The historical final-token-only ledger is retained in frozen evidence; new runs
use the before/after fields. The schema was extended accordingly.

## Cost observations

Across the historical 30 worlds, 5% useful cue:

| Policy | Mean realized | Min | Max | Used/slots |
|---|---:|---:|---:|---:|
| fused_s2 | 1.007% | 0.980% | 1.041% | 1.007% |
| fused_s2_nocomms | 0.999% | 0.971% | 1.034% | 0.999% |

The episode cap is 4,000 resource elements, but only about 791 were used
(~19.8% of cap). The nominal 5% cap was not the binding limit; local token-bucket
and schedule decisions were. This is not an RE-to-energy conversion claim.
Source: `cost_ledger.csv`.
