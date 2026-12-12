# Scheduler Semantics (Section 1 continuation)

The 320 ms spacing is reproduced for the frozen default. The spacing is caused
by the 250 ms cooldown plus the 66 ms look completion, not by injected
randomness. A hard pending constraint prevents a new request while a look is in
flight.

Development comparison, seeds 2000–2009, 9 eligible events:

| Case | Timely | Late | Missed | FA | Realized cost | Median spacing |
|---|---:|---:|---:|---:|---:|---:|
| s0 cooldown 250 ms, gap 180 ms | 5 | 1 | 3 | 5 | 1.007% | 320 ms |
| s0 cooldown 0 ms | 8 | 1 | 0 | 37 | 3.730% | 76 ms |
| s0 gap 500 ms | 5 | 1 | 3 | 5 | 1.007% | 320 ms |
| corrected fallback | 1 | 3 | 5 | 4 | 1.007% | 320 ms |
| fused | 3 | 6 | 0 | 5 | 1.017% | 320 ms |

The zero-cooldown case is evidence-sensitive but exceeds the false-alarm and
resource envelope. The corrected fallback is not automatically better. These
are development diagnostics, not a confirmatory result.

Regression tests:
`tests/test_scheduler_semantics.py` demonstrates a strong-evidence request, a
weak-evidence request blocked by cooldown, a fallback after the feasible
cooldown, and a hard pending constraint. Source: `scheduler_semantics.csv`.
