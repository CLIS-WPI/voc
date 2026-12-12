# Development 100+ Event Evaluation

Fresh development seeds **20000–20149**, disjoint from historical
5000–5029, the old 10000–11499 freeze, and future confirmation. A total of
**1,161** policy-event observations were produced; each policy sees the same
**129** eligible events in 150 worlds (the event count is the same across arms).

This is development only; no confirmatory claim is made.

| Policy | Events | Timely | Late | Missed | FA | Realized cost | Failure |
|---|---:|---:|---:|---:|---:|---:|---:|
| continuous | 129 | 0 | 0 | 129 | 0 | 4.000% | 1.000 |
| periodic | 129 | 10 | 89 | 30 | 94 | 2.624% | 0.922 |
| s0 DECuSum | 129 | 53 | 35 | 41 | 70 | 1.000% | 0.589 |
| corrected DECuSum | 129 | 13 | 57 | 59 | 34 | 1.000% | 0.899 |
| fused S2 | 129 | 34 | 51 | 44 | 75 | 1.013% | 0.736 |
| no-comms fused | 129 | 53 | 35 | 41 | 70 | 1.000% | 0.589 |
| corrected Oracle v2 | 129 | 47 | 63 | 19 | 24 | 1.050% | 0.636 |
| fused prior | 129 | 34 | 51 | 44 | 75 | 1.013% | 0.736 |
| sham cue | 129 | 49 | 39 | 41 | 71 | 1.006% | 0.620 |

The sham trigger is frequency/burst preserving but onset-disrupted. It is not
better than the no-comms sensing-only arm. The result is negative/neutral; it
does not block validation. False-alarm uncertainty remains material (70–75
counts over 5,609.5 idle seconds for the main arms).

Sources: `dev_100_event_runs.csv`, `dev_100_event_comparison.csv`.
