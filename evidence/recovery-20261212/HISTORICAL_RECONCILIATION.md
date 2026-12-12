# Historical Reconciliation

**Study:** `study-0ba4f0ea665f4eb300d1`  
**Frozen execution:** `761403c`  
**Reporting revision:** `f6dc89d`  
**Reconciliation branch:** `recovery/e2e-20261212`  
**Status:** synthetic historical reconstruction; no new confirmatory run.

## H01 — 30-world reconstruction

`worlds_historical.csv` contains one row per seed 5000–5029.

- Worlds: 30
- Event-bearing worlds: 23
- Event-free worlds: 7 (`5001, 5002, 5004, 5008, 5015, 5016, 5019`)
- Eligible events: 24
- Idle exposure and realized cost are retained for every world, including the
  seven event-free worlds.

## H02 — Exact paired tables

### 5% useful cue

| Outcome | Count |
|---|---:|
| both timely | 4 |
| fused only timely | 2 |
| no-comms only timely | 0 |
| neither timely | 18 |
| **total** | **24** |

Marginals: fused 6, no-comms 4. This rejects the previously reported impossible
12/2/0/10 table. `event_pairs.csv` is keyed by `(seed, event_index)`; duplicate,
missing and misaligned pairs are rejected by assertions in the generator.

### 2.5% useful cue, reconstructed independently

| Outcome | Count |
|---|---:|
| both timely | 3 |
| fused only timely | 0 |
| no-comms only timely | 2 |
| neither timely | 19 |
| **total** | **24** |

Margins: fused 3, no-comms 5. Source: `event_pairs_2p5pct.csv`.

## H03 — Oracle discrepancy

| Variant | Timely | Late | Missed |
|---|---:|---:|---:|
| Historical stored Oracle | 0 | 10 | 14 |
| Current clean diagnostic rerun | 0 | 10 | 14 |
| Versioned `oracle_v2` (1 s horizon) | 7 | 12 | 5 |

The specification's reported diagnostic `0/11/13` is **not reproduced** by the
current repository. A clean rerun with the same assets, 5% budget, useful cue,
200 ms deadline and 2 s warm-up returns `0/10/14`, identical to the historical
stored result. No per-event record for the earlier `0/11/13` diagnostic survives;
it is bounded as a prior diagnostic-revision discrepancy and does not affect the
current primary endpoint.

Per-event comparison is in `oracle_event_diff.csv`. For historical versus
current diagnostic, changed events: **0/24**. For `oracle_v2`, 14 events change
classification, including event IDs
`(5000,0),(5003,0),(5006,0),(5009,0),(5011,0),(5012,0),(5013,0),(5014,0),
(5017,0),(5021,0),(5022,0),(5022,1),(5024,0),(5025,0)`.
The changes are attributable to the versioned 1 s post-onset scheduling horizon,
not to a timestamp or scoring-window change. The current diagnostic uses the
same 200 ms deadline and warm-up as the historical run; the engine change since
`761403c` adds detector tracing but does not alter the Oracle's acquisition or
alarm rule.

## H04 — Request spacing and sample counts

Independent rerun of `fused_s2_nocomms` (useful cue):

| Budget | Request attempts | Valid observations | Detector updates | Updates <4 samples | Total updates | Modal spacing |
|---:|---:|---:|---:|---:|---:|---:|
| 2.5% | 3,750 | 1,566 | 3,750 | 2,184 | 3,750 | 320 ms |
| 5% | 3,750 | 3,704 | 3,750 | 46 | 3,750 | 320 ms |

The 2,184/3,750 and 46/3,750 counts match the specification's historical
diagnostic. Request spacing is 320 ms (mode and median), consistent with the
2 ms tick, 250 ms cooldown and 180 ms maximum gap interacting with the 66 ms
look. Source: `request_sample_reconciliation.csv`.

## H05 — Timestamp/availability defect

Across the 30 useful-cue worlds:

- Packets: 8,297
- Packets with `available_ns < observed_ns`: **69**
- Packets whose availability crosses an earlier 10 ms forecast grid cell: **35**
- Worlds with such packets: **13**
- 10 ms forecast steps changed when availability is corrected: **27**
- 2 ms decision ticks exposed to a changed forecast: **135**
- Maximum probability change: `1.65e-08`
- Policy decision rows changed (fused S2): **0**
- Alarms changed: **0**

The availability-before-observation defect is real and matches the historical
counts, but its numerical effect on the trained predictor and on fused-S2
decisions in this fixture is negligible. It still violates the time contract and
must be repaired under C01. Source: `timestamp_reconciliation.csv`.

## Regression fixtures

The historical seeds are regression fixtures only. No tuning used them. The
next confirmatory study, if any, must use fresh seeds and a new frozen ID.
