# Claim and source map

| Reported quantity | Value | Source |
|---|---:|---|
| 5% paired table | 4/2/0/18 | `event_pairs.csv`, `event_pairs_contingency_5pct.csv` |
| 5% fused / control timely | 6/24, 4/24 | `event_pairs.csv`; amortized margins |
| 5% pooled failure difference | -0.0833 | `paired_results.csv`, `PAIRED_ANALYSIS.md` |
| 5% world-mean difference | -0.0870 | `paired_results.csv`, historical package |
| 2.5% paired table | 3/0/2/19 | `event_pairs_2p5pct.csv`, `paired_results.csv` |
| 5% realized cost | 1.007% vs 0.999% | `cost_ledger.csv`, historical package |
| False-alarm rate/upper | 0.907/1.360; 0.853/1.296 per min | `false_alarm_exposure.csv` |
| Oracle 0/10/14 | historical/current | `oracle_event_diff.csv`, `oracle_variants.csv` |
| Oracle v2 7/12/5 | versioned diagnostic | `oracle_event_diff.csv`, `oracle_variants.csv` |
| Duration sweep | table | `DETECTOR_CALIBRATION.md`, `joint_duration_run.log` |
| 2×2 exploratory | table | `detector_scheduling_2x2.csv` |
| Host Sionna RT | 13.3426 ns LOS; 11.6747 Hz | `SIONNA_VALIDATION_REPORT.md` |
| Release | HOLD | `release_decision.json`, `SECTION9_RELEASE_CRITERIA.md` |

Historical numbers remain synthetic and are not rewritten by the repaired code.
