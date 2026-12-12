# Audit report: synthetic ISAC confirmatory study

- Study: `study-0ba4f0ea665f4eb300d1` (provisional original run)
- Evidence class: **SYNTHETIC**
- Cue: useful; deadlines: 200 ms; seeds: 5000–5029
- Budgets: 5% primary, 2.5% secondary
- Source commit: `761403c`; image `sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617`
- Audit inputs: stored run artifacts only; no rerun was used for the primary numbers.

## 1. Run completeness and pair reconciliation

- Primary matrix: 30 seeds × 6 policies × 2 budgets × 3 cues = **1,080 runs**.
- All 30 planned worlds are present; no missing run or mismatched policy pair was found.
- **30 worlds**, **24 eligible events**, **23 event-bearing worlds**.
- Seven worlds contain no eligible events: `5001, 5002, 5004, 5008, 5015, 5016, 5019`. They still contribute idle exposure and realized cost, but cannot contribute a finite `p_fail`.
- Therefore the paired failure analysis uses 23 worlds; the old “23 of 30” is not missing data.
- `fused_s2_nocomms` was verified against `s0_decusum` episode by episode for all 30 worlds and both budgets: alarms, scheduler counters, detector state and decision rows are identical. The disabled communication path only disables communication scheduling.

## 2. Primary comparison (fused S2 vs no-comms, 5%, useful cue)

| Estimand | Fused S2 | No-comms | Difference | 95% CI |
|---|---:|---:|---:|---:|
| Pooled event-weighted failure | 0.750000 (6/24 timely) | 0.833333 (4/24 timely) | **−0.083333** | [−0.210526, 0.000000] |
| Mean of per-world failure rates | 0.760870 | 0.847826 | **−0.086957** | [−0.217391, 0.000000] |

- Paired worlds: 23; cluster unit: whole world seed; 10,000 resamples.
- World-mean two-sided approximation: `p=0.2334`.
- **Both intervals include zero. The result is inconclusive; no benefit claim is made.**
- The estimate favors fused S2 by two timely events out of 24, but this is a small sample and is consistent with no effect.

## 3. Secondary comparison

### 3a. Same comparison at 2.5%

| Estimand | Fused S2 | No-comms | Difference | 95% CI |
|---|---:|---:|---:|---:|
| Pooled event-weighted failure | 0.875000 (3/24 timely) | 0.791667 (5/24 timely) | **+0.083333** | [0.000000, 0.208333] |
| Mean of per-world failure rates | 0.869565 | 0.782609 | **+0.086957** | [0.000000, 0.217391] |

At 2.5% the direction reverses and fused S2 is descriptively worse. This is not evidence of harm at 5%, but it is a reason not to present a monotone “more communication information is better” story.

### 3b. Fused S2 vs the sensing-only S0 DE-CuSum reference

The numbers are identical to sections 2 and 3a because `fused_s2_nocomms` and `s0_decusum` are episode-identical in this study. The earlier `C1` value (−0.086957, CI [−0.217391, 0.000]) is numerically valid but was **mislabeled**: it is the communication-disabled comparison, and S0 should be reported as a separate reference label.

## 4. Realized cost

| Budget | Fused S2 | No-comms | Difference | Equal-cost tolerance (0.1 pp) |
|---|---:|---:|---:|---:|
| 5% | 0.010070 | 0.00999125 | +0.00007875 (0.0079 pp) | pass |
| 2.5% | 0.00502833 | 0.00499750 | +0.00003083 (0.0031 pp) | pass |

Cost unit is used resource elements divided by eligible resource elements. Fused S2 uses slightly more, not less. **No cost saving is claimed.** The comparison is essentially equal-cost; outcomes are not matched at a common reliability.

## 5. False alarms at 5% with a useful cue

| Policy | False alarms | Eligible idle (s) | Point rate (/min) | One-sided 95% upper (/min) |
|---|---:|---:|---:|---:|
| fused_s2 | 17 | 1124.79 | 0.907 | 1.360 |
| fused_s2_nocomms | 16 | 1124.79 | 0.853 | 1.296 |
| s0_decusum | 16 | 1124.79 | 0.853 | 1.296 |
| traffic_only | 7 | 1124.79 | 0.373 | 0.701 |
| periodic | 16 | 1124.79 | 0.853 | 1.296 |
| oracle | 7 | 1124.79 | 0.373 | 0.701 |

Point estimates for the primary pair are below 1/min, but the one-sided upper bounds are above 1/min. **The 1/min target is not certified.** At 2.5%, both policies have point rates above 1/min. The old `C3` scalar `1110` was an all-run/all-policy total and is not a policy-level result; use `false_alarm_bounds.csv` instead.

## 6. Oracle diagnosis

- Event-bearing worlds: 23; events: 24; all events have at least one look interval spanning onset.
- Timely: **0**; late: **10**; missed: **14**; false alarms: 7 at 5%.
- Seed 5000: onset `13.292 s`, event end `13.663 s`.
  - Look spanning onset: `13.259–13.325 s`, statistic `−0.047743`, LLR `−1.198`.
  - Next look: `13.335–13.395 s`, statistic `0.193766`, LLR `7.362`.
  - With `W=−2`, the second look reaches about `5.36`, below `A=8`.
  - No single look can cross from a negative accumulator because the LLR is capped at approximately `A=8`; a second productive look would be needed.
- The oracle is a truth-scheduled diagnostic reference, not an upper bound. Its poor result reflects the shared detector threshold and burst geometry; it must not be presented as achievable-performance evidence.

## 7. What can and cannot be claimed

Supported:
- There is no detectable 5% useful-cue benefit of fused S2 over the communication-disabled controller in this synthetic sample; the interval includes zero.
- The two policies are essentially equal-cost; fused S2 does not save radio resources here.
- At 2.5% the descriptive direction reverses.
- False-alarm compliance is not certified.
- Disabled fusion is behaviorally identical to the S0 DE-CuSum reference.

Not supported:
- A positive fusion benefit, a cost saving, a certified false-alarm rate, an oracle upper bound, or any real-world/hardware claim.
- Any RAY_TRACED, OTA, NeuralMTI or G08 evidence; those remain BLOCKED.

## 8. Reproduction

```bash
cd /home/tanglab/Desktop/TheVOC
PYTHONPATH=src python3 scripts/audit_study.py artifacts/study-0ba4f0ea665f4eb300d1
PYTHONPATH=src python3 scripts/oracle_diagnosis.py artifacts/study-0ba4f0ea665f4eb300d1
```

The first command writes `world_reconciliation.csv`, `policy_comparisons.csv`, `false_alarm_bounds.csv` and `audit_summary.json`; the second writes `oracle_diagnosis.json` and `oracle_trace_s5000.csv`. Both are read-only with respect to the original study.

## 9. Provenance caveat

This study was frozen from commit `761403c`; its freeze manifest and report manifest both record that SHA, and `verify` passed with no errors. The same 30 seeds reproduced the original alarms and the same primary estimates. The earlier `study-d7cb97256544f7018e43` remains provisional: its run artifacts are intact, but an attempted refreeze before the container could see `.git` rewrote only that study's metadata. Use `study-0ba4f0ea665f4eb300d1` for final evidence. If a future correction changes the policy or analysis after reviewing these results, use untouched seeds for an independent confirmatory run.


## 10. Final provenance and verification

- Final study: `study-0ba4f0ea665f4eb300d1`
- Freeze manifest `git_sha`: `761403c9bb841082c561c38d84f72b5aa9ae78c1`
- Freeze/report image digest: `sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617`
- `verify`: 1,080 runs, 0 errors, 0 warnings.
- Reproductions: seed-5000 fused run reproduced recorded alarms `[13438500000]` and `p_fail=0.0`; resume returned `ALREADY_COMPLETE`.
- Sensitivity: 384 rows; stress: 48 rows.
- The final study's `C1` and `C1b` are both `-0.086957` with CI `[-0.217391, 0.000000]`; `C2` is `0.000079`; `C3` is fused 17 false alarms with upper rate `1.360213/min`; `C4` remains `BLOCKED`.
