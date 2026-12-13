# VOC Phase 3 handoff: causal lead-aware adaptive sensing (development study)

Status: **confirmatory execution on HOLD** (`release_decision.json`). Independent development evaluation only; synthetic TASK_DRIVEN stream, 10 dB,
200 ms deadline, 5% cap (about 0.96% realized cost), nominal detector, Phase 2 phase-stability scope. No field or generality claim.

## Verdict

1. **Gate P failed (branch: neither / inconclusive).** On the one-use screening cohort (900 worlds, 903 conditional decisions) traffic detail does not
   improve timing (Brier gain -0.0038, 95% CI [-0.0094, +0.0018]) or occurrence (-0.0018, [-0.0047, +0.0012]) over cue age plus context;
   Holm-adjusted p = 0.37 for both. No adaptive scheduler was implemented (`protocol.md` section 4). Question Q3 (adaptation versus a tuned fixed
   horizon) was therefore **not tested**; there are no decision traces because there is no adaptive policy.
2. **Cue helps through a fixed delay, not through traffic.** On the locked final cohort (700 worlds, 620 eligible events, 608 event-bearing worlds,
   never opened before the lock was committed), cost-matched (dcost -0.001 pp) and false-alarm-passing:

   | contrast (comparator -> candidate) | V_pp | 95% world-bootstrap CI | p (two-sided) |
   |---|---|---|---|
   | best sensing-only A (55.3% fail) -> H316 (47.1% fail), primary | +8.23 | [+3.79, +12.68] | 0.0002 (Holm 0.0004) |
   | sham cue at H316 (55.0% fail) -> H316 | +7.90 | [+3.47, +12.38] | 0.0002 (Holm 0.0004) |
   | H200 (60.2% fail) -> H316 | +13.06 | [+7.80, +18.23] | <0.0001 |
   | immediate cue (55.3% fail) -> H316 | +8.23 | [+3.88, +12.52] | 0.0004 |

   The strict one-event-per-world estimate is +8.39 [+3.93, +12.92]; world-weighted +8.14. An immediate cue (no delay) equals sensing-only
   (failure 55.3% both), so the occurrence cue alone adds nothing. The sham, which delivers the same delay after a cue from 2 s earlier, equals sensing-only.
3. **The fixed-horizon gain does not replicate robustly.** On the separate secondary cohort (worlds 59000-59599) the nominal estimate is +4.73 pp
   [-0.20, +9.68] (excludes zero in neither direction), +3.56 [-1.06, +8.13] with clock-randomised onsets, +5.72 [+0.59, +10.84] at -0.1 Hz LO offset,
   +4.93 [-0.20, +10.02] at +0.1 Hz, +3.55 [-0.60, +7.75] at the 2.5% cap, +4.73 [-0.39, +9.78] with a 75 ms timing lag, +3.94 [-0.99, +8.86] with 3x false cues.
   It is not positive at other deadlines (100 ms -2.37 [-5.68, +0.97]; 300 ms -1.38 [-5.21, +2.39]), turns clearly negative under a 100 ms queued
   forecast delay (-16.17 [-20.83, -11.44]) and vanishes under 100 ms stale-feature delay (-0.59 [-1.37, 0.00]). Failure is non-monotone in the horizon
   (H200 60%, H266 49%, H316 47%, H366 54%), which together with the clock finding below argues against reading H316 as more than a tuned, clock-sensitive constant.
4. **Reference arms.** Continuous sensing: 6.1% failure at 3.33% cost (not cost-matched). True-lead diagnostic (privileged; offset tuned to 50 ms):
   27.6% failure at the same cost, +19.5 pp over H316 [+15.7, +23.3]. The information that would make adaptation valuable exists in the stream; Gate P
   shows it was not recoverable from decision-time traffic with the models tested. It is "unproven", not "absent", and this diagnostic is not an upper bound.
5. **False-alarm constraint.** One-sided 95% UB of the nominal rate is 0.57-0.78 per valid idle minute (limit 1) for every arm on the final cohort, and every arm passes in all 11
   secondary conditions (nominal, +/-0.1 Hz). No arm is classified other than `pass` (`fa_exposure_*.csv`, `arms_*.csv`).

## Answers

- **Q1 (cue vs sensing alone):** an immediate cue does not help (55.3% vs 55.3%); a cue followed by a fixed 316 ms delay helped on the locked final cohort
  (+8.2 pp) and partly on the secondary cohort (+4.7 pp, CI includes 0).
- **Q2 (timing vs occurrence):** traffic does not predict when movement begins beyond cue age and context, nor whether it occurs (Gate P). Cue age carries a
  small real timing signal (about 2.8% relative Brier gain over the pooled law).
- **Q3 (adaptation vs tuned fixed horizon):** not tested because Gate P failed.

## Recommendation (exactly one)

**Retain a fixed horizon** (H316-type cue-triggered delay) as the development placement policy, with the qualification that its advantage is modest,
clock- and delay-sensitive, and measured only on synthetic data. Do not advance causal timing adaptation. Confirmation stays on HOLD.

## Findings that were unexpected

- **Simulator clock artifact.** Most worlds draw no task and receive a fixed fallback start at 3.0 s, so 78% of historical held-out events have onsets in
  3.0-3.5 s (median 3117 ms). The clock alone predicts timing far better than any traffic feature (screening timing loss 0.647 vs 0.782) and a candidate
  using absolute time would pass Gate P spuriously. Mitigation: absolute time, phase and clock are excluded from the candidate; clock-only and phase-only
  diagnostics, a clock-randomised generator option, and onset-stratified estimates (3.0-3.5 s versus other) are reported. On the clock-randomised
  secondary cohort the primary-type contrast falls to +3.56 pp [-1.06, +8.13].
- **True-lead alignment.** The first true-lead definition (offset 0) was worse than H316; a look offset was tuned on tuning worlds only
  (50 ms) and the change was committed before the final cohort opened (`protocol.md` section 7).

## What is in this directory

| path | content |
|---|---|
| `protocol.md`, `seed_manifest.json`, `generator_trace.md`, `reuse_map.md`, `feature_provenance.csv` | locked design, data roles, hashes, provenance |
| `baseline/` | historical held-out recomputation (match=true), generator clock audit |
| `gate/` | Gate P lock, model parameters (`gate_lock.json`, `tuning_*.csv`), decision, contrasts, clock diagnostics |
| `eval/calibration_freeze.json`, `eval/comparison_lock.json` | threshold freeze and comparison lock (sha256 23ba4996...7cb2) |
| `eval/final/` | arms, paired contrasts, frontier, FA exposure, per-event and per-world tables of the final cohort, `summary_final.json` |
| `eval/secondary/` | the same tables for nine conditions plus 100/300 ms deadline rescoring; `replay_check.json` |
| `figures/` | three vector PDFs with source CSVs |
| `math_note.tex` | short third-person note (not compiled: image has no TeX; brace/environment balance checked) |
| `tests/` | test log and environment (see below) |
| `deviations.md` | every deviation, in order |
| `release_decision.json`, `SHA256SUMS` | HOLD decision and checksums |

Raw per-world records (2.6 GB, git-ignored) are in `artifacts/phase3-20261212/`; logs in `artifacts/logs/phase3/`.

## Reproduction (Docker only, project `voc-glrt`, service `isac`)

```
make p3 P3_ARGS="historical"; make p3 P3_ARGS="clock_audit"
make p3 P3_ARGS="provenance"; make p3 P3_ARGS="gate_fit"; make p3 P3_ARGS="gate_screen"; make p3 P3_ARGS="gate_clock"   # gate_screen is one-use
make p3 P3_ARGS="eval_calibrate"; make p3 P3_ARGS="eval_tune"          # commit comparison_lock.json here
make p3 P3_ARGS="eval_final"                                           # one-use
make p3 P3_ARGS="eval_secondary"; make p3 P3_ARGS="eval_report"; make p3 P3_ARGS="verify_replay"
make test-cpu; make test-gpu; make test-failure
```

Image `isaclab:1.0.0` = `sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3` (Python 3.12.16, numpy 1.26.4, scipy 1.15.3,
scikit-learn 1.7.2, matplotlib 3.10.7). Final cohort ran at source commit `df94767` (tree hash in `artifacts/logs/phase3/eval_final.log`). Everything is
deterministic: `verify_replay` regenerated worlds 56000-56003 from an empty directory and the saved raw records matched exactly.
Runtime on 64 CPUs (shared host): see the timestamps in `artifacts/logs/phase3/*.log`; the final cohort and each secondary condition took tens of minutes; disk 2.6 GB raw plus 4 MB evidence.

## Tests (Docker)

CPU 134 passed / 1 skipped / 2 deselected (baseline 118/1/2 plus 16 new Phase 3 tests, `tests/test_phase3.py`); GPU 2 passed; failure 2 passed.
No test changed and none was removed. The skip is the pre-existing one (unchanged from Phase 2).

## Verification of key counts

Independent awk reconstruction from `per_event_final.csv` (not from the analysis code): 620 events; A timely 277, H316 timely 328; wins 129, losses 78;
V = 100 (129-78)/620 = 8.2258 pp, equal to the reported estimate. `per_world_final.csv` sums to the same 277/328.

## Limitations

- Synthetic stream, one SNR, one deadline, one cap, nominal detector. The fixed-fallback start produces a clock structure that real traffic would not have.
- H316 was chosen on 525 tuning events from eight horizons; the final cohort is unbiased for it, but the secondary cohort shows shrinkage (+8.2 to +4.7 pp).
- Gate P used linear (L2 logistic) models and 31 features; a richer model or different features could find signal. Not tested.
- The true-lead diagnostic is not an upper bound (its offset was tuned and cues with no onset fall back to H316).
- Pooling the final and secondary cohorts was not pre-declared and is not reported as a result.

## Deviations (full list in `deviations.md`)

Six no-op host `python3` calls (process violation, no data touched), smoke cohort generated before the protocol commit, revised seed plan before any commit,
the clock artifact and its diagnostic cohort, the true-lead offset amendment, a parallel threshold fit, a stage rerun before the lock commit, a self-killed
container, and secondary-stage execution on a working tree that contained uncommitted figure code.
