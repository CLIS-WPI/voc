# Independent scientific audit of VOC Phase 4 (snapshot `c90c6b8`)

**Auditor.** An AI coding agent in a new session, working from saved evidence. This is an independent computation, not an independent human review, and it is not blinded: the auditor knew the original conclusions and the timely counts quoted in the brief. Every Phase 4 outcome had already been seen by the original agent, so everything below is a retrospective sensitivity analysis; it cannot turn a post hoc comparison into a prespecified test. Confirmation stays on **HOLD**.

## Verdict (one page)

1. **The arithmetic is right.** All 63 original contrasts are reproduced exactly from saved per-event rows with the original draws (`reconciliation.csv`). An independent re-implementation of the scorer re-derived alarms, labels, false alarms and idle exposure for all 73,700 raw (world, arm) ledgers and agreed with every stored value. Hashes, the lock, source tree, seeds and run order check out. No counting, scoring, bootstrap or Holm error was found.
2. **The headline contrast is not a measure of the cue.** AGE266 vs the locked sensing-only comparator N5_G140 is +6.61 pp [+0.70, +12.50] (Holm p = 0.055 with audit draws, 0.059 with the original ones). N5_G140 beat the uniform baseline A (the same configuration as N6_G180) on the tuning cohort by **3 events of 523** and was chosen in only 57% of whole-world tuning resamples (A: 40%). Outside tuning it is worse than A: +4.00 pp [−1.92, +9.84] in the final cohort and +12.71 pp [+5.37, +19.82] in the secondary cohort. The identity V(N5, AGE266) = V(A, AGE266) + V(N5, A) holds to 2e−15, and the baseline term is 61% of the final-cohort headline and 69–87% of the secondary ones.
3. **Against A the assisted policy is small and not distinguishable from zero in the main cohort:** AGE266 vs A is +2.61 pp [−1.23, +6.57]. At zero delay, the best case for any cue, it is +1.93 pp [−3.85, +7.71]; AGE266 is then identical to fixed H266 in all 193 triggers. Only constant 100 ms reaches an unadjusted interval above zero (+5.80 [+0.58, +11.02]; Holm over its law family 0.10).
4. **"Age correction is not better than a tuned fixed horizon" is confirmed, but as a null with low resolution.** AGE266 vs H116: +0.35 pp [−3.96, +4.71] (79/77). With 575 events the study detects about 6 pp at 80% power, so equivalence is not shown. Under jitter the forecast actually used has a median residence of 22 ms (q10 4, q90 59), equal to the analytic keep-newest value for U(0,200) ms (21.2 ms); 71% of forecasts are dropped as stale. The jitter law therefore offers almost no age variation, and the shuffled-age control (placement moved in 99% of triggers, median 20 ms, same age distribution) showing no change says little about the age idea itself.
5. **The recommendation "keep a fixed horizon tuned to the delay law" is not supported as written.** No delay-matched cue-assisted arm is shown to beat A. What the data do show is harm from mistuning: H316 relative to A under constant 100 ms delay is −13.26 pp [−18.85, −7.94].
6. **Why advantages differ across cohorts and laws:** mostly the baseline. N5_G140 vs A is +4.0 pp in the final and +12.7 pp in the secondary cohort (difference +8.7 [−0.6, +18.0], p = 0.066), and it is the same 362 secondary events under three delay laws, with cohort and law confounded for assisted arms. The A-vs-N5 gap is a look-schedule geometry effect (A has no completed look in the 200 ms window for 20% of final events, N5 for 6%; A is timely in 0 of 102 events starting within 45 ms of its previous look, but in 175 of 214 starting 45–135 ms after it, against 100 of 214 for N5), not a property of the cue.
7. **Claims.** 24 claims mapped (`claim_map.csv`): 6 supported, 10 supported with limits, 3 inconclusive, 3 not supported, 2 not audited (legacy-generator audit; exploratory 100/300 ms deadlines).

**Recommendation (one):** *require one specific controlled comparison first* (minimum design below). Confirmation stays on HOLD; nothing here starts Phase 5.

## Original versus reproduced

Differences are V = 100 (comparator failure rate − candidate failure rate), in percentage points, event-weighted; interval = 95% world-cluster bootstrap (B = 10,000). "Audit" uses audit seeds; the original draws reproduce the original intervals exactly.

| Contrast | Original | Audit | Status |
|---|---|---|---|
| H116 → AGE266 (F0, primary) | +0.35 [−4.09, +4.67], Holm 0.909 | +0.35 [−3.96, +4.71], 79/77 | prespecified |
| N5_G140 → AGE266 (F0) | +6.61 [+0.69, +12.50], Holm 0.059 | +6.61 [+0.70, +12.50], 163/125 | prespecified |
| H316 → AGE266 | +3.48 [−0.87, +7.83] | +3.48 [−0.89, +7.94] | exploratory |
| AGESH266 → AGE266 | −0.35 [−3.20, +2.53] | −0.35 [−3.18, +2.54] | exploratory |
| N5_G140 → H116 | +6.26 [+0.52, +12.12] | +6.26 [+0.51, +12.08] | exploratory |
| **A → AGE266** | not reported | **+2.61 [−1.23, +6.57]**, 76/61 | exploratory (new) |
| **A → H116** | not reported | **+2.26 [−1.90, +6.41]**, 82/69 | exploratory (new) |
| **N5_G140 → A** | not reported | **+4.00 [−1.92, +9.84]**, 156/133 | exploratory (new) |
| H266 → AGE266 | not reported | +1.22 [−2.02, +4.42] | exploratory (new) |

World-weighted and earliest-event-per-world versions of the primary contrast are +1.15 and +1.17 pp (both include zero). Further sensitivities (sign-flip, centred bootstrap, exact McNemar) are in `paired_contrasts.csv`; they never change a conclusion.

## Q1–Q4, kept separate

| Question | Estimate | Reading |
|---|---|---|
| Q1: AGE266 vs fixed H116 (jitter) | +0.35 [−3.96, +4.71] | no detectable difference; resolution about ±4.3 pp |
| Q2: vs locked N5_G140 | +6.61 [+0.70, +12.50] | not interpretable as a cue effect (weak comparator) |
| Q3: vs A, final jitter / sec zero / const 100 / two-state | +2.61 [−1.23, +6.57] / +1.93 [−3.85, +7.71] / +5.80 [+0.58, +11.02] / +3.59 [−0.79, +7.94] | small, mostly not distinguishable from zero |
| Q4: cohort and law differences | baseline gap 4.0 vs 12.7 pp; assisted-vs-A final minus each secondary law −0.67 / +3.19 / +0.98 pp (all intervals include 0) | baseline and noise, not a law effect |

Figure: `fig_assisted_vs_both_baselines.pdf` (source `fig_assisted_vs_both_baselines_source.csv`) shows AGE266 against both sensing-only baselines for each cohort and law, with intervals and a zero line.

## Baseline decomposition (`baseline_decomposition.csv`)

| Cohort / law | Candidate | V(N5, cand) | = V(A, cand) | + V(N5, A) | Baseline share |
|---|---|---|---|---|---|
| final / jitter | AGE266 | +6.61 | +2.61 | +4.00 | 61% |
| final / jitter | H116 | +6.26 | +2.26 | +4.00 | 64% |
| secondary / zero | AGE266 (= H266) | +14.64 | +1.93 | +12.71 | 87% |
| secondary / const 100 | AGE266 | +18.51 | +5.80 | +12.71 | 69% |
| secondary / two-state | AGE266 | +16.30 | +3.59 | +12.71 | 78% |

Sensing-only outcomes are identical across the three secondary laws (event-level disagreement 0), so the baseline term is the same 12.71 pp in each row; that is one measurement repeated, not three.

## Baseline selection

The tuning-stage rule, candidate set, cost window (±0.1 pp and ≤5% of the reference cost) and winner reproduce exactly (`selection_summary.json`, 43 arms searched, no table discrepancies). N5_G140 won by 3 events (248 vs 245 timely of 523); its lower cost would only matter in an exact tie. Whole-world resampling of the 600 tuning worlds selects N5_G140 57.2%, A 39.9%, N8_G260 3.0%. N5_G140 minus A in timely events across resamples: mean +2.9, 95% interval −27 to +32. N5_G140's tuning gain over A was −0.57 pp (N5 slightly better) and turned to +4.0 pp and +12.7 pp (A better) in the next two cohorts: the selection reflected noise or a cohort-specific schedule phase. The locked comparator is not replaced anywhere; A appears only as a labelled sensitivity comparator.

The delay-tuned fixed horizons are also noisy choices (`horizon_selection_stability.csv`): under jitter H116 is selected in 77% of resamples (H266 17%) but it is the smallest tested horizon, so shorter ones were never examined; under constant 100 ms H216/H116/H166 are selected 39/38/23%; under two-state H116/H216/H166 37/30/28%; at zero delay H266 and H316 tie.

## Diagnostics (`diagnostics_residence.csv`, `diagnostics_summary.json`)

- **Offered vs used forecasts.** Offered delay quantiles (mean over worlds) 10/50/100/150/190 ms (U(0,200)); 71.2% of forecasts are dropped as stale (jitter), 55.1% under two-state, 0% under constant delay. The forecast at a triggering decision has residence q10/q25/q50/q75/q90 = 4.0/10.0/22.0/41.3/59.4 ms (275 triggers, numpy linear quantiles), versus the analytic keep-newest law 3.8/9.4/21.2/38.3/56.9 ms. Residence of every delivered forecast at every decision tick was not logged; only triggering placements carry it.
- **Clipping.** `skipped_remaining` and `skipped_timestamp` are 0 in every arm and cohort; the smallest effective remaining horizon of AGE266 is 156 ms under jitter and 68.5 ms under two-state delay (above the 66 ms aperture).
- **Shuffled control.** In jitter it changed the applied age in 98.8% of 256 shared triggers (median |shift| 20 ms), with the same applied-age distribution (KS 0.083). In the secondary laws its stream is drawn from the jitter law, so it is a perturbation there (applied ages ~4–57 ms against real residence 0, 100 or bimodal), not a null-age control; the large constant-100 effect (+8.84 pp [+3.07, +14.51]) measures harm from a wrong age, not benefit from the right one.
- **Newest-delivered selection** is used in every cue arm, so recency selection is shared and the age rule can act only on the residence of the newest forecast.
- **Candidate range.** FIXED_H = 316/266/216/166/116 ms; 116 ms is the shortest positive horizon tested (aperture 66 ms). The zero-delay tie H316/H266 (269 failures) was resolved to the smaller horizon.
- **Constant-delay identity.** AGE316 equals the matched fixed horizon in 200/200 pilot worlds at 0/50/100 ms; it concerns AGE316 and is not transferable to AGE266.
- **Costs.** All 39 contrasts in the audit tables are directly cost-matched (max |Δcost| 0.0083 pp of about 0.96% slot cost); false-alarm bounds are 0.649–0.774 per valid idle minute in the final cohort (limit 1). Communication and compute cost are not measured.

## Evidence gaps and things not observed

- No matched no-cue or sham-cue control at identical scheduler geometry exists under the corrected generator (Phase 4 has no such arm), so the cue's information cannot be separated from schedule geometry.
- Physical validity: synthetic TASK_DRIVEN traffic, 10 dB, 200 ms deadline, synthetic delays, assumed synchronized enqueue/delivery clocks, and a forecast model trained under the legacy generator and not refit. No field, over-the-air or universal claim is supported.
- Not re-derived: look scores, forecasts, scheduler grants and event eligibility (taken from the ledgers as recorded); the legacy-generator audit; the exploratory 100/300 ms deadline rescoring; the Phase 3 historical recount.
- Raw per-tick streams of offered and delivered forecasts were not saved; diagnostics rest on queue summaries and triggering placements plus an analytic check.
- The original protocol text was written after the tuning winner was known (I26), and the final outcomes were seen by the original agent before this audit.

## Plan deviations and process disclosures

- Analyses added after the committed plan (all exploratory): delay-law contrasts `L_*`, the horizon profile and selection stability (`X5`), the diagnostics stage, the pilot checks. The plan's family labels E3 (cross-cohort) and E4 (decomposition) were kept for those items.
- A hash-based original one-event-per-world rule is reproduced only for reconciliation; the audit's own one-event rule is "earliest eligible event".
- Host-side rules were breached four times without reading evidence: three no-op `python3` invocations (an empty heredoc twice and `python3 --version`) and one `cut | awk … | head -0` on the audit's own output table. No experiment data were read or written by the host. The host also viewed the audit's own derived tables with `head`/`cut`/`cat`, and read source and documentation text with the editor's read tool.
- Process hiccups: a broad filesystem scan was aborted, and several outputs were first shown through `tail` pipes; reruns used files.

## Minimum design for the one controlled comparison (specified, not run)

**Claim to distinguish:** does forecast *information* in the cue improve timely detection, over the uniform baseline A, beyond what the same schedule geometry gives without it?

- Single delay condition: zero delay, the best case for any cue; if there is no gain here, delay-aware or age-aware work cannot create one.
- Arms: A (= N6_G180, declared sole comparator before data); a cue-assisted fixed horizon fixed before the run, either from a separate fresh tuning cohort or from the design; and a **sham-cue** arm with identical scheduler geometry, trigger rate and horizon distribution but cue timing drawn from forecasts of other worlds (or permuted in time). The three share worlds, events, thresholds and cost accounting.
- Pre-specified family: cue vs A and cue vs sham, Holm over the two; a claim requires both lower bounds above zero and the point estimate at least +3 pp.
- Size: from the observed discordance (24–29% of events), 80% power for +3 pp needs about 2,100–2,500 eligible events (about 2,600–3,000 worlds at 0.82 events per world), and +4 pp needs about 1,200–1,400; the bootstrap and binomial widths agree, so clustering is negligible.
- No interim tuning on evaluation worlds; deadlines other than 200 ms only as a declared sensitivity.

## Reproducibility

Files here are generated inside the project image (Compose project `voc-glrt`, service `audit`, read-only inputs, one writable audit mount); `environment.json` records the source SHA, image id, library versions, audit seeds and per-mount tree hashes, `input_checksums.csv` the SHA-256 of every raw Phase 4 ledger and evidence file used. Run `bash evidence/audit-phase4-independent/run_all.sh` to regenerate, `bash evidence/audit-phase4-independent/run_audit.sh -m pytest /audit_code/test_audit.py -p no:cacheprovider --basetemp=/tmp/pytest -v` for the tests (`test_log.txt`: 20 passed), and `bash evidence/audit-phase4-independent/replay.sh <commit>` for a clean-checkout replay that deletes every generated file, regenerates it and compares bytes with `SHA256SUMS` (`replay_log.txt`). Phase 4 raw ledgers are git-ignored and must be supplied through `ARTIFACTS_DIR`, `RAW_DIR` and `INTEG_EVIDENCE_DIR` (default: the sibling integration worktree).
