# Audit plan (committed before any new contrast or interval is computed)

Branch `audit/voc-phase4-independent`, created from snapshot `c90c6b8f4cac75d8b6f695593f29b3ec20b0b813` (`integration/voc-glrt-docker`, descends from `771d8f83`).
Confirmation stays on HOLD. No simulation, training, tuning, scheduler, detector or generator change, no fresh seed, no manuscript rewrite.

## Who audits, and what was already seen

The audit is an independent computation by an AI coding agent in a new session. It is not an independent human review and it is not blinded.
Before this plan was written the auditor had read: the audit brief (which quotes the timely counts of A, N5_G140, H116 and AGE266 for three cohorts), the Phase 4 `HANDOFF.md`, `protocol.md`, `deviations.md`, `release_decision.json`, `commands.md`, the five tuning CSVs, `arms_final.csv`, `decision_diagnostics_final.csv`, and the arm tables of the two-state and zero-delay secondary cells.
Every Phase 4 outcome was seen by the original agent before this audit. Everything below is therefore a retrospective sensitivity audit. It cannot turn a post hoc comparison into a prespecified test.
No contrast other than those already tabulated in the original package had been computed by the auditor at this point.

## Environment

All execution is in image `isaclab:1.0.0` (id `sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`) through `evidence/audit-phase4-independent/compose.audit.yaml`, Compose project `voc-glrt`, service `audit` (same user, no network, read-only root and 2 GB tmpfs as the project `isac` service; no GPU).
Inputs are read-only bind mounts (`/in/phase{2,3,4}-*`, `/in/raw-phase4`, `/in/configs`, `/workspace/src`). The only writable mount is `evidence/audit-phase4-independent`, with the code directory mounted read-only on top of it.
The reducer in `code/` uses `json`, `gzip`, `csv`, `hashlib`, `numpy`, `scipy.stats` and `matplotlib` only. It does not import `isaclab`.
Source files of the experiment are inspected as text to establish definitions, and every definition that matters is re-implemented from that reading.

## Questions (kept separate throughout)

- Q1. AGE266 vs the distribution-tuned fixed H116 under jitter (queue residence).
- Q2. Cue-assisted scheduling vs the locked sensing-only comparator N5_G140.
- Q3. The same vs the existing sensing-only A at comparable realized cost.
- Q4. Whether the design can explain why the advantage differs across cohorts and delay laws.

## Families

- Original locked family F0 (two tests, Holm, two-sided, event-weighted, world-cluster percentile bootstrap, B = 10,000, seed 20261216): H116 -> AGE266 and N5_G140 -> AGE266. Reproduced with the original seed, direction and interval method. The original null construction is examined, not assumed.
- Exploratory family E1 (final jitter cohort, 8 contrasts, Holm within E1 for display only): H116->AGE266, N5_G140->AGE266, A->AGE266, A->H116, N5_G140->H116, N5_G140->A, AGESH266->AGE266, H266->AGE266.
- Exploratory family E2 (each secondary law separately, Holm within law): the applicable subset of E1 using the horizon tuned for that law (zero: H266; const100: H216; two_state: H116) and AGE266. An absent arm is not imputed.
- Exploratory E3: cross-cohort differences (final jitter vs secondary) of the baseline gap and of the age gain, independent resampling of the two world sets. Descriptive E4: the decomposition identity V(N5_G140, AGE266) = V(A, AGE266) + V(N5_G140, A). No pooling of delay laws as replications. The locked comparator is never replaced by an evaluation-chosen one; A appears only as a labelled sensitivity comparator.

## Estimators

V(C,B) = 100 (failure rate of comparator C - failure rate of candidate B). A failure is late or missed under the 200 ms deadline rule. V = 100 (wins - losses) / events is verified for every contrast.
Pooled event-weighted ratio recomputed in every replicate; at least 10,000 paired world-cluster draws, one common index matrix per cohort for all arms and contrasts (audit seed 20261217 final, 20261218 secondary; the 700 or 400 worlds are resampled, empty worlds included, ratios recomputed, empty resamples counted). Observed estimates and bootstrap means are reported separately. Percentile 95% intervals.
World-weighted estimate (mean over event-bearing worlds), and a deterministic one-event-per-world sensitivity (earliest eligible event in each event-bearing world; the original sha256 rule is reproduced for reconciliation).
Additional labelled checks: centered world-cluster bootstrap p, world-level sign-flip randomization of per-world net wins, exact McNemar (event-level, ignores clustering, reference only). Non-significance is not read as equivalence.

## Evidence-integrity checks

Committed SHA256SUMS vs files, and files outside the manifest. Git history of protocol, lock, source, thresholds and report files; source tree used at the final run vs lock commit. File mtimes of raw ledgers vs commit times for run order. Seed and parent overlap (seed ranges, exogenous and physical hashes within Phase 4, and against earlier raw cohorts if mounted). Counts: 700 worlds, 575 eligible events, 426 event-bearing, 274 empty; secondary 400 worlds, 362 events, identical event keys and identical sensing-only outcomes across laws. Independent rescoring of every raw ledger from looks, thresholds and event times, compared with the stored alarms, the stored classifications and the saved per-event CSVs. If only scored labels survive for a quantity, the report says it is a recount of saved labels.

## Baseline-selection audit

Rebuild the candidate set, cost window, tie-break and winner from `tune_sensing` and the tuning cue tables; compare with the protocol text. Show that A was eligible and by how much N5_G140 won. From the per-world tuning ledgers, resample whole tuning worlds (10,000 draws), repeat the original selection rule with its cost filter, and report selection frequencies and tie sensitivity. Report the same for the five-arm candidate list quoted in `protocol.md`. No final-cohort outcome is used for any selection. Compare A and N5_G140 in the production configuration (samples, gap, threshold group, cost accounting).

## Mechanism and design questions

Audit what the design can identify: decomposition by cohort and law, baseline-gap constancy across laws, discordant A vs N5_G140 events by onset phase relative to each schedule, first vs later events, time since warm-up, missed vs late (only where the ledger measures them), residence of offered, delivered, selected and triggering forecasts, shuffled-control age at the decision point, candidate ranges (H116 is the shortest tested horizon), existence of a matched no-cue and sham-cue control under the corrected generator.

## Deliverables

`AUDIT_REPORT.md`, `paired_contrasts.csv`, `baseline_decomposition.csv`, `integrity_checks.csv`, `claim_map.csv`, one vector PDF with source CSV, a replacement Results and Limitations paragraph, tests, replay command, `SHA256SUMS`, `release_decision.json` (HOLD). Final recommendation is one of: narrow simulation paper; one specified controlled comparison first; pause for synchronized real traffic and motion data. No Phase 5.
