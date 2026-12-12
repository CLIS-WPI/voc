# Phase Status

## Phase 1 — Oracle root cause: COMPLETE

`ORACLE_ROOT_CAUSE_REPORT.md` and the diagnostic CSVs under
`artifacts/audit/study-0ba4f0ea665f4eb300d1/oracle_root_cause/`.

Finding: the Oracle covers every onset and has pre-deadline samples, but the
original 50 ms post-onset horizon permits only one productive post-onset look.
With `A=8`, LLR capped near 8, and `W=-2`, one look cannot cross threshold. A
versioned 1 s horizon (`oracle_v2`) improves 0/24 timely to 7/24, but remains
detector-limited. Timestamps, processing and global budget are not primary
causes.

## Phase 2 — Candidate schedulers: IMPLEMENTED AND DEVELOPMENT-TESTED

Implemented in `src/isaclab/policies.py`: `bayes_adaptive`, `voi_scheduling`,
`predictive_reservation`, `comm_de_cusum`, `bayes_voi`, plus baselines and
`oracle_v2`. See `ALGORITHM_DESIGN.md`.

Validation on seeds 2000–2009 found no improvement over the sensing-only
baseline; several candidates tied and some underperformed. This is retained as a
negative/neutral result. No candidate was run on the confirmatory test seeds.

## Phase 3 — Sionna / Aerial / NeuralMTI: BLOCKED

See `SIONNA_VALIDATION_REPORT.md`. The frozen image lacks Sionna/Sionna RT,
Mitsuba/Dr.Jit, the Aerial SDK and NeuralMTI. Raw NVIDIA data contain metadata
but not complete IQ captures. No measured or ray-traced claim is made.

## Phase 4 — Large-scale study: FROZEN, NOT RUN

`configs/followup_primary.yaml` and frozen study
`study-68b55a0ec461da283d6b` are prepared with 1,500 fresh worlds, 5% budget,
200 ms deadline, and the `fused_s2` versus `fused_s2_nocomms` primary pair.
Power analysis in `STATISTICAL_POWER_ANALYSIS.md` recommends at least 1,000
independent events; the observed 24-event study is underpowered. Execution was
not started because the staged design depends on Phase 3 decisions and the
candidate selection, which are not settled.

## Phase 5 — Mathematical characterization: DRAFTED

`MATHEMATICAL_ANALYSIS.tex` gives definitions and sufficient/zero/negative-value
propositions, including conditional mutual information, lead time, detector
threshold, cost and resource boundaries. It explicitly distinguishes optimal
policy guarantees from heuristic performance. Numerical validation is limited to
the existing synthetic diagnostics; no optimality claim is made.

## Phase 6 — Publication deliverables: PARTIAL

Produced: `ORACLE_ROOT_CAUSE_REPORT.md`, `MATHEMATICAL_ANALYSIS.tex`,
`ALGORITHM_DESIGN.md`, `SIONNA_VALIDATION_REPORT.md`,
`STATISTICAL_POWER_ANALYSIS.md`, `EXPERIMENTAL_RESULTS.tex`, `LIMITATIONS.tex`,
verified CSV/LaTeX tables and PDF figures in `deliverables/study-0ba...`, and a
reproducibility package verified from a clean checkout.

Blocked: measured-IQ and paired-lab deliverables. Publication-quality PDFs for
the new mathematical/algorithm documents require a LaTeX toolchain not present
on the host; source `.tex` is delivered.

## Integrity

No measurement was fabricated. No confirmatory test seed was used for tuning.
The original study remains preserved. The final synthetic evidence is
`study-0ba4f0ea665f4eb300d1`; the provisional `study-d7...` metadata overwrite is
documented. The follow-up study is frozen but has no results.
