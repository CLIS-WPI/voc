# Frozen evidence package: study-0ba4f0ea665f4eb300d1

Portable audit package for the synthetic ISAC confirmatory study. It is
read-only with respect to the frozen outputs and starts no new simulations.

## First deliverable

The paper Results section should use this package and the verified tables in
`tables/`. Do not start a new study until this package has been reviewed.

- Primary finding: **inconclusive in synthetic simulation**.
- 5% useful cue: 6/24 vs 4/24 timely; world-mean difference -8.70 pp
  (95% CI -21.74 to 0.00); pooled difference -8.33 pp (CI -21.05 to 0.00).
- 2.5% reverses: +8.70 pp world-mean (CI 0.00 to 21.74).
- Cost is effectively equal (+0.0079 pp); false-alarm target is not certified.

## Contents

- `AUDIT_REPORT.md`, `PROVENANCE.md`, `RESULT_MAP.csv`
- `config/`: frozen configuration, Dockerfile, compose, locks, tracker
- `data/`: run records, complete manifests, reconciliation, comparisons, oracle
- `tables/`: CSV and LaTeX tables
- `figures/`: PDFs, source CSVs, figure map
- `frozen_study/`: original study-level metadata, claims and figures
- `manuscript/results_limitations.md` and `.tex`
- `tests/`: host and container test reports, acceptance tracker
- `verify_package.py`: independent check from packaged records
- `LARGE_ARTIFACTS.md`: where parquet records live

## Verify

```bash
python3 deliverables/study-0ba4f0ea665f4eb300d1/verify_package.py
```
