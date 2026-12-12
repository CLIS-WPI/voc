# Recovery Handoff

**Branch:** `recovery/e2e-20261212`  
**Release decision:** HOLD; large confirmatory execution paused.

## What was preserved

All historical studies, frozen metadata, Docker images, locks, logs and
datasets are retained. `study-68b55a0ec461da283d6b` was not executed and must
not be reused after the repaired code changes.

## What changed

- Section 0: branch, preservation inventory, exclusive study lock, atomic freeze
  staging, atomic run staging, deterministic resume, T26 acceptance selection fix.
- Section 1: exact paired table **4 both / 2 fused-only / 0 control-only / 18
  neither**, 6 and 4 marginals; 2.5% **3 / 0 / 2 / 19**; Oracle discrepancy
  bounded; request/sample and timestamp defects reconstructed.
- Section 2: packet time contract repaired; feature-ready cutoff; causal
  invariance tests; controlled vs task-driven modes.
- Section 3: duration 10/20/33/50/66/100 ms development calibration; token
  before/after ledger; duplicate denied completion fixed; timing tests.
- Section 4: manipulation checks S01–S08; S06 correlated-loss and S09 sham
  trigger remain open.
- Section 5: 2×2 schedule/detector exploration; prior detector labelled
  heuristic; no candidate beats the best sensing-only comparator in 9 events.
- Section 6: pooled primary estimand, cluster interval, exact sparse-pair check,
  corrected power analysis.
- Section 7: host Sionna RT passes; physical-layer image imports; container
  OptiX, Aerial IQ and NeuralMTI blocked.
- Section 8: finite exhaustive value-of-information check passes its model-level
  assertions.
- Section 9: release HOLD.
- Section 10: evidence and reproducibility bundle in this directory.

## Verification

- Host tests: 52 passed.
- Container CPU tests: 49 passed, 1 skipped (packaged-data fixture outside image),
  2 deselected.
- Failure suite: 2 passed.
- Acceptance: 24 PASS, 0 FAIL, 4 BLOCKED (T02, T17, T27, T28).
- Independent event-table reconciliation: PASS, `independent_verification.json`.
- Historical package verifier: PASS, zero checksum/statistics errors.
- Final main image: `sha256:a7d7a1e5344d35291f4e86ed42cf811d2457e3066a76ba12620aff4092cecd69`.
- Physical image: `sha256:99c0fffe6905fdc021049dbe8d5e7ca74ba7d64503f6f79b5148e87d95c8228e`.

## Commands

```bash
cd /home/tanglab/Desktop/TheVOC
PYTHONPATH=src python3 -m pytest -q tests
make test-cpu
make test-failure
make accept
python3 scripts/historical_reconciliation.py
python3 scripts/manipulation_checks.py
python3 scripts/detector_scheduling_2x2.py
python3 scripts/joint_duration_detector.py
python3 scripts/development_references.py
python3 scripts/finite_value_check.py
python3 scripts/independent_reconcile.py
```

## Blockers before release

1. Container OptiX/RT execution: host works, container fails; exact error and
   image are in `SIONNA_VALIDATION_REPORT.md` and `phy_import_test.log`.
2. Aerial runs 002/008 full IQ absent; measured replay BLOCKED.
3. NeuralMTI absent.
4. S06 correlated-loss and S09 matched sham trigger unimplemented.
5. Warm-up-spanning/right-censoring M01 rule not unified.
6. No new study frozen from corrected code. Create a fresh ID and fresh seeds
   only after the above are closed.
