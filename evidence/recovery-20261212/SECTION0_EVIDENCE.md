# Section 0 — Evidence

Branch: `recovery/e2e-20261212`
Base commit: `c2172d2`
Working tree preserved; no confirmatory study started.

## Initial suites (pre-Section-0 changes)

| ID | Command | Expected | Observed | Status | Evidence |
|---|---|---|---|---|---|
| S0-T01 | `PYTHONPATH=src pytest -q tests` | all host tests pass | 37 passed | PASS | `pytest_host_initial.txt` |
| S0-T02 | `make test-cpu` | all CPU tests pass | 34 passed, 2 deselected | PASS | `pytest_container_initial.txt` |
| S0-T03 | `make test-failure` | failure tests pass | 2 passed | PASS | `pytest_failure_initial.txt` |
| S0-T04 | `make accept` | all applicable gates pass | 23 PASS, 1 FAIL (T26), 4 BLOCKED | FAIL | `acceptance_initial.txt` |

### T26 failure and correction

T26 selected the most recently modified study directory. The unexecuted
`study-68b55a0ec461da283d6b` freeze was newer than the completed historical
study, so `verify_study` failed and T26 reported FAIL. This was an acceptance
selection defect, not a failure of the historical study.

Correction: T26 now selects the latest study containing at least one COMPLETE
run and a report manifest; unrun freezes are ignored. Regression tests:
`tests/test_acceptance_selection.py` (2 tests).

Host T26-only rerun after correction: PASS. Full acceptance rerun follows the
new image build.

## Atomicity and locking

- Added `src/isaclab/locking.py` with an inter-process `study_lock`.
- Freeze now runs under an exclusive lock, refuses different existing payloads,
  and promotes a complete staging directory atomically; a failed freeze leaves
  no `study-*` or frozen pointer behind.
- Run writes now stage under a temporary directory, write/verify checksums, and
  rename atomically. Existing COMPLETE runs with valid checksums are reused.
- Regression tests: `tests/test_study_atomicity.py`; full host suite now 40
  passed.

## Output roots

- Tracked evidence: `evidence/recovery-20261212/`
- Ignored working artifacts: `artifacts/recovery-20261212/`
- Existing studies and frozen plans were not modified.

## Final Section 0 state

- Image rebuilt: `sha256:40b4b4b8d67db6dbac3b4e1ec68c715340693a8a48c9a4ca277fe9fe97756f5d`.
- Acceptance after correction: **24 PASS, 0 FAIL, 4 BLOCKED** (T02, T17, T27, T28).
- Host suite: 40 passed before adding the concurrency test; `tests/test_study_atomicity.py` has 3 tests (failed freeze, atomic resume, concurrent lock).
- Container suite: 37 passed, 1 skipped (packaged-data test skipped because `deliverables/` is intentionally outside the image), 2 deselected.
- Failure suite: 2 passed.
- T26 now selects `study-0ba4f0ea665f4eb300d1` (latest COMPLETE study) and passes.
- Failed freeze leaves no study directory or pointer. Atomic run promotion and deterministic resume are tested. Concurrent writers are serialized by `study_lock`.
