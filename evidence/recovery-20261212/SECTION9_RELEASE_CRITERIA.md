# Section 9 — Release Criteria

**Release decision: HOLD.** No large confirmatory run may start.

| Criterion | Status | Evidence / blocker |
|---|---|---|
| Historical discrepancies reproduced or bounded | PARTIAL | H01/H02 exact; H03 current diagnostic 0/10/14 matches historical, old 0/11/13 not reproducible; v2 documented |
| Clock invariants and causal cutoffs | PASS (focused) | `tests/test_time_contract.py`, 46+ suite; full stress matrix still open |
| Scoring, masking, warm-up | PARTIAL | exact pairs and offsets tested; warm-up-spanning/right-censoring M01 open |
| Resource accounting | PASS (unit) | before/after token ledger, denied completion, conservation tests |
| Detector calibration | PARTIAL | 10/20/33/50/66/100 ms development sweep; needs independent calibration |
| Active stress controls | PARTIAL | S01–S08 checks; S06 correlated loss and S09 sham trigger open |
| Primary ablation differs only in communication | PASS (historical) | episode-identical disabled-fusion check; new code requires new study |
| Sample size/exposure plan | PARTIAL | corrected power; new plan not frozen from corrected code |
| Independent test groups | HOLD | 5000–5029 and 10000–11499 must not be reused for confirmation after code changes |
| Exact clean commit + image + split + matrix | HOLD | corrected code not yet frozen to a new study ID |
| Physical-layer Sionna GPU checks | PARTIAL/BLOCKED | host RT pass; container OptiX fail; Aerial IQ absent; NeuralMTI absent |
| Negative/positive/inconclusive reporting | PASS | paired table, 2.5% reversal, false-alarm uncertainty, candidate negatives |

The frozen `study-68b55a0ec461da283d6b` plan predates the repaired code; it is
retained but must not be executed. A new ID must be frozen only after the open
items above are closed.
