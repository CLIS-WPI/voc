# Historical regression on the integration tree

Command: `bash scripts/regress_history.sh` (Docker only; host does `cp` and `diff`). Commit
`689d371336247e1b9d8379c11cdea27884e61795`, source tree hash
`2e16dfdaf3496c4d76b4ec764f4035d61a0ee509a72a3a6a19450ab1719e34f0`, image
`sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`.
Outputs: `artifacts/regress/20261212T175838/` (git-ignored; logs and regenerated tables).

| Script | Result | Seconds |
|---|---|---|
| historical_reconciliation | ok | 304 |
| manipulation_checks | ok | 28 |
| scheduler_semantics | ok | 76 |
| production_manipulation | ok | 66 |
| negative_value_analysis | ok | 1,065 |
| detector_mask_analysis | ok | 14 |

Names-only diff against `evidence/recovery-20261212/`: two files differ and both are explained.

1. `negative_value_timelines.csv`: regenerated file has additional keys (new columns), no changed
   values for the shared columns.
2. `timestamp_reconciliation.csv`: the committed copy predates the timestamp repair
   (`38bdd22`); the regenerated copy reflects it.

Frozen studies `study-d7cb97256544f7018e43` and `study-0ba4f0ea665f4eb300d1` were read only;
`study-68b55a0ec461da283d6b` was neither read nor executed. The same two diffs appeared on the
earlier pass (`20261212T171809`).
