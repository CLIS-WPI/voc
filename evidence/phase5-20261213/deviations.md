# Deviations and notes

None of these changed an analysis rule, parameter, arm or seed after outcomes were visible.

Before the lock (no outcomes existed):
1. Sample size. The closed-form planning formula gives 3,387 event-bearing worlds, but exact McNemar power there is 89.5%. The locked target was raised to 3,442 (exact power at least 90%, stable for the next 25 sizes). Recorded in `power.json`.
2. `*.log` files are git-ignored. The baseline suite log was added with `git add -f` and the pre-outcome commit was amended before the lock push.
3. One file edit was made through host `python3` instead of the editor tool (a process slip, not a computation). No project computation ran on the host. All other edits used the editor tools.
4. The run stage was changed so that the `P5_LOCK_COMMIT` check happens before the run lock is created.

Environment:
5. The container has no usable `.git` (the worktree `.git` file points outside it). The lock commit is therefore passed in as `P5_LOCK_COMMIT` and the source is tied to the lock by the tree hash from `scripts/source_tree_hash.sh` (`e11c6ace1df1808cf7173e4728bb32255d1fc5d39c551a2e84164fd8c60f211d` at lock).
6. The GPU is visible to the container but was not used for the study. The GPU test suite ran as a regression check only.

After the evaluation (outcomes visible):
7. Plotting only. `src/isaclab/phase5_eval.py` was edited once to fix an unreadable figure 1 (clipped x label, legend covering a marker). The change is 3 added and 2 removed lines in `make_figures`, with no effect on any estimate. The tree hash therefore differs from the lock hash. `git diff f692eda..HEAD -- src tests scripts` shows this single change. The cpu, failure and gpu suites were re-run afterwards (`tests/post_run_suites.log`: 175 passed, 1 skipped; 2 passed; 2 passed).
8. The replay used a clean detached worktree of the final commit, not of the lock commit, for that reason.
9. The first replay run's output was lost when the temporary worktree was removed before the result file was copied. The replay was run again with the same command, and the retained file is from that second run. Replay is read-only against the locked records, so the first run had no effect on evidence.
10. The primary analysis stage was run once. The figures stage was re-run for rendering only. The one-use guard `results/summary_final.json` prevents a second evaluation or analysis.
