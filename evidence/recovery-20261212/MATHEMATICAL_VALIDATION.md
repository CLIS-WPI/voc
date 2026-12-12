# Mathematical validation note

`MATHEMATICAL_ANALYSIS.tex` states the general model with acquisition delay,
admission, pending measurements, deadlines, cue costs and feasible action sets.
The finite exhaustive check `scripts/finite_value_check.py` verifies:

- free informative cue gross value is non-negative;
- independent cue gross value is zero;
- delayed cue value is zero;
- positive access cost can make net value negative;
- no-budget sensing is infeasible and yields zero value.

This is a model-level check, not a claim of optimality for the heuristic
schedulers and not measured-radio evidence.

Source: `finite_value_check.json`, `finite_value_check.log`.
