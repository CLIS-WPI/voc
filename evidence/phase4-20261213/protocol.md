# Phase 4 protocol (phase4-v1), locked before the evaluation cohort was run

Question: does observable forecast age improve sensing schedules beyond a fixed horizon shift?
Detector, simulator, scheduler, ledger, scoring and paired analysis are the Phase 3 production code. No new ML, data, PHY, or detector redesign.
Confirmatory execution stays on HOLD; nothing here uses cohorts 10000-11499 or 30000-31599, and study-68b55a0ec461da283d6b is not run.

## Generator
Primary world: `robot.task_process = continuous_time`, `task_rate_hz = 0.03` (chosen outcome-blind in `generator/intensity_choice.json`: matches the legacy aggregate eligible events per world). Legacy mode stays bit-identical (tests). No-forced-start is a diagnostic only.

## Forecast queue and clock
Downstream queue between forecast creation and the scheduler. Primary law: uniform U(0,200) ms, `reorder_drop` (newest-created delivered forecast is used, stale ones are ignored). Secondary laws: matched-mean correlated two-state (25/175 ms, p_stay 0.95), zero delay, constant 100 ms.
Observable age = delivery time minus enqueue time (residence), read from timestamps the scheduler can see. Hidden delay, onset, true lead and future masks/grants are not inputs.
Rule: horizon_eff = h0 - residence. If horizon_eff < aperture (66 ms) the look is skipped and the arm falls back to sensing-only (never backdated). Invalid stamps (absent, negative, delivered after decision, residence > TTL, older than the last seen forecast) disable the correction for that decision.

## Arms
- Sensing-only: matched-cost choice among A, N4_G100, N5_G140, N6_G180, N8_G260 (rule in the lock file).
- H316 unchanged (reference).
- Distribution-tuned fixed horizon: best of H316/H266/H216/H166/H116 on the tuning worlds under the same delay law.
- Age correction AGE_h0, with h0 = best zero-delay horizon on the tuning worlds (AGE266).
- Age-shuffled control: same correction with a residence drawn from the tuning-world residence stream, independent of the actual one.
- Continuous reference: Himm (immediate cue).

## Cohorts (disjoint, all fresh against the Phase 2/3 registries)
smoke 60000-60003, generator pilot 60100-60499, falsification pilot 60500-60699 (200 worlds, completed), tuning 61000-61599, final 62000-62699 (700 worlds, 575 eligible events by the outcome-blind rule; reserve 62700-62999 is added only if < 500), secondary 64000-64399.

## Falsification pilot (done, 200 worlds)
Constant 0/50/100 ms: AGE316 equals H316/H266/H216 in looks, alarms, ledgers and trigger placements in 200/200 worlds. Evidence in `pilot/`.

## Primary analysis
TASK_DRIVEN, 10 dB, 200 ms deadline, 5% reserved-capacity cap, jitter law. V_pp = 100 x (comparator failure - candidate failure), paired by event, world-cluster bootstrap with 10,000 replicates (seed 20261216), event- and world-weighted. Primary contrast: AGE266 vs the jitter-tuned fixed horizon; second: AGE266 vs sensing-only; Holm over the two. Cost match |dcost| <= 0.1 pp and <= 5%. False alarms: one-sided 95% upper bound <= 1 per valid idle minute. Sensitivity: one event per world; deadlines 100/300 ms; shuffled control; H316. No outcome-driven expansion; the lock is `eval/comparison_lock.json` (sha256 recorded inside it).
Secondary cells (separate worlds, so they are not paired delay effects): each law is compared with the fixed horizon tuned for that law.
