# VOC Phase 3 protocol (phase3-v1): causal lead-aware adaptive sensing

Status: development study, **confirmation on HOLD**. No confirmatory freeze is created, none of the closed ranges
(10000-11499, 30000-31599) is touched, study-68b55a0ec461da283d6b is never run. Negative results are kept.
This file, `seed_manifest.json` and the Gate P code are committed before any Gate P screening world or final world is generated.

## 1. Question and scope

Does traffic observable at decision time improve sensing decisions beyond a strong fixed placement policy, at matched
realized cost and a common false-alarm constraint? (Q1) cue vs sensing alone; (Q2) does observable traffic predict WHEN
movement begins or only whether it occurs; (Q3) does adaptation beat a well-tuned fixed horizon, including H316.

Setting: the synthetic TASK_DRIVEN stream, 10 dB, 200 ms deadline, 5% cap, nominal detector, Phase 2 phase-stability scope
(the offsets actually tested are reported). A 5% cap realised about 0.96% use: equal caps are not equal costs. No field-traffic
or generality claim is made.

## 2. Base, environment, reuse

Base commit `d363257` (= origin `integration/voc-glrt-docker` at start), in the isolated checkout
`/home/tanglab/Desktop/TheVOC-integration`; recovery/audit worktrees and `main (7).tex` are untouched. Everything runs in the
VOC Docker project `voc-glrt`, service `isac`, image `isaclab:1.0.0`
(`sha256:75b5cad6...e989f3`); host actions are editing, Git, Docker orchestration and resource checks. See `reuse_map.md`.

Additions to the production code are versioned options only: `robot.task_lattice_shift_ms` and `robot.task_clock_origin_s` (default 0: the historical
stream is bit-identical; each translates the already drawn task-start sequence in time, including the fixed fallback start, used by the clock
diagnostics), plus the Phase 3 modules `phase3*.py`. No new simulator, scheduler or detector.

## 3. Data roles (whole worlds; the world seed is the parent scenario)

| role | seeds | worlds | use |
|---|---|---|---|
| smoke | 50000-50003 | 4 | pipeline check only |
| train | 51000-52999 | 2000 | fit Gate P models, response tables |
| tune | 53000-53599 | 600 | every choice: regularisation, baselines, horizons, sensing-only arm, thresholds of rules |
| screen | 54000-54899 | 900 | one-use Gate P screening |
| screen_repair | 55000-55899 | 900 | used only if a leakage or timestamp defect is repaired after screening |
| final | 56000-56699 | 700 | final independent development evaluation, opened once after the lock is committed |
| final_reserve | 56700-56999 | 300 | used only for an outcome-blind event-count shortfall |
| calibration / calibration_stationary | 57000-57399 / 57400-57519 | 400 / 120 | fresh detector-threshold calibration |
| clock_diagnostic | 58000-58399 | 400 | randomised task-lattice phase [0,100) ms and clock origin [0,20) s, Gate P clock check |
| secondary | 59000-59599 | 600 | limited secondary checks after the primary is locked |

All previously used ranges, the Phase 2 ranges, the test seeds and the reserved ranges are excluded (`assert_fresh`; manifest
hash in `seed_manifest.json`; disk scan of every `seed_*.json.gz` under `artifacts/`). The forecast model is the Phase 2 fit
(seeds 45000-45029), recorded as training-only reuse. Final worlds are inaccessible until the method, comparators, seeds,
tests and analysis code are committed; the method is never changed after opening them. Results from `final` are labelled
"independent development evaluation".

## 4. Gate P (before any adaptive scheduler)

**Clock finding that shapes the gate (generator audit, `baseline/clock_audit_generator.json`).** In the TASK_DRIVEN stream the Poisson
task draw is so sparse (rate 0.3 x 0.001 s x 2 per step) that most worlds draw no task and receive a fixed fallback task start at 3.0 s:
137 of 175 held-out events (78%) have an onset in 3.0-3.5 s (median 3117 ms). Absolute time therefore predicts both occurrence and timing
for most events. This is a simulator artefact, not something the primary generator is allowed to change. Consequences: clock features
and `log_gap_prev` (a first-run-of-world sentinel) are excluded from the candidate; clock-only and phase-only models are scored as
diagnostics; the randomised-clock cohort tests whether any gain survives; and the final comparison adds a clock-randomised replicate
(section 5, secondary checks) so that fixed-horizon effects cannot be a fixed-schedule-phase artefact.

**Unit.** The first valid online decision of each cue run: the first forecast vintage (10 ms grid) of every maximal run of
usable vintages (`p >= 0.55` and `age <= 500 ms`), decision tick `t0 >= warm-up (2 s)`. False and cancelled cues are
decisions; late cues and cue-less events stay in every endpoint (see event accounting). Later vintages of the same run
carry no new information and are not scored (the production policy would otherwise consume the same forecast repeatedly).

**Label.** The next eligible onset `o* >= t0 - 150 ms`. Class 0 `started` (`o* <= t0`), classes 1-9 are 50 ms bins of
`o* - t0` up to 450 ms, class 10 `none`. Association is offline: the cue run's trailing burst contains a packet that
provenance ties to the event `o*` (`lead_audit._associated`). The conditional-timing set = associated decisions (late
included). Occurrence = all decisions.

**Features** (all visible at `t0`; see `feature_provenance.csv`): the Phase 2 window features (25/100/500 ms windows of observed
time), time since the last available packet, forecast probability, cue age (time since the trailing burst started; gaps
<= 60 ms), burst packets/bytes/uplink ratio. Excluded: `total_available`
(cumulative count, a clock proxy), device and transaction identifiers, hidden command data, true lead, onset, event index,
seed, generator state, future burst length.

**Models** (scikit-learn L2 logistic, fitted on training worlds only; standardisation on training worlds; regularisation
per head from `{0.003..3}` chosen on tuning worlds). Each model has an occurrence head and a 10-class timing head:
`pool` (empirical, constant occurrence), `age` (cue age, age^2, last age, forecast p), `ctx` (age + 100/500 ms counts),
`occ_traffic` (traffic occurrence head + pooled timing), `time_traffic`, `traffic` (all features; the candidate),
`phase`, `age_phase`, `traffic_phase`, `clock`, `age_clock`, `traffic_clock` (clock diagnostics), and the **world-shuffled control** (candidate applied to detail
features permuted among decisions of equal cue-age quintile, 500 ms-count quartile and clock phase).
The strongest simple baseline per claim is the lowest tuning loss among `pool`, `age`, `ctx`.

**Scores.** Timing: multiclass Brier over the 10 timing classes on associated decisions. Occurrence: binary Brier over all
decisions. Reported with the 11-class composed Brier, calibration by class, median error, 80% central-set coverage and set width.
MAE on successful detections is not used.

**Rule (locked before screening; `gate_lock.json`).** Intervals are paired world bootstrap, 10 000 replicates, ratio of sums
recomputed, percentile 95% on (baseline loss - candidate loss).
- Timing passes iff: lower bound > 0, Holm-adjusted two-sided bootstrap p < 0.05 over {timing, occurrence}, the candidate beats the
  world-shuffled control (lower bound > 0), no phase artefact, and the predicted placement choices change on tuning data.
- Occurrence passes iff: Holm-adjusted p < 0.05, estimate > 0, beats the shuffled control, no phase artefact.
- Phase/clock artefact: a phase-only or clock-only model beats the pooled law on screening (lower bound > 0, timing or occurrence) and the candidate's
  gain over the baseline has lower bound <= 0 on the randomised clock-origin cohort. The candidate never receives phase or clock.
- Placement change (only if the statistical parts pass): from a response table q(a,k) of replays on training worlds, the argmax of
  sum_k p(k|x) q(a,k) over {immediate, 100, 150, 200, 266, 316, 366, 416} differs from the locked fixed horizon on >= 10% of tuning
  decisions with mean predicted hit-probability gain >= 1 pp.
- Leakage or invalid timestamps: repair, add a regression test, rerun on the fresh `screen_repair` block (and only then).

**Branches.** Timing passes: build the minimal policy (small action set, one-step gain, fallback, decision log). Only occurrence
passes: occurrence gate over the locked fixed horizon with a sensing-only fallback (labelled occurrence gating). Neither or
inconclusive: stop model expansion; run the independent fixed-policy comparison; report how much timing information remains
unproven. Diagnostic (outside the gate): cue age vs pooled law.

## 5. Locked comparison (all branches)

Same worlds, streams, absolute-time noise, fallback phases and event definitions in every arm (the exogenous hash is checked).
Arms: continuous sensing (P0, shown at its realized cost); A (the 180 ms rule); best feasible sensing-only policy; H200; H316; best
fixed horizon; sham (forecast of 2 s earlier) at the best fixed horizon; the adaptive or occurrence-gated policy only if its gate passed;
a true-lead offline diagnostic (event-specific truth: the look starts at `max(decision tick, onset)`, fallback = H316 for cues with no
onset in the horizon; it also knows which cues are real, a privilege that is reported).

Selection on tuning worlds only, with thresholds from the fresh calibration cohort:
- fixed horizon: immediate, 100, 150, 200, 266, 316, 366, 416 ms; lowest tuning failure, ties to the smaller horizon;
- sensing-only: `n in {4,5,6,8}` looks x gap `{100,...,260}` ms (step 20); candidates whose tuning cost is within
  `|dcost| <= 0.1 pp and <= 5% relative` of the selected fixed arm, lowest tuning failure.

Primary contrast: best fixed horizon vs best sensing-only (Gate P failure branch); H316 reported separately. Family of three for Holm
on bootstrap two-sided p: {best fixed vs sensing-only, best fixed vs sham, H316 vs H200}; everything else descriptive.
`V_pp = 100 (P_fail comparator - P_fail candidate)`; absolute failure, timely/late/missed, wins/losses, net, cost, valid idle
exposure, false alarms; >= 10 000 paired world-bootstrap replicates with ratios recomputed; event-weighted and world-weighted
estimates (world-weighted = mean of per-world failure rates over event-bearing worlds); no equivalence claim from an interval crossing zero.
Cost matching: direct if `|dcost| <= 0.1 pp and <= 5% relative`; otherwise the sensing-only frontier inside the overlap, refit per
replicate, no extrapolation. False alarms: one-sided 95% upper bound <= 1 per valid idle minute for both compared arms (Garwood and
world-cluster bootstrap, event-free worlds included, 1 s refractory); nominal and signed +/-0.1 Hz offset checks; thresholds are never
retuned on evaluation data.

Final cohort size: eligible events are counted outcome-blind from the generator on the 700 `final` worlds; if fewer than 500, the whole
`final_reserve` block is added before any arm is run. Strict independent-event sensitivity: one eligible event per event-bearing world,
the one with the smallest `sha256("seed:event_index")`. The pooled analysis keeps every event and clusters by world. 500 correlated
events are not called independent; the paired-discordance precision (SE of V_pp) is reported; the 500 target does not guarantee power.

Secondary checks (after the primary is locked, one factor at a time, `secondary` cohort): clock-origin-randomised replicate
(`robot.task_lattice_shift_ms="random"`, `task_clock_origin_s="random"`); 2.5% cap; 100/300 ms deadlines (rescoring);
two traffic shifts (motion lag 35 -> 75 ms for timing, false-cue rate x3 for false cues); queued-forecast pure delay and stale-feature delay
(labelled separately). No factorial, no new dataset.

## 6. Stages (Docker, `make p3 P3_ARGS=<stage>`)

`manifest`, `historical`, `provenance`, `gate_fit` (train+tune, writes the lock), `gate_screen` (once), `gate_clock`, then the
comparison stages added in `phase3_eval.py`. Raw runs go to ignored `artifacts/phase3-20261212/`.

## 7. Amendments made before the final cohort was opened (no final outcome existed)

1. **True-lead diagnostic alignment.** The first definition (look starts exactly at the true onset, offset 0) was the arm `DX`; on the tuning
   worlds it failed more than the fixed H316 (0.522 vs 0.474), so it was not an informative reference. The look-start offset after the true
   onset is therefore a tuning choice over `{0, 50, 100, 150, 200, 250}` ms (`Arm.offset_ms`, policy option `true_lead_offset_ms`),
   selected on tuning worlds only (lowest failure, ties to the smaller offset) and locked in `eval/comparison_lock.json`. The lead is
   event-specific truth (the next eligible onset in [tick - 150 ms, tick + 450 ms]); a cue with no such onset falls back to H316, so the arm never
   discards a cue because it knows the cue is false. It is a privileged reference, never a comparator for a claim.
2. **Forecast queue delay.** `scheduler.forecast_queue_delay_ms` (default 0, identical) delays delivery of completed forecasts with unchanged
   contents; used only by the secondary pure-delay check. `traffic.added_delay_ms` (existing) is the separate stale-feature check.
3. **Parallel threshold fit.** `fit_threshold` is run per arm in forked workers; the function is unchanged and deterministic.
4. **Tuning stage executed twice.** The first execution wrote a lock that lacked the true-lead offset; that lock was deleted before any commit
   and the stage was rerun (the main arm records are cached and identical). Nothing from the final cohort existed at that time.
