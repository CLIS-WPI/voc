# VOC • End-to-end implementation and validation order

**Research question** — The Value of Communication Side Information in Adaptive Integrated Sensing and Communications

**Repository** — https://github.com/CLIS-WPI/voc

**Execution authority.** Resume engineering, diagnosis, environment preparation and development tests now. This order supersedes the previous pause for those activities. Keep large confirmatory runs paused until the release conditions in Section 9 pass. Proceed through every feasible step autonomously. Preserve negative results. A passing implementation can yield zero benefit.

## 0. Preserve the record and establish a working branch

1. Inspect the current Git history, working tree, running jobs and output volumes. Record full SHAs, image digest, host and GPU UUID, source locks and active run IDs. Checkpoint any running large VOC experiment at an atomic boundary. Leave unrelated jobs alone. Preserve uncommitted work.
2. Retain the original studies and immutable copies of their checksums. The provisional study-d7cb97256544f7018e43 has a documented metadata overwrite. Study-0ba4f0ea665f4eb300d1 is the historical synthetic reference, executed from 761403c and reported at f6dc89d. Review the later diagnostic revision 8d05ce1 and all subsequent changes. Treat study-68b55a0ec461da283d6b at 85531e4 as the previously frozen 1,500-world plan. Verify actual execution status before proceeding. Never reuse its ID for a modified plan.
3. Create a separate branch and new output root. Require exclusive study creation, immutable manifests and atomic promotion of completed results. Test failed freeze, interrupted write, concurrent writers and deterministic resume. A failed operation must leave previous hashes unchanged.
4. For each requirement below record test ID, exact command, input SHA, expected result, observed result, status, evidence path and corrective commit. Use PASS, FAIL, BLOCKED or NOT_APPLICABLE with justification. Keep each scientific correction in an identifiable commit. Run existing unit, acceptance and failure suites first. Report deselections and skips.
5. Use an offline analysis job with read-only original inputs. Use the existing approved GPU 0. Build and dependency-fetch jobs may use authorized network access. Set disk and runtime estimates, bounded logs, checkpoints and a free-space floor before long jobs.

## 1. Reconstruct the historical study and add regression tests

Use a clean checkout with the recorded configuration, trained assets and runtime if available. Recompute from records. Flag differences in any local diagnostic environment. Treat values below as historical observations, never as targets for the corrected implementation.

| ID | Check | Required evidence |
|---|---|---|
| H01 | Reconstruct 30 seeds 5000–5029 for the useful-cue condition. | One row per world, including seven event-free worlds. Reconcile 24 eligible events in 23 worlds. Keep idle exposure and costs for every valid world. |
| H02 | Join by immutable physical event ID and world. | Verify the revised 5% paired table of 4 both timely, 2 fused only, 0 control only, 18 neither. Verify 6 and 4 marginal successes. Recompute 2.5% independently. Reject missing, duplicated or misaligned pairs. |
| H03 | Reconcile oracle results. | Compare historical 0 timely, 10 late, 14 missed against diagnostic 0, 11, 13 and oracle_v2 7, 12, 5. Identify changed event IDs, scoring windows, code, assets and configurations. Provide both classifications and a reason for each discrepancy. |
| H04 | Reconstruct request spacing and sample counts. | Check the observed 320 ms spacing and the historical diagnostic counts below four samples, 2,184/3,750 at 2.5% and 46/3,750 at 5%. Record attempts, valid observations and detector updates separately. |
| H05 | Reconstruct the timestamp defect. | Check historical useful-cue records for 69/8,297 packets with availability before observation and 35 potentially visible early on the 10 ms forecast grid across 13 worlds. Quantify actual affected decisions with the trained predictor. |

The historical seeds are regression fixtures. Restrict all tuning to separate development data. Report unresolved provenance instead of silently adjusting the reconstruction.

## 2. Repair the event generator and time semantics

**C01 — Time contract.** In events.py, traffic.py and engine.py store issue, observation, availability, feature-ready, decision, request, admission, acquisition start/end, delivery, detector update and alarm times as integer nanoseconds. Define clock origins and tie ordering. Draw each packet observation time once and derive its availability from that value plus nonnegative delays. Disallow observed > available. At decision t require both timestamps <= t, and require the feature itself to be ready. Define trailing windows explicitly. Compute cue age from the actual source timestamp at the current decision, including forecast-cache age. Reject or quarantine corrupted records with counts.

**C02 — Causal invariance tests.** Across normal, stress and missing-data branches, mutate future packets, future trajectory samples, labels after the cutoff and ungranted IQ separately. Hold the observed prefix and exogenous draws fixed. Every earlier feature, decision, detector state and alarm must stay identical for non-oracle policies. Include equal timestamps, delayed and out-of-order packets, clock drift, silent devices, and data just outside the cutoff. Verify no label, file name or stable identity acts as a feature shortcut. Test availability at both forecast ticks and intervening decisions.

**C03 — Two explicit simulation modes.**

- CONTROLLED_CUE generates synthetic information conditional on truth to measure sensitivity to imposed reliability and lead. Label every chart accordingly.
- TASK_DRIVEN generates a latent task, controller command, transport, delivery or cancellation, actuator response, physical trajectory and independent motion labels. Generate packet timing and size from application and network processes. Generate motion through the actuation process. Prevent access from the packet generator to future motion labels. Include cancelled commands, silent external motion and unrelated traffic bursts. Record lead as an observed output in this mode.

Separate application delay, observation delay and processing delay. Use independent keyed RNG streams per world and mechanism. Match exogenous draws across policy arms. Permit actions to change endogenous queues only through explicit state transitions. Preserve separate train, calibration, validation, historical and new test groups before windowing.

## 3. Fix the scheduler, detector and resource accounting together

**D01 — Establish attainable performance.** On development worlds evaluate continuous radio acquisition, periodic, randomized, fixed bursts, original DE-CuSum, corrected DE-CuSum, original oracle, oracle_v2, a pre-onset reservation reference, zero-processing-delay, unconstrained-resource and ideal-observation diagnostics. Change one mechanism at a time. The unconstrained case must explicitly describe local token limits, global cap and busy opportunities. For each event log request, denial reason, actual sample times, score, log-likelihood increment, detector state before and after, alarm and deadline. Separate inability to acquire, insufficient valid samples, inadequate evidence, refractory suppression and late delivery.

**D02 — Timing.** The old configuration uses 2 ms decision ticks, a 250 ms cooldown, a 180 ms maximum gap, 66 ms acquisition and a 200 ms deadline. A state of −2 recovering at 0.1 per tick reaches zero after 40 ms. Check the resulting 320 ms request interval. Specify one recovery clock and its units. Evaluate the meaning of recovery while an observation is pending or the controller is in cooldown. Implement explicit states for waiting, pending, recovery and alarm refractory periods. Define precedence for fallback, communication trigger, cooldown and hard constraints. Ensure maximum-gap requests are feasible or record their violations and causes.

Test alternating strong and weak evidence, persistent idle, missing data and delayed delivery. Demonstrate a trace where changing only past detector evidence changes a feasible next request. Also test a case where a hard constraint prevents adaptation. A fixed schedule is a legitimate outcome in constrained regimes. Never enforce variation by injecting randomness.

**D03 — Observation validity.** Build training and inference observations through the same acquisition and masking code. Record requested, granted, acquired and usable sample counts, actual timestamps and gap distribution. Fit score densities on training observations spanning realized masks, sample counts, noise levels and schedules. Evaluate conditional calibration by sample count and time spacing. Compare the original full-sample model against a mask-aware implementation. Model the score uncertainty when evidence is sparse. Do not fill denied samples with zeros or allow an invalid observation to generate a physical alarm.

Evaluate feasible windows of 10, 20, 33, 50, 66 and 100 ms in development. Derive each duration from the actual sample times and waveform. Report integration loss, Doppler resolution and probability of acquiring a usable window before the deadline. A shorter window cannot inherit the longer window's resolution by assumption.

**D04 — Resource ledger.** Record token balances immediately before and after each admission, including rejected requests. The historical engine writes the final token balance into ledger rows. Fix that behavior and test chronological replay. Validate refill and reservations with overlapping and out-of-order requests. Charge one shared acquisition once. Test a completely denied request for exactly one terminal completion, including the scheduled-completion path. Reconcile each request with denial, delivery or end censoring.

Report nominal cap, reserved cost, unused reservations, actual occupied slots, processing and incremental radio resources separately. A slot count becomes an RE count only with an explicit time-frequency mapping. At 5% nominal budget the historical measured simulation usage was near 1%. Explain whether local limits or the schedule prevented additional useful acquisitions. Report cap-matched results and realized-cost-matched results with a prespecified tolerance of 0.1 percentage point. Show cost differences by world and their distribution.

## 4. Repair the study controls

Each intervention must have an executable manipulation check and a negative control. Record which variables changed, the distribution at the consumer, and what remained invariant. A valid intervention can produce an unchanged outcome.

| ID | Scenario | Required implementation and test |
|---|---|---|
| S01 | Network delay | Sweep the delay actually consumed by the packet predictor. In task-driven mode independently vary command transport. Verify expected changes in availability, decision-visible features or physical timing. |
| S02 | Network load | Separate traffic intensity from radio occupancy. Drive scheduler contention explicitly and measure realized busy fraction, queue delay, grants and goodput. |
| S03 | Misassociation | Route another device's accessible stream to the affected target and measure the actual pairing error. Renaming an ignored key cannot implement this test. |
| S04 | False commands | Generate observable command-related traffic without movement. Verify packet or authorized command inputs actually change. |
| S05 | Shuffled cues | Shift whole timestamp-consistent histories or exchange matched donor streams. Preserve timing order, load and marginal statistics. Test that lead association is disrupted. |
| S06 | Loss | Compare independent drops with correlated bursts at comparable mean loss. Report loss-run lengths and delivery gaps. |
| S07 | Silent motion and new devices | Suppress target cues while retaining background traffic. Hold out device profiles and sessions. Report fallback coverage. |
| S08 | SNR | Verify configuration keys activate the intended branch. The historical refit check uses radio__snr_db while the sweep metadata uses x_snr_db. Test frozen-detector and explicitly retrained sensitivity as separate protocols. |
| S09 | Sham traffic trigger | Match the frequency and burst duration of assisted requests with cues independent of onset. Compare with genuine cues to isolate timing value. |

## 5. Separate scheduling gains from detector gains

Keep the original scheduling-only research question primary. Compare fused_s2 with fused_s2_nocomms using identical detector, thresholds, fallback, admission, cooldown and exogenous conditions. Disabling communication must remove only the cue. Check that the disabled arm retains the same maximum-gap fallback. Run a zero-information equivalence fixture.

Use a separate exploratory 2 × 2 experiment.

| Arm | Scheduling input | Detector input |
|---|---|---|
| A | Radio history | Radio |
| B | Radio history plus communication | Radio |
| C | Radio history | Radio plus communication |
| D | Radio history plus communication | Radio plus communication |

If detector state feeds back into scheduling, include fixed acquisition traces to isolate the detector effect. Verify no future cue can affect the score of an earlier observation. Record the forecast vintage attached to each decision and detector update.

Audit fused_prior. Repeatedly adding the same forecast log-odds to successive RF increments can count a cue several times. A forecast of onset within the next 200 ms and a probability of current motion have different targets. Define the event state and prediction horizon. Derive a consistent sequential prior update or label the score as a heuristic. Test neutral, missing, repeated, stale, contradictory and saturated cues. A cached cue alone must not produce accumulating independent evidence. Require valid physical evidence for every confirmation.

Evaluate existing Bayesian, VoI and reservation candidates on development data. Account for the cost of reservation, release and lost communication opportunities. Report the best validation-selected sensing-only comparator. Keep every attempted policy and its outcome in the development ledger.

## 6. Rebuild scoring and statistical analysis

**M01 — Common risk interval.** Define a single valid-time mask for warm-up, missing truth, ambiguous boundaries, session end and idle periods. Apply it consistently to both alarms and exposure. Treat an event spanning warm-up correctly. Exclude right-censored starts from deadline scoring unless a valid censoring method is specified. If a 100 ms grace period after motion is used, assign its alarms and time consistently. Resolve the historical oracle discrepancy with a per-event diff.

**M02 — Event matching.** Match alarms by target, session and unique event, at most once. Test −1, 0, 200 and 201 ms offsets in separate fixtures. Cover overlapping windows, duplicate alarms, events without alarms, zero events, zero idle time, sleep, and warm-up alarms. Enforce timely + late + missed = eligible. Only timely counts as success. Count an early idle confirmation as a false alarm. Verify against an independent small reference implementation.

**M03 — Inference.** Use pooled event-weighted failure difference as the primary estimand, assisted minus disabled. Report the mean paired world difference separately. Resample independent worlds or sessions together across arms, recomputing pooled numerators and denominators inside each replicate. Record handling of zero-event resamples. Use at least 10,000 paired replicates and a recorded seed. For sparse discordance also show exact paired inference when the independence assumptions apply. Check sign, ties, interval coverage in simulated null cases and p-values within [0,1]. Do not interpret a doubled bootstrap tail fraction with tied zero mass as an exact test.

**M04 — False alarms.** Show idle seconds, counts, point estimates and one-sided 95% upper limits per arm. For the 1/min target, require upper limit <= 1 to claim certification. Assess clustering and overdispersion. Report session-aware sensitivity when needed. Select thresholds on development data under per-arm constraints. Never let an undefined false-alarm rate or a pooled average across policies count as passing an individual constraint. If no threshold is feasible, report infeasibility and preserve descriptive results.

**M05 — Sample size.** Rebuild the power script from verified discordant outcomes. Prespecify the smallest effect worth detecting, assumed discordance in both directions, desired power, type-I error and cluster structure. Run conservative sensitivity cases and empirical coverage checks. Two favorable discordances and zero unfavorable ones give a fragile planning estimate. Establish an independent idle-exposure target using a stated planning rate and probability of meeting the upper-bound criterion. Treat 300 minutes as a candidate to validate.

Plan for at least 1,000 independent eligible events in the primary evaluation. Prefer one prespecified index event per independent event-bearing world for that floor. Retain all eligible events in the pooled analysis with world clustering. If several events per world are required, report actual independent worlds and justify effective size. Set a fixed cohort or blinded accrual rule before unsealing policy outcomes. Additional batches may depend only on prespecified exposure or eligibility counts. Never extend sampling based on effect direction or significance.

## 7. Build and validate the physical-layer environment

1. Preserve the historical image. Build a new digest-pinned image with explicit network-enabled dependency acquisition and offline runtime. Lock Python, CUDA-compatible PyTorch, Sionna PHY, Sionna RT, Mitsuba, Dr.Jit and NVIDIA Aerial ISAC SDK revisions. Use isolated virtual environments within one image if dependencies conflict. Record complete build logs, wheel hashes, pip check and runtime inventory.
2. Test actual imports including aerial_isac.sensing and aerial_isac.pipeline against the checked-out SDK. Verify that a GPU ray-tracing kernel runs on the permitted H100. Run an unmodified upstream example. Check output numerically. Record exact blockers and continue independent work when credentials or infrastructure are unavailable.
3. Verify static and moving single-reflector scenes using expected path delay, bistatic Doppler sign and magnitude within one resolution bin. Then test LOS, NLOS, multipath, clutter, phase continuity, receiver impairments and received OFDM/SRS samples. Preserve actual irregular time intervals. Test that ungranted samples cannot affect channel estimation, synchronization, clutter learning or Doppler maps.
4. Obtain authorized full IQ for NVIDIA runs 002 and 008 with pinned dataset revision, byte counts and checksums. Validate reference replay and background exposure. Metadata alone cannot pass replay. Test conventional processing first. Evaluate NeuralMTI separately after its model revision, input conditioning, look-ahead and timing have been checked. Keep OTA labels and simulated priors identifiable.
5. Use physical measurements only for claims they support. A paired real-world traffic benefit requires synchronized communication inputs, RF samples and independent motion labels from the same sessions, with measured clock uncertainty. When absent, label the corresponding claim BLOCKED. Keep replay processing savings, simulated radio costs and measured hardware energy distinct.

## 8. Mathematical and independent validation

Update MATHEMATICAL_ANALYSIS.tex using a general partially observed system with acquisition delay, admission, pending measurements, deadlines and explicit cue cost. Define the optimal policy value using feasible action sets that allow a free cue to be ignored. Distinguish gross value from net value after mandatory access or processing costs. Establish conditions for zero value when no feasible action changes. For strict gain show that adapting the action changes expected loss on a set of positive probability. State all assumptions. Positive conditional mutual information alone is insufficient.

Validate on a small finite problem by independent exhaustive enumeration and backward induction. Include perfect, delayed, independent and costly cues, full coverage and scarce budgets. Verify optimal free-cue value is nonnegative within numerical tolerance. A fitted heuristic can perform worse. Report solver error, model mismatch and all counterexamples.

Independently recompute a sample of raw-to-table results in a second script that does not import the production scoring or reporting functions. Replace literal numerical results in report templates with validated calculations. Change a fixture and verify that every dependent table, caption and claim changes consistently. Fail verification on stale numbers, mismatched IDs, missing pairs and unverifiable input hashes.

## 9. Release criteria and execution order

Run engineering smoke tests and small development studies as soon as their prerequisites pass. Include a controlled sequence of historical reproduction, clock fix, scoring fix, schedule fix, detector calibration fix and combined correction. Use the same development worlds for paired comparisons and report interactions. A change in the sign of a result requires explanation, never automatic rejection.

Before large-scale execution, produce a machine-readable release report with each test, observed result, evidence URI, and study branch. Require all of the following relevant conditions.

- Historical discrepancies are reproduced or specifically bounded. No unresolved discrepancy can affect the new primary endpoint.
- Clock invariants, causal cutoff tests, masking, scoring, resource accounting, valid detector calibration and active stress controls pass. The primary ablation differs only in communication access.
- The new sample-size and exposure plan, independent test groups and numerical analysis are fixed. Historical and previously examined test seeds are excluded from new confirmation.
- The exact clean code commit, image digest, model parameters, split hashes, study matrix, runtime and storage estimates are recorded. Freeze to a new ID. A later change requires a new version.
- For the requested large physical-layer study, the Sionna GPU and reference checks must pass. Reserve a separate tested plan for any large analytical synthetic experiment. A replay or NeuralMTI blocker applies to that specific branch. Preserve the original Sionna objective.
- If an operating point is infeasible, record that status and run the prespecified descriptive evaluation where meaningful. A positive benefit or a significant result is never an engineering release condition.

Once ready, execute the new frozen comparison at 5% nominal budget and 200 ms deadline, with 2.5% secondary. Use the predeclared additional sweeps over cue lead, reliability, loss, contention, SNR, budget and deadline. Start with a runtime benchmark and a balanced staged design. Do not count sensitivity rows toward independent primary accrual. Verify the new study from a clean checkout and reproduce a selected case in each primary arm.

## 10. Required handoff

Return the actual commands executed, full commit and image IDs, release decision, evidence locations, passed/failed/blocked/skipped tests and unresolved dependencies. Keep outputs under a unique project evidence directory. Deliver the following files or clearly mapped equivalents.

- HISTORICAL_RECONCILIATION.md, event_pairs.csv, oracle_event_diff.csv
- CAUSALITY_AUDIT.md, TIMING_AND_SCHEDULER.md, DETECTOR_CALIBRATION.md
- manipulation_checks.csv, cost_ledger.csv, false_alarm_exposure.csv
- STATISTICAL_POWER_ANALYSIS.md, paired_results.csv, independent_verification.json
- SIONNA_VALIDATION_REPORT.md, OTA_REPLAY_REPORT.md, MATHEMATICAL_ANALYSIS.tex
- release_decision.json, frozen_plan.yaml, environment.lock, SHA256SUMS
- English third-person Methods, Results and Limitations in LaTeX, publication-ready PDF figures, underlying CSVs, and a claim index linking each reported number to its inputs.

**First progress report:** deliver the historical reconciliation, failing regression tests, corrected timeline for one event, and evidence showing whether communication cues change actual decisions. Continue all authorized work through verification. If a branch is blocked, state the precise missing dependency, last command and error, attempted remedies and remaining scope.
