# The Value of Communication Side Information in Adaptive Integrated Sensing and Communications

**Developer implementation specification • v1.0 • 11 December 2026**

Build a reproducible research system for Milad Natanzi and Roya Taheri. Deliver one immutable Linux Docker image with one project CLI, checked-in experiment plans, automated tests and a paper-ready evidence trail. This document specifies work to implement. Commands below define the required interface. No runs, performance numbers or compatibility results are implied.

## 1. Scientific contract

**R01 — Primary question.** For the same detector, radio opportunities and false-alarm constraint, does information available from communication before a decision improve the probability of detecting physical motion within 200 ms at equal realized sensing cost? At equal reliability, how much sensing cost can be avoided after accounting for the cost of obtaining the information?

Start with one connected mobile robot, one monitored region and a known association between the device and that region. The robot is the physical target. Define the illuminating UE and receiver separately. A moving transmitter, a passive reflector and an unrelated UE produce different observations. Record which geometry each run uses. Later introduce distractors and uncertain association. Charge one shared acquisition once, even when it observes multiple targets.

**R02 — Evidence classes.** Attach exactly one class to every run and figure panel.

| Class | What it supports | Prohibited inference |
|---|---|---|
| SYNTHETIC | Analytical limits, scheduler behavior, sensitivity to controlled priors | Real traffic predicts real movement |
| RAY_TRACED | Performance under explicit propagation and motion assumptions | Measured hardware performance |
| TRAFFIC_ONLY | Metadata availability, prediction if independent onset labels exist | RF detection benefit |
| OTA_REPLAY | Performance on recorded IQ with causal sample selection | Transmitted resources, actual energy or throughput saved |
| HYBRID | Measured signals with explicitly simulated side information or timing | A measured cross-layer relationship |
| PAIRED_REAL | Joint behavior on synchronized device, network and radio recordings | Generalization beyond tested devices and environments |

Record origin per channel as well. Never align unrelated captures by normalized time, class name or random pairing and call them paired. Keep a failed or negative result. A model that gains nothing is a valid scientific outcome.

## 2. Build order and repository

Work in a dedicated repository or branch. Inspect existing MDSense code, licenses, tests and configuration before reuse. Preserve it as an independently executable baseline at a recorded commit. If unavailable, label the new implementation DE-CuSum reimplementation, document differences and do not claim reproduction. Do not modify NeoRU, the host driver or another running experiment.

| Gate | Required work | Minimum evidence before advancing dependent work |
|---|---|---|
| G00 | Inventory host, storage, sources, licensing and existing baseline | host.json, sources.lock, risk register |
| G01 | Build image and validate CPU and GPU paths | image digest, software inventory, T01–T03 |
| G02 | Implement ingestion, schemas, clocks and splits | quality reports, T04–T07 |
| G03 | Build deterministic event engine and physical labels | reference timelines, T08–T10 |
| G04 | Implement baselines, side models and controller | frozen parameters, T11–T15 |
| G05 | Integrate radio simulation and measured replay | physical checks, T16–T19 |
| G06 | Run pilot, fix analysis plan and freeze holdout | signed-off plan hash, T20–T22 |
| G07 | Run paired evaluation, robustness and reporting | result ledger, T23–T26 |
| G08 | Add synchronized lab validation when available | clock audit and T27–T28 |

G02 data discovery and G03 synthetic work may proceed independently. Mark unavailable data BLOCKED for that branch. No placeholder results. Every gate writes status, UTC time, commit, input hashes, evidence paths and corrective action. A required blocked gate prevents its dependent claim.

Create these paths and keep domain logic out of notebooks.

- docker/ for Dockerfile, entrypoint, health checks and build provenance. Root compose.yaml and Makefile.
- locks/ for base digest, system packages, Python hashes, SDK commits, model and dataset revisions.
- configs/ for versioned schemas, source manifests, simulation, policies, thresholds, experiment matrices and analysis plans.
- src/isaclab/ with cli, ingest, clocks, splits, events, traffic, radio, policies, scheduler, metrics, statistics, provenance and reporting modules.
- tests/ with unit, property, integration, gpu, replay, regression, failure and tiny licensed or generated fixtures.
- docs/ with installation, methods, assumptions, source audit, troubleshooting, decisions and traceability.csv.
- scripts/ for host preflight, fetch, verification, backup and clean-room reproduction. Exclude credentials, datasets, caches and generated results from Git and Docker context.

## 3. G00–G01 • One Docker image

**R03 — Host.** Target Ubuntu 22.04 x86-64, two H100 NVL GPUs and the installed NVIDIA driver. Detect actual hardware. Record GPU UUIDs, VRAM, current allocations, clocks, driver, CPU, RAM, file system, Docker Engine, Compose v2 and NVIDIA Container Toolkit. Run nvidia-smi on host and inside a minimal pinned CUDA container. Check Docker GPU access, writable output UID/GID, free bytes and inodes. Estimate peak storage from selected downloads, unpacking, cache, checkpoints and logs plus 20% headroom. Refuse an oversized plan. The full NVIDIA trace collection alone is about 141 GB. Start with selected files.

**R04 — Dependency resolution.** Start by testing a digest-pinned NVIDIA CUDA 13.0 development image on Ubuntu 22.04 with a locked Python 3.12 build. Use a matching runtime stage with all required shared libraries and JIT components. The SDK lists GH200 and DGX Spark validation. Treat H100 support as a test outcome. The CUDA version displayed by nvidia-smi alone does not establish wheel or JIT compatibility.

1. Resolve the requested Aerial ISAC SDK 1.1 release to an actual release reference and full commit. If unavailable, record the discrepancy and identify the exact tested revision. Verify the checkout, submodules and license. Inspect its pyproject.toml, requirements and examples. Never guess a tag or pin a moving branch.
2. Evaluate Sionna 2.2.x with its compatible Sionna RT, Mitsuba, Dr.Jit and CUDA-enabled PyTorch builds. Verify RCSSolver and sionna.phy.isac APIs on that revision. Resolve the SDK requirements and rt extra for simulation and the measured extra for capture support. Follow the checked-out installation instructions in a disposable resolver environment. Build non-editable wheels for production.
3. Lock NumPy, SciPy, SimPy, pandas or Polars, PyArrow, scikit-learn, Pydantic, YAML, plotting, ROS bag reader, PCAP reader, video decoder, Hugging Face client, pytest, Hypothesis and lint tools. Use archive readers for ROS data. Keep robot simulation optional. Do not require Isaac Sim, a GUI, a live RAN or ROS daemons for the primary experiment.
4. Resolve a single environment first. If incompatible, isolate /opt/venvs/core, /opt/venvs/rt and /opt/venvs/ota inside the same image. Invoke explicit interpreters in subprocesses with versioned Parquet or array interfaces, bounded timeouts and propagated exit codes. Never mix native libraries through global PYTHONPATH. Record the dependency conflict and the chosen solution.
5. Freeze all transitive hashes, system package versions, package sources and wheel hashes. Build from a verified wheelhouse. Run pip check per environment, emit an SBOM, package inventory and license report. Rebuild from clean cache. Pin the resulting image digest for all reported runs. No runtime installation.
6. Run as non-root. Mount raw data read-only for computation, artifacts and caches separately writable. Limit shared memory, workers, CPU threads and GPU memory after profiling. No privileged mode, host Docker socket or embedded tokens. Default to offline execution with a read-only root and writable temporary directory. Only the explicit fetch job gets network access, a staging directory and ephemeral credentials. Promote downloads atomically after checks. Same image for every job.
7. Support one GPU by default and two independent workers by GPU UUID. Assign disjoint scenario IDs and deterministic seeds. Do not parallelize a single causal episode across workers. Avoid sharing a GPU with existing jobs without authorization. Bound logs to 25 MiB per file, four rotations per worker, including container logs. Monitor free space and checkpoint before the configured floor. Never log per-sample arrays by default.

**Required Make interface.** Implement these commands in order. Make must print the underlying Compose command, return nonzero on failure and use the same container entrypoint for local and CI runs.

```bash
make preflight
make lock
make build
make doctor
make test-cpu
make test-gpu GPU=0
make smoke GPU=0
make audit-sources
make fetch SOURCE=nvidia RUNS=002,008
make verify-data
make replay RUNS=002,008 GPU=0
make pilot PLAN=configs/pilot.yaml GPU=0
make freeze PLAN=configs/confirmatory.yaml
make evaluate PLAN=configs/confirmatory.yaml GPUS=0,1
make report STUDY_ID=<frozen-study-id>
make verify STUDY_ID=<frozen-study-id>
make reproduce RUN_ID=<completed-run-id>
```

Replace angle-bracket arguments with identifiers printed by prior commands. Also implement make resume RUN_ID=..., make test-failure, make test-all and make paired. The smoke target must work without external data. A GPU request that falls back to CPU fails. A missing optional model must be visible as BLOCKED. No automatic downloads on startup.

## 4. G02 • Data acquisition and contracts

**R05 — Audit before training.** For each source record URL, DOI or revision, license, permitted use, access date, bytes, SHA-256, extraction tool, file list, sample count, clock origin, resolution, device mapping, labels and missing fields. Verify tiny samples before full downloads. Reject path traversal, duplicate IDs, unexpected schemas and checksum failures. Keep originals immutable. Do not redistribute restricted captures. Use only authorized lab data. Strip payloads and pseudonymize identifiers in derived traffic features.

| Source and official entry point | First job and limits |
|---|---|
| [NVIDIA SRS IQ](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq) | Start with 002 for pedestrian pipeline checks and 008 for background diagnostics. Inspect the current manifest. Runs 001–006 have trajectory annotations. 007 has robot video without published trajectories. 009 changes the array. Do not assume trajectories label motion onset. |
| [RoboCup ROSbag](https://pmc.ncbi.nlm.nih.gov/articles/PMC11615538/) | Inspect cmd_vel, IMU, joint states and odometry. Measure command-to-motion lag and distinguish message timestamps from network arrival. Confirm that feedback is independent of the commanded velocity. |
| [Sawyer](https://zenodo.org/records/15007304) and [NAVBOT25](https://pmc.ncbi.nlm.nih.gov/articles/PMC13080677/) | Inventory normal sessions, PCAP coverage, clock domains and independent movement labels. A task label or experiment start is insufficient for lead-time evaluation. |
| [UR10e](https://data.mendeley.com/datasets/xsnpgfz5mb/1) | Compare planned and measured motion, preserve 50 Hz measurement resolution. Use for dynamics calibration only unless alignment is verified. |
| [UNSW-IoTraffic](https://iotanalytics.unsw.edu.au/unsw-iotraffic.html) | Optional traffic representation benchmark. Exclude from physical prediction metrics. |

Record a decision per source as accepted for a named endpoint, diagnostic only or excluded with reason. Assign splits by robot, session, day and environment before windowing. Keep overlapping windows, repeated paths and derived augmentations in one group. Hash and freeze the split manifest. Fit preprocessing, hash projections, model parameters, calibration and thresholds on training or validation only. If a source is too small for a holdout, report a case study.

**R06 — Time and schemas.** Use signed int64 nanoseconds relative to an episode origin, preserve original clock ticks and record real precision. Store event time, observed time and available time independently. Fit clock offset and drift from synchronization markers, store residual and uncertainty bounds. Never align by maximizing test prediction accuracy. Mark unknown offsets as unknown. No lead-time claim smaller than time uncertainty.

All tables require schema_version, source_id, session_id, episode_id, evidence_class and row_id. Use Parquet for tables and chunked complex arrays with dimensions, units, dtype, axis order and checksums for IQ. Include these fields where applicable.

| Table | Essential fields |
|---|---|
| traffic | device_key, direction, length_bytes, protocol, observed_ns, available_ns, capture_point |
| commands | issue_ns, arrival_ns, available_ns, command_type, units, permission_scope |
| truth | target_key, position_m, velocity_mps, onset_ns, end_ns, uncertainty_ns, annotation_method, valid_interval |
| radio | link_key, tx_key, rx_key, acquisition_ns, available_ns, SRS configuration, antenna geometry, sample_mask, array_uri |
| decisions | policy, decision_ns, input_cutoff_ns, prior, statistic, action, requested_cost, granted_cost, denial_reason, deadline_ns |
| outcomes | event_key, alarm_ns, matched, missed, late, latency_ms, exposure_s, false_alarms, cost, cost_unit |

Truth lives behind the evaluator interface. Policy inputs exclude future frames, labels, filenames, source IDs, ground-truth geometry and hidden simulator state. Log a hash of the exact visible observations for each decision.

## 5. G03–G04 • Implement the experiment

**R07 — Physical process.** Start with a reproducible stop–start robot on a bounded path. Include idle periods, acceleration, turns, stops, cancelled commands, commands without movement, externally initiated motion and unrelated traffic bursts. Generate a latent task, then separate command, network delivery, actuation and motion processes. Do not derive realistic traffic from future truth. For controlled synthetic channels only, generate noisy cues conditional on events and label them synthetic. Include false cues during idle periods. Save independent random streams for motion, traffic, queueing, channel, receiver noise and policy exploration.

For the initial mobile robot pilot define onset as the first crossing above 0.10 m/s sustained for 100 ms after at least 500 ms below 0.03 m/s. End after 300 ms below 0.03 m/s. These are proposed pilot settings, not universal constants. Validate against stationary noise and independent annotations, check sensitivity, freeze by platform and exclude ambiguous intervals with counts. Use joint speed in rad/s with separate calibrated thresholds for arms. Future samples can confirm offline labels only. Reserve full prehistory and deadline coverage for each scored event.

**R08 — Event engine.** Use a priority queue or SimPy with explicit tie ordering. At each tick release completed prior deliveries, update observable features, decide, apply admission and budget rules, acquire permitted samples, then enqueue processed observations after actual or modeled delay. A decision cannot consume its own measurement. Define whether a same-time arrival precedes a decision and test it. Track queue wait, processing, delivery, stalls and drops separately. Use simulated time for modeled latency and synchronized wall time for actual benchmarks. Never sum measured and modeled versions of the same delay.

**R09 — Communication inputs.** At time t estimate the probability of a new onset in (t,t+H] using only available observations. Start with H = 200 ms and trailing windows of 25, 100 and 500 ms. Include counts, bytes, direction ratios, interarrival summaries, burst rate, missingness and age. No payloads or persistent identity shortcuts. Identify what the proposed deployment point can actually see. An application command requires an authorized application interface. Never assume the RU can read it.

- S0 uses radio evidence and the common resource state alone.
- S1 adds trailing metadata with a regularized logistic predictor.
- S2 adds Roya's LSH representation. Record feature normalization, hash family, projections, seed, window and similarity. If unavailable, use a clearly labeled independent baseline with 64 random hyperplane bits on standardized vectors and Hamming similarity to training prototypes. Handle zero vectors explicitly. Device identity confidence is not a motion probability. Train a separate onset predictor.
- S3 adds authorized current activity state. S4 adds delivered commands. Test each separately. They need not be ordered by usefulness.
- Oracle knows true onset times for scheduling only. It must still acquire measurements, respect costs and issue alarms through the same detector. Call it a reference unless optimality is proved.

Calibrate probabilities on held-out validation sessions, report Brier score, precision–recall curves, reliability by bin, coverage, false cues per idle minute and usable lead time after processing. Compare history-only and history-plus-traffic predictors on the same eligible ticks. Count missed forecasts, including episodes without packets. Report the fraction with positive lead beyond clock uncertainty. Test whether traffic helps after conditioning on radio history and load. Do not equate a classification score with mutual information.

**R10 — Detection and scheduling.** Use a shared detector for all non-oracle and oracle schedules. Start with a scalar causal motion score from RF measurements. Estimate pre/post-change densities on training data, regularize tails and log the likelihood ratio. If quantized, save bin edges, pseudocounts and units. For the DE-CuSum reference implement the following recurrence with decision time measured in opportunities.

```text
W starts at 0
when W < 0, skip and recover W = min(0, W + mu)
when W >= 0, request an acquisition
on delivery of a valid score z, W = max(-h, W + log(f1(z)/f0(z)))
on denial or missing score, never insert a zero-valued measurement
on W >= A, emit alarm at delivery time and apply the frozen reset rule
```

Use positive mu, h and A. Document how pending grants, late arrivals and out-of-order results are handled. For the first implementation allow one pending detector update per link, discard stale duplicates and count them. Apply identical post-alarm reset and refractory settings to all policies. No ground-truth resets.

Implement periodic, randomized budget-matched, fixed burst, DE-CuSum, traffic-only scheduling with RF confirmation, and fused scheduling. For a transparent first fused policy recover negative W every opportunity as above, permit an early burst if calibrated probability exceeds theta and age is below TTL, and retain a maximum-gap request even when traffic is silent. Limit burst length and cooldown. Keep detector updates RF-only. Match S0 by disabling the trigger. Log requests denied by the common scheduler. A request guarantee is not a measurement guarantee.

For the value-based extension define a finite horizon belief model with idle, moving and elapsed-deadline state, remaining budget and pending observation. Specify transition and observation kernels and penalties for late/missed events, false alarms and grants. Compare expected losses for waiting and sampling via backward induction on a small discretized model. Use the same remaining horizon for both actions. Validate against exhaustive enumeration. For larger models label approximations and report runtime, grid error and policy gap. Extra free information cannot worsen an optimum when it can be ignored. This does not guarantee a benefit for a fitted controller or costly information.

## 6. G05 • Radio and replay

**R11 — Integrate in increasing complexity.** Read [Sionna releases](https://github.com/NVlabs/sionna/releases), [Aerial SDK](https://github.com/NVIDIA/aerial-isac-sdk), its examples/ota and examples/simulation at the locked revision, and the [NeuralMTI model card](https://huggingface.co/nvidia/aerial-isac-neural-mti).

1. Start with an analytical single reflector and no clutter. Verify delay from path length and Doppler from the finite difference of path length divided by wavelength with the declared sign. Specify absolute versus direct-path-relative delay. Never apply monostatic factors of two to bistatic geometry.
2. Run a static room, a moving point, then a robot proxy with documented RCS, orientation, materials, occlusion, antenna patterns, clutter and receiver errors. Validate phase continuity across slow time. Record scene files, ray settings, coordinate frames, sample rate, SCS, bandwidth, antenna spacing, waveform, noise convention and link budget.
3. Reproduce one upstream example unchanged. Build a tested adapter from paths to channel to received SRS to estimated CSI. Keep simulated truth channels separate from noisy estimates. Document normalization, cyclic prefix, pilot mapping, frequency ordering and complex precision. Do not apply a channel or add noise twice. Compare native SDK and adapter outputs on an identical fixture.
4. Use the SDK reader for raw captures. Check per-UE mapping, gaps, antenna order, timestamps and waveform metadata. Reproduce the reference measured chain before changing it. Start with conventional clutter suppression. Use only trailing coherent processing windows and charge their complete acquisition and processing delay. A 2.5 ms SRS interval is not the detector latency.
5. Distinguish processing fewer complete windows from acquiring fewer SRS symbols. For sparse acquisition enforce masks before estimation, clutter updates, synchronization and Doppler processing. Use contiguous bursts or a verified irregular-sampling estimator. Never treat gaps as consecutive samples. Cache only schedule-independent data. Do not serve maps computed from ungranted frames.
6. Evaluate NeuralMTI as an optional paired ablation. Check model hash, preprocessing, array shape, magnitude versus power, taper, synchronization, temporal receptive field and look-ahead. Charge any buffering. If incompatible, isolate as offline analysis. Do not assume vendor simulation gains transfer to measured data.
7. For NVIDIA 007, obtain independent video annotations and synchronization uncertainty before scoring robot movement. Check that actual starts exist inside the field of view. Entry into view is a different endpoint. For 008 inspect coverage and capture gaps before counting background exposure. Report limited exposure honestly.

## 7. G06–G07 • Controlled evaluation

**R12 — Costs.** Maintain separate ledgers for acquisition requests, actual granted resource elements, reserved but unused resources, processed frames, compute time, bytes, energy and communication goodput. Define acquisition cost as the union of extra occupied resource elements divided by eligible resource elements in the same time-frequency region. Count overlaps once. Report existing reusable pilots separately. In replay report processed fraction and selected SRS fraction. If there is no scheduling model, do not convert either into radio savings. Use a common causal token bucket with a declared capacity and refill, total episode cap and shared admission rules. Record the denominator at every run. Enforce resource feasibility including minimum probe policies.

Measure incremental compute cost of features, LSH and inference. Report paired GPU and CPU timings after warmup, synchronize GPU benchmarks, log median and p95. Report joules only with a stated instrument, baseline subtraction and uncertainty. Model communication loss using the same packet arrivals, scheduler, retransmission rules and deadlines with and without extra grants. If absent, mark throughput unavailable.

**R13 — Pilot and freeze.** Treat the following as design defaults, not findings.

| Stage | Plan |
|---|---|
| Smoke | Two synthetic seeds, one idle and one moving fixture, one denial, one late result, all core policies |
| Pilot | 10 independent worlds, budgets 2.5% and 5%, 200 ms deadline, no cue, delayed cue and useful cue, identical world per policy |
| Main | At least 30 independent simulated worlds per primary comparison as a planning floor. Estimate final count from paired pilot variance, target effect and 95% interval precision. Exclude pilot worlds. |
| Sensitivity | Budgets 1/2.5/5/10%, lead −100/0/25/50/100/200/500 ms, network delay 0/20/100/200 ms, loss 0/5/15/30%, SNR −20/−10/0/10/20/30 dB, load 10/50/95% and 1/5/20/100 devices |
| Stress | Stale and shuffled cues, misassociation, silent motion, false commands, clock drift, clutter shift, new device, new room, receiver mismatch and burst loss |

Negative lead means post-onset availability. Vary predictive sensitivity and false cue rate separately. Use one-factor sweeps plus prespecified interactions of lead × delay, sensing cost × load and cue quality × budget. Avoid a full Cartesian product. Estimate runtime from the pilot, set hard limits, publish the expanded matrix and planned count before submission. Freeze source revisions, holdouts, model weights, tuning grid, deadlines, alarm threshold selection, costs, exclusions and analysis code. New tuning after holdout creates a new exploratory study.

**R14 — Scoring.** Primary comparison is fused S2 versus the same controller with communication disabled at 5% budget. Repeat at 2.5% and compare to the strongest validation-selected sensing-only baseline. Use a 200 ms deadline and target at most one false alarm per idle minute, matching the prior study design. Tune on validation under identical search budgets.

- Match each alarm to at most one eligible event of the same target, earliest unmatched onset first. Count first alarm in [onset, onset + deadline] as timely. Report late, missed, duplicate and early alarms separately. Early predictions cannot count as RF confirmations. Count alarms during eligible idle time as false, including premature confirmations. Preserve all idle exposure during policy sleep. Define active-period duplicate handling and end censoring before scoring.
- P_fail = 1 − timely detections / eligible events. Report counts, late fraction, latency quantiles among successes and deadline-censored outcomes. Undefined denominators produce NA. False-alarm rate = false alarms / eligible idle minutes. Show exposure and a one-sided 95% upper limit. Under a Poisson assumption zero false alarms over 131 seconds still gives about 1.37 per minute at the upper limit. Do not certify the target from that clip. Examine clustering and use independent sessions for uncertainty when possible.
- Pair by independent world or recording session. Use 10,000 paired cluster bootstrap resamples for a 95% interval on the primary difference, preserving policies together. Do not treat windows or frames as independent. For few recordings show individual results and avoid population claims. Predeclare multiplicity controls for secondary claims.
- For equal-cost comparison use a frozen tolerance of 0.1 percentage point of eligible resources, report actual differences and mark mismatches. Compare overlapping cost curves without extrapolation. At equal reliability report relative savings (C0 − C1)/C0 only for feasible points with C0 > 0. Report negative gains. Distinguish tested operating points from proven optima. Show acquisition and side processing costs separately unless a justified conversion exists.

## 8. Mandatory acceptance tests

Implement each ID as an executable test or independently runnable validation script. Store machine-readable observed value, expected condition, status, duration and evidence URI. Mark PASS, FAIL, BLOCKED or NOT_APPLICABLE with justification. Missing evidence cannot pass. Numerical tolerances below are initial acceptance criteria. Change only by a recorded decision before confirmation.

| ID | Requirements | Fixture and pass condition |
|---|---|---|
| T01 | R03 R04 | Clean build, offline restart, non-root user, read-only inputs, package checks and digest inventory all succeed. |
| T02 | R03 R04 | On each selected GPU run tensor arithmetic, real RT kernel and SDK smoke. Verify actual device and finite outputs. Unavailable GPU request exits nonzero. |
| T03 | R04 | Two concurrent workers produce disjoint run IDs and complete the same seed set as serial. Integer outputs match. Compare normalized FP32 fixtures at rtol 1e-4 and atol 1e-6. Record nondeterministic paths. |
| T04 | R05 | Corrupt checksum, truncated IQ, wrong axis count, duplicate key and unsafe archive path must each fail before scoring. |
| T05 | R05 R09 | Assert zero overlap of frozen groups, original asset hashes and window ancestry. Alter test data and verify training artifacts stay unchanged. |
| T06 | R06 | Inject known time offset, drift, rollover and reordered arrivals. Recover fixture alignment within one source tick or reject ambiguous inputs. |
| T07 | R01 R06 | Replace all future observations and truth after a cutoff. Earlier non-oracle features and actions must remain identical. Include cutoff ties. |
| T08 | R07 | Stationary noise, brief spike, sustained crossing, stop and restart yield the exact annotated event count and onset within one sample. |
| T09 | R08 | Denied, delayed, lost, duplicated and stale grants never create phantom observations. Reconcile requests with final states and pending queue. |
| T10 | R07 R08 | Changing policy leaves exogenous trajectories, packet arrivals and latent noise identical. Endogenous queue states may differ. |
| T11 | R09 | Zero vectors, no packets and expired cues give valid flags and finite predictions. Permuted identities and filenames cannot change metadata features. |
| T12 | R09 | Confirm that only pre-decision traffic contributes to predictions. Fit calibration without holdout access. Show reliability and prior-only control on a known Bernoulli fixture. |
| T13 | R10 | Hand-computed DE-CuSum path covers negative truncation, recovery, crossing and reset. Disabled fusion yields identical actions and costs to the declared S0 reference. |
| T14 | R10 | Tiny exact belief model matches exhaustive expected cost within 1e-8. Independent free cue gives zero optimal gain. Perfect free cue cannot increase optimal loss. |
| T15 | R10 R12 | Always-on requests, starvation and simultaneous targets never exceed the budget. Count one shared grant once. No traffic-only alarm can score as confirmed. |
| T16 | R11 | Noiseless single-path delay and Doppler peaks are within one resolution bin of geometry. Static reflector peaks at zero Doppler before filtering. Check approaching and receding signs. |
| T17 | R11 | Reference SDK example and adapter agree on axes, timing and peaks within one bin. Preserve upstream output and explain any differences. |
| T18 | R06 R11 | Replace all unselected IQ with sentinel noise. Selected outputs and causal state remain unchanged. Gaps retain true elapsed time. |
| T19 | R02 R11 | OTA metadata match the pinned manifest. Missing labels block event scoring. NeuralMTI incompatible input fails explicitly. No replay report can claim measured spectrum savings. |
| T20 | R12 | Hand-count resource ledger including pilot reuse, shared grants and queue drops. Check conservation and the zero-additional-RF-cost case. |
| T21 | R14 | Fixture alarms at −1, 0, 200 and 201 ms in separate episodes classify as early, timely, timely and late. Check duplicates, censoring, zero events and zero idle exposure. |
| T22 | R13 R14 | Freeze prevents changed thresholds, partitions, model or code from entering the same confirmatory study. Reject incomplete policy pairs. |
| T23 | R14 | Identical policies yield zero paired difference. Verify known sign, bootstrap group integrity, rate units and the 131-second zero-alarm bound. |
| T24 | R15 | Kill a worker mid-write, resume and compare completed logical tables against uninterrupted output. No duplicate rows, silent omissions or false completion markers. |
| T25 | R03 R15 | Simulate disk floor, GPU OOM, blocked source, worker timeout and bad schema. Preserve existing evidence, return failure and record actionable diagnosis. |
| T26 | R02 R15 | Regenerate every figure offline. A changed input hash, missing run, incorrect evidence label or unresolved claim link must fail verification. |
| T27 | R06 R16 | Synchronized markers before and after each session establish a known residual bound. Unknown association or clock uncertainty exceeding claimed lead blocks that claim. |
| T28 | R01 R16 | Evaluate withheld paired sessions with silent-motion and command-without-motion controls. Show all sessions including null effects, misses and exclusions. |

## 9. Reporting and handoff

**R15 — Traceability.** Compute study_id from canonical frozen plan, code commit, environment digest and data manifests. Compute run_id from study_id, scenario, policy, fold, seed and replicate. Keep attempt_id separate for retries. Record any dirty tree patch hash for exploratory work and require clean commits for confirmation. Write to temporary paths, verify checksums and rename atomically. Store RNG, estimator, detector, queue, cost, cursor and pending delivery state in versioned checkpoints. Lock a run before writing. Require an explicit new study for incompatible resumes.

Each artifacts/<study_id>/<run_id>/ must contain resolved.yaml, manifest.json, seeds.json, status.json, metrics.json, decisions.parquet, outcomes.parquet, resource_ledger.parquet, quality.json, bounded logs and SHA256SUMS. Store shared immutable raw inputs once. Manifest fields include UTC start/end, exact command, Git SHA, image digest, package versions, hardware UUID, source hashes, schema versions, split hash, parent checkpoints, model hashes, timing mode and evidence class. Finalize COMPLETE only after integrity checks. Collect planned, completed, failed, excluded and blocked counts.

At study level deliver frozen plan, source and split manifests, test JUnit XML, gate reports, exclusions.csv, changes.md, summary.parquet, claim_index.csv, English methods and limitations, and a one-command offline reproduction script. Link every paper number to claim_id, table cell, metric definition, analysis commit, run IDs, source hashes, confidence method and verification status. Include SVG/PDF figures and the exact CSV behind each.

Required figures are cost versus deadline failure with feasible points, false alarms versus exposure, benefit versus usable lead and cue reliability, paired effect by session, forecast calibration, acquisition versus processing cost, and conventional versus neural processing. Keep measured, simulated and hybrid panels visibly separate. Publish a table of where side information hurts or has no detectable benefit.

**R16 — Paired lab extension.** Use authorized private testbed data. First validate logging with a repeatable moving platform and independent motion sensor or calibrated camera. Record controller issue, network observation, application receipt, actuator feedback, physical motion, radio acquisition and processed availability on a common clock. Verify access to actual IQ and clock synchronization before claiming end-to-end capability. Log sensor geometry, ground truth and device association independently. Use controlled stationary and motion sessions, randomized idle gaps, unrelated load and held-out days. Maintain existing equipment safeguards. Keep the scheduler observation-only until timing and overhead have been measured. No live NeoRU or O-RAN integration is required to pass the simulation branch.

## 10. Release decision

The first review package must contain G00–G04 evidence, an offline smoke transcript, one inspectable timeline, the exact small-model comparison and a source feasibility table. The second adds G05 replay and simulation checks. Only then commit compute to G06–G07. Report G08 separately.

Stop and investigate if future-data tests fail, labels are ambiguous, a masked sample changes results, comparisons exceed cost tolerance, a driver silently falls back or the rank of policies changes without an explanation after resume. Do not tune for a favorable ranking. If traffic is uninformative, quantify the lead time, reliability and cost regimes in which the theoretical advantage disappears. If independent paired data are missing, restrict conclusions to conditional simulation and separately measured component behavior.

**Final developer response:** list completed gates, exact reproduction commands, artifact locations, test totals by status, unresolved blockers, supported claims and explicitly unsupported claims. Include no fabricated measurements or estimated publication probabilities.

Baseline reading: [Sense Less, Miss Less](https://arxiv.org/abs/2611.00439) and [Robust Lightweight IoT Device Fingerprinting](https://arxiv.org/abs/2610.27351). Keep the implementation differences from each prior method in docs/methods.md.
