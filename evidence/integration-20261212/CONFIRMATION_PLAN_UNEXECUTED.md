# Confirmation plan (NOT executed, HOLD)

Nothing below has been run. It waits for independent review of the integration and development
evidence and for Milad's approval.

## Question and primary contrast
Does cue-assisted sampling (D) reduce 200 ms deadline failure relative to the same sensing at the
same cost without the cue (C), under CONTROLLED_CUE at the 5% cap and SNR 10 dB? Primary
contrast D-C, event-weighted, whole-world paired bootstrap (at least 10,000 resamples). Secondary:
B-A, C-A, interaction (D-C)-(B-A), and the sham arm S. TASK_DRIVEN is run as a separate realism
branch with its own conclusion; it is not pooled with the controlled branch.

## Seeds
Use a fresh, disjoint range registered before generation, for example **30000-31599**.
Do **not** use 10000-11499: `configs/followup_primary.yaml` lists it, so the previous 1,500-world
study consumed it and it stays closed. Also excluded: 1000-1029, 2000-2009, 3000-3009,
5000-5029, 7000-7002, 9000-9002, 4000-4119, 4200-4239, 4300-4419, 20000-20149, and every range in
`integration_study.SEED_PLAN` (21000-24399; `assert_disjoint` checks this). The manifest, with
the seed list hash, is written and hashed before any world is generated.

## Size and power
Development rate: 0.85 eligible events per world (170 per 200). 1,600 worlds give about 1,360
eligible events, above the 1,000 required. Development discordant pairs for D-C: 43 only-D, 17
only-C of 170 (35% discordant). At 1,000 eligible events the standard error of the paired
difference is about 1.8 pp, about 2.0 pp after an assumed 1.1 to 1.15 whole-world clustering inflation (to be measured on the validation cohort), so the
minimum detectable effect at 80% power (two-sided 5%) is about 5.6 pp. The development estimate
is -15.3 pp, so the study is powered for the controlled effect, and for ruling out a harm larger
than about 6 pp under TASK_DRIVEN (where development gave +5.9 pp). It is not powered for the
nonuniform-sampling interaction (development SE about 3.5 pp); that stays exploratory.

False-alarm exposure: development idle exposure is 7,464 s over 200 worlds (37 s per world).
1,600 worlds give about 16 hours of idle time, which certifies at most 1 per minute with a
margin when the true rate is below 0.7 per minute.

## Pre-registered rules
- Calibration cohort of at least 200 fresh worlds (the 60-world cohort left stationary-control
  bounds at 1.0 to 1.2); thresholds, placement, cooldown and the sensing-only baseline are chosen
  on a separate validation cohort and frozen (calibration map hash recorded) before generation.
- Cost within 0.1 pp realized; otherwise the contrast is reported as not cost matched.
- Required before running: an oscillator-drift mitigation or an explicit phase-stability
  assumption in the claim (the 0.5 Hz drift control failed calibration).
- Report uncertified false-alarm exposure as uncertified. No parameter is changed after reading
  a confirmatory outcome. Per-world checkpoints and verified resume.

## Runtime and storage (from the development runs, 32 workers)
Core arms only. The task-driven core run took 251 s for about 660 world-passes (about 0.4 s each with 32 workers), so 1,600 evaluation worlds plus
the same calibration, validation and controls passes is roughly 20 to 40 minutes, assuming
linear scaling. Raw data at about 0.15 MB per world-file: roughly 0.3 to 0.5 GB. All
inside the VOC container; 271 GB free.
