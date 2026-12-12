# VOC integration handoff

Branch `integration/voc-glrt-docker` (from `recovery/e2e-20261212` @ `154b81c`, with the audit
branch `audit/oracle-feasibility-20261212` @ `ce13af5` merged by reuse, not by history).
Evidence directory: `evidence/integration-20261212/`. Nothing here was merged into `main`.
Status: **HOLD on any large confirmation.** See `release_decision.json`.

## 1. What was found

| Question | Answer (all numbers are development cohorts, never confirmatory) |
|---|---|
| Does the GLRT detector reproduce the audit? | Yes. Look-wise max relative difference 5.9e-8 on 120 historical audit worlds (`parity/detector_parity.json`). Differential-energy baseline unchanged (39 false alarms, 0 detections, as in the audit). |
| Does an independent recomputation agree? | Yes. `verify-dev` rescoring with a separate reference scorer, alarm replay, counter and ledger invariants and an independent bootstrap: 0 problems on all three runs. |
| Does the cue help when controlled? (5% cap, 200 worlds, 170 eligible events) | Yes, at equal cost. B-A -13.5 pp deadline failure (95% -21.8 to -5.2); D-C -15.3 pp (-24.0 to -6.6); sham-trigger arm S is no better than A (D-S -16.5 pp). Realized cost 0.96% for all five core arms. |
| Does nonuniform sampling help once the token bucket is respected? | No evidence. C-A +0.0 pp (-3.6 to +3.6). Interaction (D-C)-(B-A) -1.8 pp (-8.5 to +5.3). |
| Does it help under realistic task-driven traffic? | No. B-A +6.5 pp (-1.7 to +14.5). Median effective lead 38 ms (controlled: 107 ms). The forecast model is weak and the command traffic arrives mostly after onset. |
| At the same cost, versus the best sensing-only baseline? | The cue lowers the cost of a given failure rate: at 0.75% slot use, assisted 35.3% failure vs sensing-only 63.5% (P250). But continuous sensing-only (P0, 3.33% cost, inside the 5% cap) fails only 7.6%, far better than anything at 0.96%. The cue is a cost saver, not an accuracy winner, under this cap. |
| At 2.5% cap? | B-A -10.0 pp (-18.1 to -1.9), D-C -6.5 pp (-14.6 to +1.8). At refill 0.025 tokens/slot a 6-sample look over 132 slots is infeasible; the bucket grants 4 (`feasible_schedule_table.csv`), so the 2.5% arms are a different, weaker design. |
| False alarms | All five core arms certified at most 1 per idle minute (Poisson and world-cluster upper bounds 0.66 to 0.81). Stationary-robot control with active sensing: A 17 alarms in 1,520 s, upper bound 1.007 (borderline); C 1.147 and D 1.194 slightly above 1. |
| Robustness (frozen thresholds, 40 worlds each) | SNR 5/15 dB, 500 us timestamp jitter, 2x clutter: false-alarm bounds 0.88 to 1.26 per minute. **0.5 Hz oscillator drift destroys calibration** (about 1,300 false alarms per arm, upper bound about 54 per minute). The detector assumes phase-stable sensing. |

## 2. Reuse map

| Need | Reused as is | Fixed in place | New |
|---|---|---|---|
| Time model, scheduler, token bucket, radio, world generator | `time_contract`, `scheduler.py`, `radio.py`, `events.py`, `config.py` | `radio.py` (drift option plumbed), `events.py` (`robot.stationary` null control), `engine.py` (timestamp jitter, look ledger) | |
| Detector | `radio.motion_score` (historical baseline) | | `glrt.py` kernel (ported from audit), `verify_dev.reference_score` (independent) |
| Policies | `policies.py` fallback cadence and cue trigger | cue cooldown; per-world random fallback phase (see 4.1) | |
| Study driver | `studies.py` kept for the closed studies | | `integration_study.py` replaces the abandoned WIP; one driver for pilot, calibration, selection, evaluation, controls |
| Feasibility | `feasibility.py` | | `feasible_schedule_table.csv` |
| PHY | `isaclab-phy-host` image | `phy_check.py` rewritten for Sionna RT 1.2.1; image rebuilt as 1.1.0 with a pinned base and no `|| true` | |
| Docker | `compose.yaml`, `compose.integration.yaml`, `Makefile` | extended | `compose.phy.integration.yaml`, `compose.regress.yaml`, `scripts/regress_history.sh` |

## 3. Cleanup record

`make clean-preview` (dry run) classified every top-level path KEEP and deleted nothing. The
decision was zero deletions: all candidates are historical evidence, frozen studies or required
inputs. Superseded run-1 evidence was moved to
`evidence/integration-20261212/superseded_run1_fixed_phase/`, not deleted; its raw per-world data
stays under `artifacts/integration-20261212/controlled_cue_50pm_d79e83b0ab88/`. Free disk at the
end: about 271 GB of 7.0 TB (96% used). No Docker prune, no image removal (only my own
`isaclab-phy-host:1.1.0` was rebuilt once after a Dockerfile warning).

## 4. Corrections and fixes (justified deviations)

1. **Fixed-phase aliasing (found on the validation cohort, before any evaluation read).** World
   generator tasks start on a 0.1 s lattice, so a periodic fallback look with a fixed phase
   aliases with onsets. Run 1: onset-phase resultant 0.63 for A (period 250 ms) and 0.32 to 0.56 for
   the periodic arms, against 0.09 expected under a uniform phase
   (`aliasing_run1_fixed_phase.json`). Timely counts for periodic sensing-only arms were
   non-monotone in the gap (P0 106, P100 82, A 35, P250 77 of 113). Remedy: a per-world random
   initial phase drawn from the world seed only, so paired arms share it
   (`detector.fallback_random_phase`, default on). After the fix the resultant is 0.03 to 0.08
   (`controlled_cue_50pm/aliasing_diagnostic.json`). The run-1 evaluation outputs were never read
   and that range (24000-24199) was retired.
2. **Cue never fired in the first design.** Cue cooldown (250 ms) exceeded the max gap (180 ms), so
   A equalled B and C equalled D. Cooldown is now a validation-selected design variable.
3. **Stored vs observed pooled difference.** The stored 0.146757 is the mean of cluster-bootstrap
   resamples, not the observed (93-74)/129 = 0.147287 (gap 5.3e-4). The observed value is the
   estimate; resamples give only the interval. 26 negative pairs: 21 late detector, 5 scheduling
   displacement (`negative_value_reconciliation.json`).
4. **Matched exposure.** The false-alarm denominator is idle time conditioned on usable samples and
   gaps, shared by the paired arms, and calibration groups take the max threshold over members so
   assisted arms are never calibrated looser than the sensing-only twin.
5. **Config discrepancy kept as found.** `decusum_A` is 4.0 in the yaml and 8 in the frozen
   historical run. The historical studies are not re-run, so neither was changed.
6. **Manifest label.** Every manifest is written before generation and records the study mode
   (`CONTROLLED_CUE` or `TASK_DRIVEN`) with a separate `pilot` flag, true only for the pilot run.
   The order's `mode: pilot` is therefore represented by `pilot: true`, so the scientific mode is
   never overwritten.
7. **Spec items challenged.** The audit's 8-sample unconstrained 0.5 ms cluster is infeasible under
   the bucket (rejected at the second slot; `feasible_schedule_table.csv`), so "nonuniform" is
   the endpoint family with the bucket's minimum gap. Realized cost must be matched to 0.1 pp
   rather than assumed equal because granted slots differ with abstention.
8. **Calibration depends on cohort size.** Thresholds fitted on 60 worlds give an upper bound under
   1 on that cohort and 1.0 to 1.2 on 40-world controls; confirmatory calibration needs a larger
   cohort (see the plan).

## 5. Docker commands used (all execution in the VOC containers)

```
make build doctor
make test-cpu test-gpu test-failure
make detector-check
make dev-pilot
make dev-compare            # CONTROLLED_CUE, 5% cap, full arms, controls
make dev-compare-task       # TASK_DRIVEN, 5%, core arms
make dev-compare-2p5        # CONTROLLED_CUE, 2.5%, core arms
make verify-dev report-dev
make dev-aliasing RAW=artifacts/integration-20261212/controlled_cue_50pm_d79e83b0ab88/stage2_validation OUT=evidence/integration-20261212/aliasing_run1_fixed_phase.json
make phy-check GPU=0
bash scripts/regress_history.sh
make clean-preview
docker compose -f compose.yaml -f compose.integration.yaml run --rm -T --entrypoint python isac \
  /workspace/evidence/integration-20261212/make_feasible_schedule_table.py   # and make_controls_table.py
```

Image `isaclab:1.0.0` = `sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`;
Compose project `voc-glrt`; source mounted read-only; GPU 0 only; no privileged mode; no Docker
socket mounted; runtime offline.

## 6. Runtime

Controlled 5% full-arm run 537 s; 2.5% core run 239 s; task-driven core run 251 s; pilot 196 s
(32 workers). Historical regression 25 min (negative-value analysis 1,065 s). Raw data 106 MB per
full run, 45 to 51 MB per core run.

## 7. Physical path (Sionna RT 1.2.1, Mitsuba 3.7.1, H100 NVL on GPU 0)

Known-geometry fixture, `phy/phy_check.json`: LOS 13.342563 ns and reflected 14.917440 ns match
geometry to 3e-7 ns; solver Doppler 10.442 Hz vs finite difference 10.433 Hz (0.09%), sign
agrees; stationary reflector false-alarm rate 0 of 2,000 at `nlp` 4.0 (Bonferroni ceiling 0.0033);
moving reflector detected in 2,000 of 2,000 looks at 10 dB. This is an easy fixture: it shows the
interface, sign convention and units work on ray-traced physics, not that field performance
holds. Sionna's path coefficient carries no carrier phase, so the check applies it from the traced
delay. BLOCKED branches: Aerial reference replay (the fetched traces have no motion-onset labels,
only 32 MiB prefixes were fetched, full traces about 16 GB each; command in `phy_check.json`);
NeuralMTI (package and weights absent; secondary by the order).

## 8. Disclosures

- Two early text edits and several no-op `python3` invocations (empty heredocs, `python3 -c 1`)
  ran on the host Python by mistake. No project code, data, analysis or dependency install ran
  there; all results come from Docker. I stopped using host Python for anything and used the
  editing tools.
- One diagnostic `docker compose` call without the project name created a `--rm` container under
  project `thevoc-integration`. It ran no study code and left nothing behind.
- The first regression pass ran against a mutating tree; the final one (artifacts/regress/20261212T175838)
  ran on `689d371`.

## 9. Supported conclusions

1. The detector, scheduler accounting and reporting are internally consistent and independently
   reproducible (tests, independent recomputation, historical regression).
2. With a controlled pre-onset cue, cue-assisted sampling reduces deadline failure at matched
   cost and false-alarm exposure; the sham control shows it is not a triggering artifact.
3. Nothing supports nonuniform sampling beyond the cue, nor any cue benefit under task-driven
   traffic in this simulator.
4. Under a 5% cap, continuous sensing-only dominates; the cue's value is cost, not accuracy.

Not supported: a field-performance claim, robustness to oscillator drift, a physical benefit
beyond the fixture. Confirmation stays on HOLD (`CONFIRMATION_PLAN_UNEXECUTED.md`).
