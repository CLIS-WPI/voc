# VOC Phase 2 handoff: when does communication side information help adaptive ISAC?

Status: development study complete. **Confirmatory execution stays on HOLD** (`release_decision.json`).
Branch `integration/voc-glrt-docker` (fast-forward pushes only; not merged to main). All execution ran in the
`voc-glrt` Compose project, service `isac`, image `isaclab:1.0.0`
(`sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`).

## 1. Answers

**(a) Under which tested conditions does communication help at matched cost?**
Realized slot cost of A and B differs by at most 0.005 pp in every cell, so every contrast is a direct
matched-cost contrast (the sensing-only frontier gives the same values within 0.2 pp). The answer has two parts.

* *Fixed heuristic (primary design: look ends 200 ms after the cue).* At 10 dB, 5% cap, 200 ms deadline,
  delivery probability 1, V is a supported benefit (simultaneous 95% band) only at leads 100, 125 and 150 ms
  (+19.7, +22.5, +16.9 pp) and a supported **harm** at -50, 0, 25 and 250 ms (down to -24.7 pp). Delivery
  scales V roughly proportionally (15-22 pp per unit delivery probability at 100-150 ms, r^2 >= 0.97).
  Sham cues give |V| <= 2.8 pp (mean 0.3). False-cue multipliers 0/1/2 move V by <= 1.1 pp.
  At 2.5% cap the lead-100 gain drops from +19.7 to +12.4 pp; at a 100 ms deadline only lead 200 ms
  benefits; at 300 ms the gain is small (A already fails only 22%).
* *Lead-matched placement (disclosed ablation, uses the true lead, not deployable).* Supported benefit at
  all 11 leads from -100 to 250 ms for delivery 1 (+9.0 to +32.6 pp) and for delivery 0.5 except -100 ms
  (unresolved). So the information is usable over a much wider lead range than the fixed heuristic exploits;
  the supported harm in the primary grid is a property of the heuristic, not of the information.
* The previous statistic (coverage-conditioned "effective lead") is retained only as a labelled diagnostic.

**(b) Does the natural task-driven stream reach those conditions?**
Partly. The natural stream delivers a cue to 86% of eligible events (14% missing); the median input lead is
250 ms (70% of all events >= 200 ms, 43% >= 250 ms). That lies outside the fixed heuristic's window:
V = -7.4 pp (95% CI -15.5 to 0.6, unresolved). With the placement horizon matched to that lead (316 ms,
chosen on development worlds) V = +15.4 pp (CI 6.2 to 24.5) on development worlds but +8.0 pp
(CI -0.5 to 16.1) on untouched worlds (default horizon on the same worlds: -0.6 pp). So: reachable in
principle, **not demonstrated** beyond development. Added delays 25/50/100 ms give -1.9/+4.9/0.0 pp;
the 100 ms cell is not a pure delay (see deviations).

**(c) Which observations would falsify the explanation?**
Explanation: cue information helps only if its lead is usable by the placement rule (and the cue arrives early
enough to leave time before the deadline), the benefit scales with delivery, and a mistimed triggered look
displaces useful scheduled looks. Falsifiers: sham or shuffled cues producing a gain; V not proportional to
nested delivery thinning; lead-matched placement failing to beat the fixed horizon outside its window, or
harm persisting once the placement is matched to the lead; a benefit that does not shrink with lower
headroom (higher cap, longer deadline). **Already falsified:** the part of the boundary model that moves the
benefit window with the deadline (`200 - D` shift): on held-out rescoring at 100 and 300 ms its RMSE was
7.0 pp against 4.5 pp for a constant and sign accuracy 54%.

## 2. What was done (commits on the integration branch)

| Step | Content | Commits |
|---|---|---|
| 0/1 baseline, lead audit | previous 5% tables recomputed in Docker; per-world/arm/event lead rows (input, actionable, placement), cue stream with unmatched cues, funnel, historical-join audit; stream v2 (independent keyed bursts, nested delivery thinning, nested false-cue multiplier, added delay); provenance on worlds | `c1b427d` |
| 2 drift, Gate A | production path reproduced; `drift_model` (clutter_rotation, common_lo); joint-offset GLRT as optional compensation; Gate A protocol, freeze (UB target 0.75), validation | `27625ee 24ff93d 0b97a5b d97ec70` |
| 3 grid | `phase2_grid.py` (cells, calibration, freeze, compact records, reductions), protocol, grid, slices, ablation, held-out, figures | `7e57990 6741551 cae3adf e7e8f1e e90d09b faabf98` and later |

Gate A (`gate_a/gate_a_decision.json`): the production detector passes nominal; it fails at |offset| = 0.5 Hz
and with legacy clutter-only rotation. The compensated detector restores FA control at +-0.5 Hz but loses
3-7 pp sensitivity and is not qualified at nominal (retention 0.70-0.81 under slow motion: slow target motion
and drift are partly degenerate). Decision: proceed with the production detector inside |offset| <= 0.1 Hz;
broader claims stay on HOLD.

Lead audit finding: the historical coverage-conditioned statistic was not mis-credited (denied/unscored
credits 0 in controlled cue, 1-2 in task-driven); its flaw is conditioning on coverage. The all-event
availability tables show that the previous controlled stream had leads <150 ms for 85% of events.

## 3. Results map (all under `evidence/phase2-20261212/`)

* `protocol.md` (written before the primary cohort was read; Amendments 1 and 2), `primary_freeze.json/.sha256`, `boundary_lock.json`.
* `results/`: `value_surface_primary.csv` (55 cells), `value_surface_tuned_horizon_ablation.csv`, `false_trigger_slice.csv`, `budget_deadline_panel.csv`,
  `task_driven_value.csv`, `task_driven_horizon_*.{csv,json}`, `boundary_*`, `per_world_primary.csv`, `per_event_primary.csv`, `per_event_task_driven.csv`,
  `lead_availability_by_cell.csv`, `funnel_by_cell.csv`, `cue_stream_primary.csv`, `manipulation_checks_primary.csv`, `detector_calibration_primary.csv`, `fa_exposure_primary.csv`,
  `cost_failure_*.csv`, `key_facts.json`, `reduce_summary.json`. Superseded: `value_surface_tuned_end_aligned_SUPERSEDED.csv`.
* `figures/`: seven vector PDFs with a source CSV each.  `note/phase2_note.tex` (not compiled: no TeX in the image).
* `gate_a/`, `prior_recompute/`, `pilot/`, `tests/`, `test_summary.json`, `environment_versions.json`, `release_decision.json`, `SHA256SUMS`, `recompute/`.

## 4. Deviations and disclosures (all recorded, none expands the studied claim)

1. Gate A calibration target 0.75 instead of 1.0 (a UB<=1 qualification on held-out worlds would otherwise be a coin flip). Set before any validation world was read; the first freeze is kept as `gate_a_freeze_superseded_target1p0.*`.
2. The first Gate A decision flag keyed on the compensated detector; re-keyed to the production detector (first file kept).
3. Lead-matched ablation added after reading the 200-world pilot; its first definition (look *ends* at onset) was mis-specified and replaced (Amendment 1; superseded CSV and raw cells kept). It is exploratory and changes no primary endpoint.
4. The task-driven horizon sweep (Amendment 2) was declared before it ran; selection uses development outcomes by design, the held-out worlds are the test.
5. The boundary model structure was iterated once on development cells only (7 -> 9 parameters, adding the late-cue harm region) before locking. `kappa` and `w` sit at/near bounds; the cap-2.5% term is weakly identified.
6. Added delay interacts with the forecast features: the trailing windows (25/100/500 ms) key on observation time, so a delay of >= a window removes packets from it. The D=100 cell tests stale features, not a pure shift; not fixed (outside scope: no new models).
7. The freeze file records source `6741551`; later commits added only grid/reduction code, one ledger key (`physical_hash`), the placement-horizon override (default-identical, tested) and tests. Calibration code paths are unchanged.
8. Host Python: at least ten no-op invocations (empty heredocs, `python3 -c 1`) were issued by mistake; none read or wrote data, ran analysis or tests. All analysis ran in Docker.
9. V(R=0) = +1.1 pp, not 0: B still sees the false-cue background. The contrast against A is what is reported; sham gives the cue-free reference.
10. The 5% cap is not binding (A and B use ~0.96%); cost matching is therefore trivially met and the cap-2.5% cells carry the budget question.

## 5. Reuse map

Reused: `integration_study` (arms, run_cohort, fit_threshold, interpolated_gap, `_alarm_times`, CSV/JSON helpers), `engine`/`policies`/`glrt`/`radio`/`traffic`/`events` (extended, defaults bit-identical), `metrics.score_episode`.
Added: `lead_audit.py`, `phase2_audit.py`, `phase2.py`, `phase2_grid.py`, `tests/test_phase2.py`; CLI `p2-prior|p2-smoke|p2-gate-a|p2-grid`; Make targets `test-select|p2-*`.

## 6. Commands (Docker only; every invocation names the project)

```
make test-cpu; make test-gpu; make test-failure                       # baseline and final
make p2-prior; make p2-smoke; make p2-gate-a P2_ARGS="dev|freeze|validate"
make p2-grid P2_ARGS="freeze --workers 56"
for s in pilot baseline grid fa_slice budget tuned taskdriven td_horizon; do make p2-grid P2_ARGS="$s --workers 56"; done
make p2-grid P2_ARGS="reduce"; make p2-grid P2_ARGS="lock"            # commit boundary_lock.json before the next line
make p2-grid P2_ARGS="heldout_run --workers 56"; make p2-grid P2_ARGS="heldout"
make p2-grid P2_ARGS="td_horizon_eval --workers 56"; make p2-grid P2_ARGS="tables"; make p2-grid P2_ARGS="facts"; make p2-grid P2_ARGS="report"
```

Each `make` prints project, image ID, source SHA and tree hash. The source is mounted read-only into the image (PYTHONPATH=/workspace/src), so the image is **not** self-contained with respect to source; the SHA and tree hash identify it. No host library is mounted; the PHY layer is the in-repo simulation (no Sionna/PHY upgrade was touched). Dependencies: `environment_versions.json`.

## 7. Seeds and cohorts

See `protocol.md`. Development only; forbidden and reserved ranges (including 10000-11499 and 30000-31599) untouched; study `study-68b55a0ec461da283d6b` was not executed, `study-d7cb97256544f7018e43` and `study-0ba4f0ea665f4eb300d1` unchanged.

## 8. Runtime and disk (64 CPU, one H100 idle; GPU not needed)

Calibration 7 min (both modes); pilot 3; baselines 3; 55-cell grid ~10; slices+budget ~4; ablation ~5 (x2); task-driven ~2; held-out ~9; reductions <1 min each. Raw cells 1.9 GB under ignored `artifacts/phase2-20261212/`; evidence 5 MB. Free disk ~269 GB (97% used). No prune, clean or blanket deletion was run; no file was removed.

## 9. Tests

`test_summary.json`: baseline 95 passed / 1 skipped / 2 deselected; final 118 passed / 1 skipped / 2 deselected (23 new); GPU 2 passed; failure 2 passed. The skip is the repository's packaged-event-table check; the 2 deselected carry the `gpu` marker and run under `test-gpu`. No existing test changed.

## 10. Limitations

178 eligible events per primary cell (CI half-widths 6-9 pp; simultaneous bands wider); one SNR, geometry and detector; one threshold design; held-out task-driven set is three cells on 200 worlds. The boundary model is descriptive, was fitted on 109 development cells, and fails on deadline extrapolation and task-driven transfer. No confirmatory claim is made.
