# VOC Phase 4 handoff: does forecast age improve sensing schedules?

Status: **confirmatory execution on HOLD** (`release_decision.json`). Development study on synthetic data: TASK_DRIVEN, 10 dB, 200 ms deadline, 5% cap, nominal detector, frozen Phase 2 forecast model and Phase 3 thresholds. No field or generality claim.

## Verdict (one)

**Neither.** Age correction is not supported over a fixed shift tuned to the same delay law. Under constant delay the age rule is exactly a fixed shift (identity, tested). Under jitter U(0,200) ms it did not beat the jitter-tuned fixed horizon, and the age-shuffled control did as well as the real age. Keep a fixed horizon tuned to the delay law. Confirmation stays on HOLD.

## Key results (locked final cohort: 700 worlds, 575 eligible events, 426 event-bearing worlds; lock sha256 `8cfb985d...585b`)

| contrast (comparator -> candidate) | V_pp | 95% world-cluster CI | p (Holm for first two) |
|---|---|---|---|
| distribution-tuned fixed H116 (47.8% fail) -> AGE266 (47.5% fail), primary | +0.35 | [-4.09, +4.67] | 0.909 |
| best sensing-only N5_G140 (54.1% fail) -> AGE266 | +6.61 | [+0.69, +12.50] | 0.059 |
| H316 unchanged (51.0%) -> AGE266 | +3.48 | [-0.87, +7.83] | 0.125 (not in family) |
| age-shuffled AGESH266 (47.1%) -> AGE266 | -0.35 | [-3.20, +2.53] | 0.873 |
| sensing-only -> tuned fixed H116 | +6.26 | [+0.52, +12.12] | 0.037 (not in family) |

World-weighted primary +1.15 [-3.16, +5.35]; one event per world +3.05 [-1.72, +7.91]. Cost matched (|dcost| < 0.01 pp) and the false-alarm one-sided 95% UB is 0.65-0.77 per valid idle minute (limit 1) for every arm. Exploratory deadline rescoring (not Holm-corrected, horizons tuned at 200 ms): at 100 ms the age rule is worse than the tuned fixed horizon (-3.30 [-6.11, -0.52]); at 300 ms it is -1.39 [-4.35, +1.58].
An independent reconstruction from the raw per-event rows reproduces both primary estimates and win/loss counts exactly (`eval/reconstruction_check.json`).

Secondary cohort (400 worlds, 362 events, separate worlds, each law against the horizon tuned for that law): age vs tuned fixed is +0.0 (zero delay, identical by construction), +3.04 [-1.82, +7.90] (constant 100 ms, H216), +2.49 [-1.28, +6.23] (two-state, H116); all intervals include zero. See `deviations.md` item 11 for the heterogeneity versus sensing-only.

## Questions answered

- **Generator and timestamp semantics first.** The legacy generator realized about 0.006 starts per second (not the 0.30 in the code), forced a start at 3.0 s in about 81% of worlds, and redrew the skip-ahead duration in 98.7% of cases: 79.7% of onsets fell in 3.0-3.5 s. The legacy mode is unchanged (bit-identical, tested). Continuous-time arrivals (lambda 0.03 s^-1, chosen outcome-blind to match the legacy events per world) give uniform onset phase (chi-square p = 0.70 for 100 ms bins), 0.80 events per world and 40.8% empty worlds (legacy 18.3%).
- **Historical gain.** Recount reproduces +8.23 pp (620 events, 129 wins, 78 losses), +4.73 and -16.17 pp (secondary nominal and +100 ms queue, same worlds). On a 200-world pilot with corrected arrivals, H316 vs A at zero delay is -5.14 pp [-13.16, +2.87]; the legacy-mode pilot gives +3.05 [-6.67, +12.20] and the no-forced-start diagnostic +15.0 [+2.4, +28.6] on only 40 events. The historical H316 advantage is therefore not a robust property of the corrected generator.
- **Clock.** H316 anchors the last sample of the aperture at about decision + 317 ms (first sample +251, complete +318.5 ms), not its start (`clock/anchor_table.csv`). The scheduler can read only enqueue and delivery stamps; hidden delay, onset and lead are not inputs. Rule: h_eff = h0 - residence, skip if h_eff < 66 ms (never occurred), never backdate.
- **Pilot.** 200 fresh worlds: AGE316 equals H316 / H266 / H216 at 0 / 50 / 100 ms in looks, alarms, ledgers and trigger placements in 200/200 worlds.
- **Why no gain.** With newest-delivered selection the forecast used under U(0,200) ms has residence quantiles 4 / 22 / 59 ms (`decision_diagnostics_final.csv`), so there is little age spread to correct (`math_note.md`). The tuning table is flat within sampling noise (`eval/tuning_fixed_*.csv`).

## Caveats

Frozen Phase 2 model (trained under the legacy generator); Phase 3 thresholds reused; the correction needs synchronized enqueue and delivery clocks (an interface that is assumed, not built); tuning at 523 events per law is noise-limited; all secondary conditions use different worlds. Details in `deviations.md`.

## Contents

`protocol.md` (locked before the final run), `deviations.md`, `release_decision.json`, `math_note.md`, `seed_manifest.json` (seed registry, disjoint from earlier phases), `baseline/historical_recount.json`, `generator/` (audit, intensity choice and scan, mode summary, onset histogram), `clock/` (anchor table, chain traces, example), `pilot/`, `eval/` (comparison lock, tuning tables, `final/` and `secondary/` per-event and per-world tables, contrasts, FA exposure, cost matching, diagnostics, replay and reconstruction checks), `figures/` (three vector PDFs with source CSVs), `tests/` (before/after logs and summary, run logs), `commands.md`, `SHA256SUMS`. Raw per-world records are in `artifacts/phase4-20261213/` (git-ignored). Environment: image `isaclab:1.0.0` id `sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`; Python 3.12.16, numpy 1.26.4, scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.7. Tests: CPU 134 -> 152 passed (1 skipped), GPU 2, failure 2.
