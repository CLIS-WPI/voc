# Phase 5 Handoff

**Branch:** `study/voc-phase5-cue-control` (not merged to main). **Lock commit:** `f692eda5c542576b209df37ce77be276659c7486`.

## Verdict

The one locked evaluation (3,442 event-bearing recipient worlds, one event per world) found that the fixed H266 cue policy fed its own world's forecasts beat both the uniform sensing-only baseline (V = +3.54 pp, 95% interval [1.81, 5.27], Holm p = 6.8e-05) and the same policy fed an independent donor world's forecasts (V = +4.59 pp, [2.69, 6.49], Holm p = 5.1e-06). Cost match, marginal balance, false-alarm bound and integrity checks all passed. The independent recount and a 24-unit clean-checkout replay agreed exactly. Conclusion row: "B beats A and C", meaning evidence of useful cue alignment and a net practical gain in this simulated setting.

## What this does and does not show

- It shows that, in the corrected Phase 4 generator at one operating point, correctly paired cues reduce late-or-missed events by about 3.5 pp over uniform sensing at equal cost, and that the gain disappears (and slightly reverses, -1.05 pp, not significant) when the cues come from another world.
- It does not show anything about real traffic or real physical motion. The cue-to-motion lead is specified by the generator. Even with the cue, 47.8% of primary events fail.

## Decision requested (one)

**Proceed with a narrowly scoped simulation paper** that reports this controlled experiment, with the claim limited to "in this simulator, at this operating point, correctly paired cues give a net gain over uniform sensing and over a matched sham", and with the limitations in `RESULTS.md` stated in full.

The alternative, pausing simulator development to identify the minimum synchronized traffic and physical-motion measurements needed to validate the lead structure, is not recommended now because every pre-registered gate passed. Real measurements are a separate decision for a later stage and are not taken up here.

## Where things are

- `evidence/phase5-20261213/`: `protocol.md`, `lock.json`, `results/` (tables, `summary.json`, `independent_verification.json`), `figures/` (two figures with source tables), `RESULTS.md`, `commands.md`, `deviations.md`, `replay_check.json`, `SHA256SUMS`.
- Raw per-world records (246.7 MB) are in `artifacts/phase5-20261213/eval/records` (git-ignored; hashes in `results/raw_manifest.json`).
- On hold, not run: the historical 1,500-world confirmation and earlier reserved studies. Phase 6 has not been started.
