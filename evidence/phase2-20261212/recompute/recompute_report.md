# Independent Docker recomputation from a clean checkout

* Clean checkout: `git clone --branch integration/voc-glrt-docker https://github.com/CLIS-WPI/voc.git` into a separate directory, commit `15c181dce5c83e54921eaac6a8d23b37f6a5260a`, empty `artifacts/` (no raw data carried over).
* Same Compose project `voc-glrt`, image `isaclab:1.0.0` (`sha256:75b5cad6...e7989f3`), run inside Docker only.
* Everything regenerated from the seeds: calibration/freeze, pilot, baselines, 55-cell grid, slices, budget panel, lead-matched ablation, task-driven cells and horizon sweep, boundary lock, held-out worlds, task-driven held-out, reductions, tables, key facts, figures. Wall time about 51 minutes (`stage_timeline.txt`).
* Result: `git diff --stat` against the committed evidence (`git_diff_stat_vs_committed.txt`) shows **no difference in any CSV or JSON result**, including `boundary_lock.json` (lock SHA-256 `8681f2cb...29533`), `boundary_heldout_summary.json`, `key_facts.json` and every table. The only differences:
  * `primary_freeze.json` / `.sha256`: the source SHA and tree hash of the checkout, and a new `"horizon_ms": null` field in each arm record (the arm dataclass gained that field after the freeze; thresholds, model hashes, seeds and config hashes are identical).
  * the seven figure PDFs: identical size, differ in PDF metadata only (creation timestamp).
