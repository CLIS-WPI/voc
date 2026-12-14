# Commands and provenance

All project code ran inside Docker. The host was used for editing, Git, Docker orchestration and resource checks.

- Image: `isaclab:1.0.0`, id `sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3`. Python 3.12.16, numpy 1.26.4, scipy 1.15.3.
- Compose project name on every call: `voc-phase5`. Files: `compose.yaml`, `compose.integration.yaml`, `compose.phase5.yaml`. Service `isac`: read-only root, no network, `/workspace` mount; earlier artifact trees mounted read-only at `/hist/*`; locked records mounted read-only at `/locked` for the replay.
- Lock: `lock.json` sha256 `937f49c065d635073dd5afd664be9703f282409c48812e0ea1998fcce22d2da5`; tree hash `e11c6ace1df1808cf7173e4728bb32255d1fc5d39c551a2e84164fd8c60f211d`; lock commit `f692eda5c542576b209df37ce77be276659c7486`; base commit `c90c6b8f4cac75d8b6f695593f29b3ec20b0b813`.
- Raw manifest sha256 `9519e7df99821c4d33f5112bd20648c1ad4047cce59377b010daba47e5e05b19`; 5,922 records; 246,744,826 bytes.

Sequence (each via `make`, which wraps `docker compose -p voc-phase5 ... run --rm -T isac ...`):

1. `make test-p5`, `make test-cpu test-failure test-gpu` (baseline and post-change, logs in `tests/`).
2. `make p5 P5_ARGS="fresh"`, `power`, `count`, `preflight_checks`, `smoke`, `lock` (evidence in `manifests/`, `preflight/`, `power.json`, `lock.json`).
3. Commit and push the lock; then `make p5-run` (requires clean tree and committed lock; `p5 run --workers 56`): one call, 355.6 s, not resumed.
4. `make p5 P5_ARGS="analyse"` (writes the one-use guard), `make p5 P5_ARGS="figures"`.
5. `make p5-verify` (standalone `scripts/p5_independent_verify.py`, imports nothing from `isaclab`) gave `all_ok: true`.
6. Replay from a clean detached worktree of the final commit: `COMPOSE_PROJECT_NAME=voc-phase5 P5_LOCKED=<main>/artifacts P5_LOCK_COMMIT=f692eda... make p5 P5_ARGS="replay --workers 8"`. Replayed 24 units (20 event-bearing, 4 event-free, selected by sha256('replay', seed)). All arms, forecast streams and hashes identical; the locked run was untouched (`replay_check.json`).
7. `make p5 P5_ARGS="checksums"` and `verify_checksums` (`SHA256SUMS`).
8. Git: commit on `study/voc-phase5-cue-control`, push by fast-forward only, remote SHA checked with `git ls-remote`.
