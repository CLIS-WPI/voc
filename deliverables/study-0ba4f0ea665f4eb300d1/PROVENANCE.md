# Provenance

- Frozen execution commit: `761403c9bb841082c561c38d84f72b5aa9ae78c1`
- Reporting revision: `f6dc89d`
- Final package revision: current `HEAD` at packaging time
- Docker image: `sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617`
- Study: `study-0ba4f0ea665f4eb300d1`
- Evidence class: SYNTHETIC

## Artifact revisions

| Artifact | Produced by |
|---|---|
| `frozen_study/frozen_plan.json`, `freeze_manifest.json`, `split_manifest.json` | `761403c9bb841082c561c38d84f72b5aa9ae78c1` |
| 1,080 run manifests, metrics, status and parquet records | `761403c9bb841082c561c38d84f72b5aa9ae78c1` |
| `frozen_study/claim_index.csv`, `report_manifest.json`, figures | `761403c9bb841082c561c38d84f72b5aa9ae78c1` |
| Acceptance tracker and acceptance JSON | `761403c9bb841082c561c38d84f72b5aa9ae78c1` regenerated; committed at `95d5e61` |
| `AUDIT_REPORT.md`, tables, result map, this package | `f6dc89d` reporting revision |

## Build and verify commands

```bash
cd /home/tanglab/Desktop/TheVOC
make build
docker compose run --rm -T isac freeze --plan /workspace/configs/confirmatory.yaml
docker compose run --rm -T isac evaluate --plan /workspace/configs/confirmatory.yaml --gpus 0
docker compose run --rm -T isac verify --study-id study-0ba4f0ea665f4eb300d1
docker compose run --rm -T isac report --study-id study-0ba4f0ea665f4eb300d1
```

## Replay commands

```bash
docker compose run --rm -T isac reproduce --run-id synthetic-useful-fused_s2-s5000-r500-943b14eed784
docker compose run --rm -T isac resume --run-id synthetic-useful-fused_s2-s5000-r500-943b14eed784
```

## Provisional metadata overwrite

`study-d7cb97256544f7018e43` is the provisional original study. An attempted
refreeze before the container could see `.git` reused its study ID and rewrote
its study metadata and assets. Its run artifacts were not changed. Use
`study-0ba4f0ea665f4eb300d1` for final evidence; retain `study-d7...` only as provisional history.
