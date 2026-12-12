# The Value of Communication Side Information in Adaptive ISAC

Implementation of `ISAC_Implementation_Spec.md` for the synthetic, offline,
GPU0-only branch of the study.  The package is `src/isaclab`; every experimental
number is produced by the code in this repository.

## Environment

- Python image: CUDA 13.0 devel base pinned by digest, Python 3.12, frozen
  `locks/requirements.txt`.
- Host: Python 3.10 for inspection only; run experiments in the container.
- GPU0 only (`GPU-96b18ccc-7894-5e31-0ad6-a74b5b79ac28`).  GPU1 is never
  queried or allocated by this repository.
- Default execution is offline (`HF_HUB_OFFLINE=1`); only `fetch` is networked.

## Quick start

```bash
make build
make doctor
make audit-sources
make fetch SOURCE=nvidia RUNS=002,008
make verify-data
make test-cpu
make smoke
make pilot PLAN=configs/pilot.yaml GPU=0
make freeze PLAN=configs/confirmatory.yaml
make evaluate PLAN=configs/confirmatory.yaml GPUS=0
make report STUDY_ID=<study-id>
make verify STUDY_ID=<study-id>
make accept
```

Host-only smoke (inspection, not confirmatory evidence):

```bash
PYTHONPATH=src python3 -m isaclab.cli --root . smoke --gpu 0
PYTHONPATH=src python3 -m pytest -q tests/test_unit.py tests/test_acceptance.py
```

## Layout

- `src/isaclab/` — ingestion, world/traffic/radio models, scheduler, policies,
  detector, engine, statistics, belief DP, studies, reporting, replay, acceptance.
- `configs/` — pilot and confirmatory plans; both are frozen only after review.
- `docker/`, `compose.yaml`, `Makefile` — required external interface.
- `locks/` — source audit, host package inventory, image digest.
- `artifacts/` — immutable run directories, figures, acceptance evidence.
- `tests/` — unit/property/integration/GPU/failure/replay/regression tests.
- `vendor/` — baseline pointer (MDSense is preserved read-only at commit
  `003e177` at `/home/tanglab/Desktop/ISAC-ICC/mdsense`; it is not copied or
  modified because it is 4.4 GB).

## Evidence policy

Only runs whose manifests, checksums, frozen plan and code/environment digests
are present count.  Unavailable branches (Sionna RT, Aerial ISAC SDK,
NeuralMTI, G08 private paired data) are reported as `BLOCKED`, never imputed.
`ISAC_Acceptance_Tracker.csv` is updated with `accept --write-tracker`; it is
not edited by hand.
