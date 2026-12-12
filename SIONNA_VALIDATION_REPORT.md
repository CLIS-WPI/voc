# Sionna / Aerial / NeuralMTI Validation Report

**Status: BLOCKED for the physical-layer stages. No substitute synthetic
evidence is reported as measured evidence.**

## 1. Environment checks

Checked inside the frozen `isaclab:1.0.0` container (GPU 0 only):

| Component | Result |
|---|---|
| PyTorch | present, `2.9.1+cu128` |
| Sionna / Sionna RT | `ModuleNotFoundError: No module named 'sionna'` |
| Mitsuba / Dr.Jit | `ModuleNotFoundError` |
| NVIDIA Aerial ISAC SDK | `ModuleNotFoundError: No module named 'aerial'` / `aerial_sdk` |
| NeuralMTI | `ModuleNotFoundError` |
| NVIDIA raw data | metadata only under `data/raw/nvidia/002` and `008`; no IQ capture |

The container has no network access and the pinned image does not contain these
packages. The existing T02/T17**BLOCKED** acceptance evidence is consistent with
these checks. The repository must not convert this into a “Sionna tested”
claim.

## 2. What was required

1. **Sionna RT:** ray tracing, OFDM sensing, RCS moving targets, multipath,
   LOS/NLOS, delay/Doppler, noise and impairments, conventional clutter
   suppression.
2. **Aerial SDK / measured IQ:** reference pipeline on one labeled and one
   background capture; timestamp, sample-mask and causal-processing checks.
3. **NeuralMTI:** conventional processing first, then a separate ablation only if
   compatibility and timing pass.

None of the three can be completed from the current image and data. Writing a
ray-tracing or measured-IQ result without executing those components would
violate the research-integrity requirements.

## 3. Required external inputs

- A pinned Sionna/Sionna RT environment with Mitsuba/Dr.Jit compatible with the
  CUDA/GPU driver on GPU 0.
- The NVIDIA Aerial ISAC SDK and the complete 16 GB IQ traces, with checksums
  and channel/antenna metadata.
- NeuralMTI weights and the exact preprocessing contract, plus a timing budget.
- A labeled capture and a background capture with sample masks and timestamps.

## 4. Recheck commands

```bash
cd /home/tanglab/Desktop/TheVOC
docker compose run --rm -T --entrypoint bash isac -lc \
  'python -c "import sionna, sionna.rt, mitsuba, drjit; print(sionna.__version__)"'
docker compose run --rm -T --entrypoint bash isac -lc \
  'python -c "import aerial; print(aerial.__version__)"'
docker compose run --rm -T isac verify-data
```

## 5. Claims status

- Analytic single-reflector synthetic radio: implemented and used only as
  `SYNTHETIC`.
- Sionna RT: **not executed**.
- Aerial measured replay: **not executed**.
- NeuralMTI: **not executed**.
- Paired-lab sessions: **not available**.

The manuscript must keep these result classes identifiable and must not describe
the synthetic results as ray-traced or measured.
