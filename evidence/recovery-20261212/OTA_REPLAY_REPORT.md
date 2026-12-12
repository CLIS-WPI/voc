# OTA / Measured Replay Report

## Status: BLOCKED

- NVIDIA runs 002 and 008 have metadata/targets but no full IQ trace under
  `data/raw/nvidia/`.
- The Aerial ISAC SDK is installed in the physical-layer image and imports, but
  the authorized full captures are absent.
- No reference replay, background exposure, measured detection, or OTA resource
  claim is made.

Commands attempted/available:

```bash
docker compose -f compose.phy.yaml run --rm phy python -c "import aerial_isac.sensing, aerial_isac.pipeline; print('imports ok')"
docker compose run --rm -T isac verify-data
```

The metadata-only data cannot pass replay. This branch remains blocked.
