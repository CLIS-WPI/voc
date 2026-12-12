# Detector Mask Calibration (Section 6 continuation)

Development seeds 2000–2009, communication-disabled fused scheduler. Only
detector updates with a finite score are included.

| Samples | Updates | Mean z | SD z | 5th pct | 95th pct | Median max gap |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 55 | 0.0100 | 0.0888 | −0.1039 | 0.1548 | 30 ms |
| 5 | 181 | 0.0044 | 0.0905 | −0.1140 | 0.1023 | 24 ms |
| 6 | 339 | 0.0021 | 0.0713 | −0.1038 | 0.1110 | 24 ms |
| 7 | 438 | 0.0016 | 0.0764 | −0.1093 | 0.1042 | 18 ms |
| 8 | 224 | 0.0022 | 0.0579 | −0.0807 | 0.0980 | 12 ms |

The global density model is not conditional on sample count or gap. The table
shows the realized observation masks are not exchangeable: sparse windows have
larger score spread. This is a calibration gap, not a claim that the current
detector is calibrated. The next frozen study must either use a mask-aware
density model or report the conditional calibration as a limitation. Source:
`detector_mask_calibration.csv`, `detector_mask_summary.json`.
