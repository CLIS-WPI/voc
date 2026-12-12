# Paired Statistical Analysis (Section 6)

Primary estimand: pooled event-weighted deadline-failure difference, fused S2
minus communication-disabled fused, useful cue, 5% budget, 200 ms deadline.
The mean paired world difference is secondary.

| Analysis | Both timely | Fused only | No-comms only | Neither | Fused/N | No-comms/N | Pooled failure difference | Exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% useful | 4 | 2 | 0 | 18 | 6/24 | 4/24 | -0.0833 | 0.5 |
| 2.5% useful | 3 | 0 | 2 | 19 | 3/24 | 5/24 | +0.0833 | 0.5 |

- Pooled cluster-bootstrap 95% CI at 5%: `[-0.2105, 0.0000]`; world-mean
  difference `-0.0870` with CI `[-0.2174, 0.0000]`.
- Both intervals include zero. The result is inconclusive in synthetic
  simulation.
- The exact paired test is shown only as a sparse-discordance check; it assumes
  independent pairs. The primary interval uses whole-world cluster resampling.
- Handling of zero-event resamples: resamples without events are dropped from the
  pooled denominator; the count is recorded by the bootstrap implementation.
- Sign: negative favors fused S2. Only timely alarms count; late matched alarms
  are failures.

Sources: `event_pairs.csv`, `event_pairs_2p5pct.csv`, `paired_results.csv`,
`STATISTICAL_POWER_ANALYSIS.md`.
