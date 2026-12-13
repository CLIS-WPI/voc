# TASK_DRIVEN generator trace (read-only; `events.generate_world`, no generator change except an off-by-default option)

Random streams (keyed by seed): `task`, `commands`, `network`, `traffic`, opportunities, motion noise.

| quantity | draw | observable on the wire? |
|---|---|---|
| task start | latent start on a 0.1 s lattice anchored at `warm + 0.8 s`; rate 0.30 x dt x 2 per lattice step; after an event `tcur += duration + 1.2 + Exp(1.2)` s (the lattice phase is reset after each event) | no. **Clock shortcut, measured:** because the per-step draw probability is 6e-4, most worlds draw no task and then receive a fixed start at 3.0 s (`elif not starts_idx`); 137 of 175 held-out events (78%) have an onset in 3.0-3.5 s, median 3117 ms (`baseline/clock_audit_generator.json`). Absolute time predicts most events |
| external motion | Bernoulli 0.15 per event | no cue is emitted for it (`command_ref` is None) |
| command issue | `issue = start - U(100, 260) ms` | the issue time is **not** on the wire; the active-rate (60 Hz) burst starts at the issue time, so the burst start carries it indirectly |
| cancel / command-without-motion | 0.10 / 0.10 | traffic is emitted anyway; packet content does not reveal the command type |
| network delay | Gamma(2, 20/2 ms) | shifts the command arrival, hence the burst END (`available + 150 ms`); not the burst start |
| onset | start + actuation 15 ms + motion lag 35 ms + onset-detection time (speed >= 0.1 m/s sustained 100 ms) | no |
| packet availability | `observed + 10 ms + Exp(jitter/2)`; feature-ready later by `added_delay_ms` | availability mask is applied by `window_features` |
| false cues | rate 0.02 Hz bursts of 3-9 packets | yes, they are cues |

Consequences for Gate P: the only timing information on the wire is the burst START relative to the physical onset (the interval
`onset - issue` = U(100,260) + 50 ms + onset detection, spread of about 160 ms plus detection jitter). The latent interval
U(100,260) is not observable. Packet counts, sizes, directions, interarrival times and burst-end structure are generated from the same
Poisson process for every command, so detailed traffic is expected to add nothing beyond the cue age. This is an expectation and is
tested against the locked baselines, not assumed. The clock shortcut (lattice phase, the fixed 3.0 s fallback event) is handled by
the `phase*` diagnostics and the randomised-lattice cohort (`robot.task_lattice_shift_ms="random"`: a per-world offset in [0,100) ms added
to the first lattice start; durations and order are unchanged). A gain that depends on the 100 ms grid would be flagged as a simulator artefact.
