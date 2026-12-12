# Next Synthetic Study: Design and Freeze

**Status:** frozen before execution; not run. The original `study-0ba4...`
remains the only confirmatory synthetic result.

## 1. Frozen primary replication

| Item | Prespecified value |
|---|---|
| Study ID | `study-68b55a0ec461da283d6b` |
| Frozen execution commit | `85531e4` |
| Image digest | `sha256:38a54f70545187d99a1d33145aa0e026c3933f0ac25cf44ca1939766dab7be45` |
| Config | `configs/followup_primary.yaml` |
| Test seeds | 10000–11499 (fresh) |
| Worlds | 1,500 |
| Policies | `fused_s2`, `fused_s2_nocomms`, `s0_decusum` |
| Budget | 5% |
| Cue | useful |
| Deadline | 200 ms |
| Primary outcome | paired deadline failure, fused minus no-comms |
| Exclusions | no eligible event; incomplete/invalid run; world-hash mismatch |
| Analysis | world-mean and pooled event-weighted failure; paired cluster bootstrap over whole worlds |

The 1,500-world design is intentionally larger than the approximate 92–122
independent events needed for 80–90% power at the observed discordance. It also
provides enough idle exposure to evaluate the false-alarm bound. The actual
number of eligible events and idle minutes will be reported after execution; the
world count is not substituted for the event count.

The threshold grid and assets were frozen on the original development data. No
confirmatory test seed was used for selection.

## 2. Why this is a replication, not an algorithm win

No Phase-2 candidate improved on the sensing-only baseline in the nine-event
development diagnostic. Freezing an unvalidated candidate as the primary method
would be result-driven. This study therefore tests whether the original primary
comparison replicates at a power-appropriate size, with the same operating
point and the original policy pair. Candidate algorithms remain separate
diagnostics until they have a prespecified development-based selection.

## 3. Prespecified secondary extension (not yet frozen)

A separate staged configuration is reserved for:

- budgets 1%, 2.5%, 5%, 10%, 20%;
- prediction lead −100, 0, 25, 50, 100, 200, 500 ms;
- cue loss 0%, 5%, 15%, 30%;
- communication load 10%, 50%, 95%;
- SNR −20 to 30 dB;
- deadlines 50, 100, 200, 500 ms.

These are one-factor sensitivity sweeps, not a full Cartesian product. They will
be frozen as a separate study ID before execution. The original 200 ms / 5%
operating point remains primary.

## 4. Acceptance and integrity

- Preserve `study-0ba4...` and its evidence.
- Do not reuse test seeds 5000–5029 or new seeds 10000–11499 for tuning.
- If a policy or detector changes, version it and document the change before
  freezing.
- Report all results, including null and negative outcomes.
- Keep SYNTHETIC, ray-traced, measured-replay, and paired-lab evidence distinct.
- The next study must pass `verify` and record its real commit/image before any
  report uses it.

## 5. Execution

Do not run until the Phase-3 physical-layer decisions and Phase-2 candidate
selection are settled. When execution begins:

```bash
cd /home/tanglab/Desktop/TheVOC
docker compose run --rm -T isac evaluate --plan /workspace/configs/followup_primary.yaml --gpus 0
docker compose run --rm -T isac verify --study-id study-68b55a0ec461da283d6b
```
