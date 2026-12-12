# Risk register

| ID | Risk | Likelihood | Impact | Mitigation / status |
|---|---|---|---|---|
| R01 | Synthetic world is a poor proxy for real robot/OTA motion | High | High | Evidence class is SYNTHETIC; OTA replay limited to metadata; claims scoped accordingly; RAY_TRACED/SDK BLOCKED |
| R02 | Traffic forecast leaks future information | Medium | High | Pre-decision causal features; `available_ns <= t`; test T12 guards this |
| R03 | Forecast/identity confusion | Medium | High | Separate onset predictor; probability only; no identity claim |
| R04 | Clock alignment selected by outcome | Low | High | Alignment fitted from markers only; T06; no outcome-based selection |
| R05 | Scheduler double-charges shared acquisitions | Medium | Medium | Charge/sample once per slot; T15 and conservation checks |
| R06 | Token bucket accounting impossible to reconcile | Low | High | Deterministic ledger; T20 hand count; conservation assertion |
| R07 | Early traffic burst harms timely detection | Observed | High | 5% useful-cue world-mean difference -0.087 (CI [-0.217, 0.000]); pooled -0.083 (CI [-0.211, 0.000]); at 2.5% direction reverses (+0.087); no benefit claim; future work: align burst to predicted onset |
| R08 | False-alarm target not certified | High | High | Validation selected A=8; test point estimates are below 1/min for the primary pair but one-sided upper bounds exceed 1/min; reported, not hidden |
| R09 | Pilot worlds reused as test | Low | High | Disjoint seed ranges; test seeds 5000–5029 only after freeze |
| R10 | Code drift after freeze | High | High | Final study `study-0ba4f0ea665f4eb300d1` is frozen from commit `761403c` and records both SHA and image digest; original `study-d7cb97256544f7018e43` remains provisional and its metadata was overwritten by a failed refreeze, not its run artifacts |
| R11 | GPU1 accidentally used | Low | High | `allowed_gpus=[0]`, `CUDA_VISIBLE_DEVICES=0`, physician checks; only GPU0 queried |
| R12 | 16 GB traces or disk exhaustion | Medium | Medium | Metadata-only fetch; storage guard; full traces never implicit |
| R13 | Docker base/model/SDK revision drift | Medium | High | Base image digest pinned; SDK absent and marked BLOCKED; image digest recorded |
| R14 | Host/container environment mismatch | High | Medium | Confirmatory runs only in pinned image; host numbers treated as smoke only |
| R15 | G08 private data unavailable | High | High | T27/T28 BLOCKED; no G08 claim |
| R16 | MDSense reproduction overclaim | Medium | High | Baseline preserved read-only; implementation labelled reimplementation |
