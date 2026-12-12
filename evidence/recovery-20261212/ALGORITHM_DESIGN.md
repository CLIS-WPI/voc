# Algorithm Design

**Status:** candidate implementations and development validation only. No
candidate has been run on the confirmatory test seeds and no candidate is
claimed to improve the frozen result.

## 1. Design constraints

- The scheduler may use only information available at decision time: packet
  records with `available_ns <= t`, the calibrated forecast and its age, the
  current detector statistic, and the current token-bucket state.
- Traffic can request acquisitions but can never emit an alarm.
- Every policy uses the same RF score, DE-CuSum detector, threshold, reset and
  refractory settings unless a study explicitly versions them.
- The primary operating point remains 5% budget, 200 ms deadline, useful cue.
- Acquisition cost is used eligible resource elements divided by eligible slots.
- False alarms are normalized by eligible idle minutes and reported with a
  one-sided bound.
- The confirmatory study `study-0ba4...` is unchanged.

## 2. Common decision model

At decision time \(t\), let:

- \(p_t\) be the calibrated forecast from records available at \(t\);
- \(a_t\) be the age of the cue;
- \(W_t\) be the DE-CuSum accumulator;
- \(b_t\) be the token-bucket state;
- \(L\) be the remaining deadline loss for an active or predicted event.

The candidate policies use a posterior event score

\[
\tilde p_t=\sigma\left(\operatorname{logit}(p_t)+\gamma W_t\right),
\qquad \gamma=1,
\]

where the detector contribution is truncated to \([-8,8]\). This is a
decision heuristic, not a calibrated posterior over a hidden Markov model.

### Value of information

For an additional acquisition \(u\), define

\[
\mathrm{VoI}_t(u)=Q_t(\mathrm{wait})-Q_t(\mathrm{sense}\mid u).
\]

The implemented loss model is

\[
Q_t(\mathrm{wait})=\tilde p_t,
\]

\[
Q_t(\mathrm{sense})=c+(1-\tilde p_t)c_{\mathrm{fa}}
+\tilde p_t(1-d),
\]

where \(c\) is the normalized acquisition cost, \(c_{\mathrm{fa}}\) is a false
alarm penalty, and \(d\) is the approximate detection probability of a look.
The policy requests a look only when `VoI > 0` and the cue is usable; a stale
fallback preserves basic sensing when the cue is absent or old. This is a
heuristic loss model; it is not a proof of optimality.

## 3. Candidate policies

| Policy | Decision rule | Intended role |
|---|---|---|
| `bayes_adaptive` | Requests when posterior ≥ 0.55, or detector evidence/staleness is present; uses 250 ms cooldown | Bayesian evidence-based adaptive sensing |
| `voi_scheduling` | Requests when \(Q_{\text{wait}}-Q_{\text{sense}}>0\), posterior ≥ 0.25, or a stale fallback is due | VoI scheduling with explicit cost and false-alarm terms |
| `predictive_reservation` | On a high forecast, reserves a burst 20 slots later; stale fallback | Advance resource reservation |
| `comm_de_cusum` | Communication-triggered DE-CuSum with a 10-slot onset-aligned offset; stale fallback | Communication-assisted DE-CuSum |
| `bayes_voi` | Combined posterior threshold 0.35 and positive VoI; stale fallback | Bayesian + VoI |

All candidates keep the original baselines (`periodic`, `traffic_only`,
`s0_decusum`, `fused_s2`, `fused_s2_nocomms`, `oracle`, `oracle_v2`).

## 4. Development validation

Validation seeds: 2000–2009 (not the confirmatory test seeds 5000–5029). Useful
cue, 5% budget, 200 ms deadline, common assets and detector.

| Policy | Events | Timely | Late | Missed | False alarms | Realized cost |
|---|---:|---:|---:|---:|---:|---:|
| periodic | 9 | 0 | 6 | 3 | 11 | 2.628% |
| traffic_only | 9 | 2 | 3 | 4 | 4 | 1.017% |
| s0_decusum | 9 | 5 | 1 | 3 | 5 | 1.007% |
| fused_s2 | 9 | 3 | 6 | 0 | 5 | 1.017% |
| fused_s2_nocomms | 9 | 5 | 1 | 3 | 5 | 1.007% |
| oracle | 9 | 1 | 3 | 5 | 3 | 0.990% |
| oracle_v2 | 9 | 3 | 6 | 0 | 3 | 1.052% |
| bayes_adaptive | 9 | 3 | 6 | 0 | 5 | 1.017% |
| voi_scheduling | 9 | 5 | 1 | 3 | 5 | 1.007% |
| predictive_reservation | 9 | 5 | 1 | 3 | 5 | 1.007% |
| comm_de_cusum | 9 | 1 | 5 | 3 | 5 | 1.017% |
| bayes_voi | 9 | 5 | 1 | 3 | 5 | 1.007% |

Source: `artifacts/audit/study-0ba4f0ea665f4eb300d1/algorithms/candidate_summary.csv`.

Only nine validation events are available. The table is diagnostic: it cannot
establish a candidate effect. The Bayesian and VoI candidates either tie the
sensing-only baseline or underperform it at this small sample; none justifies a
confirmatory claim or tuning against test seeds.

## 5. Required before a follow-up study

1. Freeze the candidate and its exact parameters before touching fresh seeds.
2. Select thresholds only on development data; retain validation results,
   including negative and tied outcomes.
3. Size the study for the paired effect and false-alarm bound; 24 test events
   were insufficient.
4. Preserve the original `study-0ba...` as a separate result.
5. Version any detector or policy change; do not relabel the old study.
6. Report realized cost with its denominator and false-alarm upper bounds.
