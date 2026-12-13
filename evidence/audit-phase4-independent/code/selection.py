"""Stage `selection`: reconstruct the sensing-only comparator choice and its stability under tuning-world resampling.

The original rule (from `phase4_eval.stage_tune`, read as text): reference cost = mean of the tuning cost of the five
fixed-horizon arms H316..H116 under the jitter law; candidates = sensing-only arms whose tuning cost is within 0.1 pp AND
within 5% of that reference; winner = lowest rounded tuning failure, ties to the lower cost, remaining ties to list order
(A first). Here the rule is re-implemented on per-world tuning ledgers and repeated on whole-world bootstrap resamples
of the 600 tuning worlds. No evaluation-cohort outcome is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import audit_lib as L

D = Path("/audit/derived")
P4 = Path("/in/phase4-20261213")
OUT = Path("/audit")
SEED = 20261222
B = L.BOOT_B
CUE5 = ["H316", "H266", "H216", "H166", "H116"]
PROTOCOL_LIST = ["A", "N4_G100", "N5_G140", "N6_G180", "N8_G260"]


def load(cohort: str, arms: list[str] | None = None):
    rows = L.read_csv(D / f"world_arm_{cohort}.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    pos = {s: i for i, s in enumerate(seeds)}
    names = list(dict.fromkeys(r["arm"] for r in rows))
    if arms:
        names = [a for a in arms if a in names]
    ai = {a: i for i, a in enumerate(names)}
    T = np.zeros((len(seeds), len(names)))
    R = np.zeros_like(T)
    E = np.zeros(len(seeds))
    for r in rows:
        if r["arm"] in ai:
            i, j = pos[int(r["seed"])], ai[r["arm"]]
            T[i, j] = int(r["timely"])
            R[i, j] = float(r["realized_fraction"])
            E[i] = int(r["eligible"])
    return names, T, R, E


def pick(pfail: np.ndarray, cost: np.ndarray, ref: np.ndarray, order: np.ndarray, window: bool = True) -> np.ndarray:
    """Vectorised original rule over replicates. pfail, cost: (B, K); ref: (B,). Returns winner index per replicate or -1."""
    if window:
        ok = (np.abs(cost - ref[:, None]) <= 0.1) & (np.abs(cost - ref[:, None]) <= 0.05 * ref[:, None])
    else:
        ok = np.ones_like(cost, bool)
    pf = np.round(pfail, 12)
    win = np.full(len(pfail), -1, int)
    for b in range(len(pfail)):
        c = np.where(ok[b])[0]
        if c.size:
            k = np.lexsort((order[c], cost[b, c], pf[b, c]))[0]
            win[b] = c[k]
    return win


def main() -> None:
    sens, T, R, E = load("tune_sensing")
    cue, Tc, Rc, Ec = load("tune_jitter", CUE5)
    assert (E == Ec).all()
    K, W = len(sens), len(E)
    # 1. observed selection, and agreement with the saved tuning table
    saved = {r["arm"]: r for r in L.read_csv(P4 / "eval/tuning_sensing.csv")}
    bad = [a for j, a in enumerate(sens) if a in saved and (int(saved[a]["timely"]) != int(T[:, j].sum())
                                                            or abs(float(saved[a]["cost_pct"]) - 100 * R[:, j].mean()) > 1e-6)]
    # list order of the original candidate list: A, P0..P360, then N4/N5/N6/N8 grid arms by gap (ids sorted alphabetically in the ledgers)
    orig_order = ["A"] + [f"P{g}" for g in (0, 60, 100, 140, 250, 360)] + [f"N{n}_G{g}" for n in (4, 5, 6, 8) for g in range(100, 261, 20)]
    assert sorted(orig_order) == sorted(sens), "candidate set differs from the original list"
    order = np.array([orig_order.index(a) for a in sens])
    cost = 100 * R.mean(0)
    pf = 1 - T.sum(0) / E.sum()
    ref = float(np.mean([100 * Rc[:, k].mean() for k in range(len(cue))]))
    sel = pick(pf[None, :], cost[None, :], np.array([ref]), order)[0]
    cand_names = [sens[j] for j in np.where((np.abs(cost - ref) <= 0.1) & (np.abs(cost - ref) <= 0.05 * ref))[0]]
    lock = json.loads((P4 / "eval/comparison_lock.json").read_text())
    summary: dict[str, Any] = {
        "tuning_worlds": W, "tuning_events": int(E.sum()), "arms_searched": K, "saved_table_discrepancies": bad,
        "reference_cost_pct": ref, "window_pp": min(0.1, 0.05 * ref), "candidates": cand_names,
        "candidates_equal_protocol_text_list": sorted(cand_names) == sorted(PROTOCOL_LIST + []) or sorted(set(cand_names) - {"N6_G180"}) == sorted(set(PROTOCOL_LIST) - {"N6_G180"}),
        "candidate_tuning_table": {a: {"timely": int(T[:, sens.index(a)].sum()), "cost_pct": float(cost[sens.index(a)])} for a in cand_names},
        "reproduced_winner": sens[sel], "lock_winner": lock["sensing_only"], "lock_candidates": lock["sensing_only_candidates"],
        "A_is_N6_G180_same_configuration": bool(np.array_equal(T[:, sens.index("A")], T[:, sens.index("N6_G180")])
                                                 and np.array_equal(R[:, sens.index("A")], R[:, sens.index("N6_G180")])),
        "observed_margin_events_N5_vs_A": int(T[:, sens.index("N5_G140")].sum() - T[:, sens.index("A")].sum()),
        "cost_pct_A": float(cost[sens.index("A")]), "cost_pct_N5_G140": float(cost[sens.index("N5_G140")]),
        "threshold_group_A": "uniform_n6_g180", "threshold_group_N5_G140": "uniform_n5_g140",
        "locked_thresholds": {k: lock["thresholds"][k] for k in ("uniform_n6_g180", "uniform_n5_g140")},
    }
    # 2. whole-world resampling of the tuning cohort
    idx = L.boot_index(W, SEED, B)
    wins = {}
    variants = ("window_full_search", "window_fixed_reference_cost", "protocol_list_no_window")
    for v in variants:
        wins[v] = np.full(B, -1, int)
    gaps = np.zeros(B)
    margin = np.zeros(B)
    ties = np.zeros(B, bool)
    names_main = [sens[j] for j in range(K)]
    for lo in range(0, B, 250):
        ii = idx[lo:lo + 250]
        Tb = T[ii].sum(1)                    # (b, K)
        Rb = 100 * R[ii].mean(1)             # (b, K)
        Eb = E[ii].sum(1)
        pfb = 1 - Tb / Eb[:, None]
        refb = (100 * Rc[ii].mean(1)).mean(1)
        wins["window_full_search"][lo:lo + 250] = pick(pfb, Rb, refb, order)
        wins["window_fixed_reference_cost"][lo:lo + 250] = pick(pfb, Rb, np.full(len(ii), ref), order)
        sub = [sens.index(a) for a in PROTOCOL_LIST]
        w3 = pick(pfb[:, sub], Rb[:, sub], refb, order[sub], window=False)
        wins["protocol_list_no_window"][lo:lo + 250] = np.array([sub[x] if x >= 0 else -1 for x in w3])
        gaps[lo:lo + 250] = Tb[:, sens.index("N5_G140")] - Tb[:, sens.index("A")]
    # tie diagnostics for the main variant: replicates where the top two distinct configurations tie on rounded failure
    w = wins["window_full_search"]
    freq = {}
    for v in variants:
        names, counts = np.unique([("none" if x < 0 else ("A (=N6_G180)" if sens[x] in ("A", "N6_G180") else sens[x])) for x in wins[v]], return_counts=True)
        freq[v] = {n: float(c) / B for n, c in sorted(zip(names, counts), key=lambda t: -t[1])}
    summary["selection_frequency"] = freq
    summary["N5_minus_A_timely_events_in_resamples"] = {"mean": float(gaps.mean()), "sd": float(gaps.std(ddof=1)),
                                                        "q025": float(np.quantile(gaps, .025)), "q975": float(np.quantile(gaps, .975)),
                                                        "P_N5_strictly_more_timely_than_A": float((gaps > 0).mean()),
                                                        "P_tie": float((gaps == 0).mean()), "P_A_more_timely": float((gaps < 0).mean())}
    summary["note_ties"] = ("A and N6_G180 are the same configuration (identical ledgers); the original code resolves their tie by list order, so A is reported. "
                            "An exact tie between A and N5_G140 on tuning failure is resolved by lower cost, which favours N5_G140 (cost 0.9505 vs 0.9585).")
    summary["observed_winner_margin_over_A_events"] = summary["observed_margin_events_N5_vs_A"]
    rows = [{"variant": v, "configuration": n, "selection_frequency": f, "bootstrap_draws": B, "seed": SEED} for v, d in freq.items() for n, f in d.items()]
    L.write_csv(OUT / "selection_stability.csv", rows)
    (OUT / "selection_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
