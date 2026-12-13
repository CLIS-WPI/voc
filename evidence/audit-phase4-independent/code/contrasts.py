"""Stage `contrasts`: paired contrasts, original-test reproduction, decomposition identity, cross-cohort differences.

Inputs: derived per-event tables written by `extract.py` (independent rescoring of the raw ledgers).
Outputs: paired_contrasts.csv, baseline_decomposition.csv, cross_cohort.csv, reconciliation.csv.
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
ORIG_SEED = 20261216            # seed of the original package's bootstrap (reproduced only for reconciliation)
AUDIT_SEED_FINAL = 20261217
AUDIT_SEED_SEC = 20261218
AUDIT_SEED_TUNE = 20261219
AUDIT_SEED_SIGN = 20261220
AUDIT_SEED_CROSS = 20261221


def load_table(cohort: str) -> L.EventTable:
    ws = L.read_csv(D / f"world_{cohort}.csv")
    seeds = [int(r["seed"]) for r in ws]
    pos = {s: i for i, s in enumerate(seeds)}
    ev = L.read_csv(D / f"event_{cohort}.csv")
    arms = [c for c in ev[0] if c not in ("seed", "event", "onset_ms")]
    w = np.array([pos[int(r["seed"])] for r in ev], int)
    e = np.array([int(r["event"]) for r in ev], int)
    on = np.array([float(r["onset_ms"]) for r in ev], float)
    fail = {a: np.array([r[a] != "timely" for r in ev], bool) for a in arms}
    return L.EventTable(w, e, on, fail, len(seeds), seeds)


def load_original(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    return {(r["comparator"], r["candidate"], r["estimate"]): r for r in L.read_csv(path)}


FINAL_CONTRASTS = [
    # (id, family, status, comparator, candidate, question, label)
    ("F1", "F0", "original-locked primary", "H116", "AGE266", "Q1", "AGE266 vs distribution-tuned fixed H116"),
    ("F2", "F0", "original-locked second", "N5_G140", "AGE266", "Q2", "AGE266 vs locked sensing-only N5_G140"),
    ("E1a", "E1", "exploratory", "A", "AGE266", "Q3", "AGE266 vs sensing-only A"),
    ("E1b", "E1", "exploratory", "A", "H116", "Q3", "fixed cue H116 vs sensing-only A"),
    ("E1c", "E1", "exploratory", "N5_G140", "H116", "Q2", "fixed cue H116 vs locked N5_G140"),
    ("E1d", "E1", "exploratory", "N5_G140", "A", "Q3/Q4", "baseline gap: A vs N5_G140"),
    ("E1e", "E1", "exploratory", "AGESH266", "AGE266", "Q1", "observed residence vs shuffled residence"),
    ("E1f", "E1", "exploratory", "H266", "AGE266", "Q1", "same nominal horizon with and without correction"),
    ("X1", "X", "descriptive extra", "A", "H316", "Q3", "historical comparison: H316 vs A"),
    ("X2", "X", "descriptive extra", "H316", "AGE266", "Q1", "AGE266 vs unchanged H316"),
    ("X3", "X", "descriptive extra", "N5_G140", "H316", "Q2", "H316 vs N5_G140"),
    ("X4", "X", "descriptive extra", "H116", "H266", "Q1", "H266 vs H116 (fixed horizon search)"),
]


def sec_contrasts(bf: str) -> list[tuple]:
    out = [("S1", "E2", "exploratory", bf, "AGE266", "Q1", f"AGE266 vs tuned fixed {bf}"),
           ("S2", "E2", "exploratory", "N5_G140", "AGE266", "Q2", "AGE266 vs locked N5_G140"),
           ("S3", "E2", "exploratory", "A", "AGE266", "Q3", "AGE266 vs sensing-only A"),
           ("S4", "E2", "exploratory", "A", bf, "Q3", f"tuned fixed {bf} vs A"),
           ("S5", "E2", "exploratory", "N5_G140", bf, "Q2", f"tuned fixed {bf} vs N5_G140"),
           ("S6", "E2", "exploratory", "N5_G140", "A", "Q3/Q4", "baseline gap: A vs N5_G140"),
           ("S7", "E2", "exploratory", "AGESH266", "AGE266", "Q1", "observed residence vs shuffled residence"),
           ("X1", "X", "descriptive extra", "A", "H316", "Q3", "H316 vs A"),
           ("X2", "X", "descriptive extra", "H316", "AGE266", "Q1", "AGE266 vs unchanged H316")]
    return out


def run_cohort(tag: str, tab: L.EventTable, contrasts: list[tuple], seed: int, orig: dict | None, inputs: str, law: str,
               rows: list[dict], recon: list[dict], holm_fams: dict[str, list[str]]) -> dict[str, dict]:
    idx = L.boot_index(tab.W, seed)
    idx_orig = L.boot_index(tab.W, ORIG_SEED)
    first, hmask = tab.first_event_mask(), tab.hash_event_mask()
    res: dict[str, dict] = {}
    for cid, fam, status, comp, cand, q, label in contrasts:
        if comp not in tab.fail or cand not in tab.fail or comp == cand:
            rows.append({"cohort": tag, "law": law, "family": fam, "status": status, "contrast_id": cid, "question": q, "label": label,
                         "comparator": comp, "candidate": cand, "weighting": "n/a", "note": "arm absent in this cohort; not imputed", "inputs": inputs})
            continue
        for weighting, mode, mask in (("event-weighted", "event", None), ("world-weighted", "world", None),
                                      ("one event per world (earliest)", "event", first)):
            r = L.paired(tab, comp, cand, idx, mode, mask)
            row = {"cohort": tag, "law": law, "family": fam, "status": status, "contrast_id": cid, "question": q, "label": label,
                   "comparator": comp, "candidate": cand, "boot_seed": seed, "inputs": inputs, **r, "weighting": weighting}
            if weighting == "event-weighted":
                row["p_mcnemar_exact"] = L.mcnemar_exact(r["wins"], r["losses"])
                row["p_signflip_world"] = L.signflip_p(tab, comp, cand, AUDIT_SEED_SIGN)
                res[cid] = row
            rows.append(row)
        # reproduction of the original package (original seed, original draws, original weighting names)
        if orig is not None:
            for weighting, mode, mask in (("event-weighted", "event", None), ("world-weighted", "world", None),
                                          ("strict one event per world", "event", hmask)):
                r = L.paired(tab, comp, cand, idx_orig, mode, mask)
                o = orig.get((comp, cand, weighting))
                if o is None:
                    continue
                recon.append({"cohort": tag, "law": law, "comparator": comp, "candidate": cand, "weighting": weighting,
                              "audit_V_pp": r["V_pp"], "orig_V_pp": float(o["V_pp"]), "audit_ci_low": r["ci95_low"], "orig_ci_low": float(o["ci95_low"]),
                              "audit_ci_high": r["ci95_high"], "orig_ci_high": float(o["ci95_high"]),
                              "audit_p_orig_style": r["p_orig_style"], "orig_p": float(o["p_two_sided"]),
                              "audit_wins": r["wins"], "orig_wins": int(float(o["wins"])), "audit_losses": r["losses"], "orig_losses": int(float(o["losses"])),
                              "all_match": bool(abs(r["V_pp"] - float(o["V_pp"])) < 1e-6 and abs(r["ci95_low"] - float(o["ci95_low"])) < 1e-6
                                                and abs(r["ci95_high"] - float(o["ci95_high"])) < 1e-6 and abs(r["p_orig_style"] - float(o["p_two_sided"])) < 1e-9
                                                and r["wins"] == int(float(o["wins"])) and r["losses"] == int(float(o["losses"])))})
    # Holm within declared families (event-weighted, original-style p and centered p)
    for fam, ids in holm_fams.items():
        have = [c for c in ids if c in res]
        if not have:
            continue
        hp = L.holm({c: res[c]["p_orig_style"] for c in have})
        hc = L.holm({c: res[c]["p_centered_boot"] for c in have})
        hs = L.holm({c: res[c]["p_signflip_world"] for c in have})
        for r in rows:
            if r["cohort"] == tag and r.get("contrast_id") in have and r.get("weighting") == "event-weighted":
                r[f"holm_{fam}_p_orig_style"], r[f"holm_{fam}_p_centered"], r[f"holm_{fam}_p_signflip"] = hp[r["contrast_id"]], hc[r["contrast_id"]], hs[r["contrast_id"]]
                r["holm_families"] = (r.get("holm_families") or "") + f"{fam}(m={len(have)}) "
    return res


def decomposition(tag: str, law: str, tab: L.EventTable, cands: list[str], seed: int, rows: list[dict]) -> None:
    idx = L.boot_index(tab.W, seed)
    N = len(tab.w)
    for cand in cands:
        if cand not in tab.fail or "N5_G140" not in tab.fail or "A" not in tab.fail:
            continue
        pairs = [("N5_G140", cand), ("A", cand), ("N5_G140", "A")]
        B = L.joint_boot(tab, pairs, idx)
        f = {a: int(tab.fail[a].sum()) for a in ("N5_G140", "A", cand)}
        est = [100.0 * (f["N5_G140"] - f[cand]) / N, 100.0 * (f["A"] - f[cand]) / N, 100.0 * (f["N5_G140"] - f["A"]) / N]
        assert abs(est[0] - (est[1] + est[2])) < 1e-9, "decomposition identity violated"
        assert np.allclose(B[:, 0], B[:, 1] + B[:, 2], equal_nan=True), "decomposition identity violated in bootstrap"
        lo, hi = zip(*[L.ci(B[:, k]) for k in range(3)])
        with np.errstate(divide="ignore", invalid="ignore"):
            share = B[:, 2] / B[:, 0]
        ok = np.isfinite(share) & (np.abs(B[:, 0]) > 1.0)
        rows.append({"cohort": tag, "law": law, "candidate": cand, "events": N, "fail_N5_G140": f["N5_G140"], "fail_A": f["A"], f"fail_candidate": f[cand],
                     "net_N5_vs_cand": f["N5_G140"] - f[cand], "net_A_vs_cand": f["A"] - f[cand], "net_baseline_gap": f["N5_G140"] - f["A"],
                     "V_N5_vs_cand_pp": est[0], "V_A_vs_cand_pp": est[1], "V_baseline_gap_pp": est[2],
                     "ci_N5_vs_cand": [lo[0], hi[0]], "ci_A_vs_cand": [lo[1], hi[1]], "ci_baseline_gap": [lo[2], hi[2]],
                     "gap_share_of_total_point": est[2] / est[0] if est[0] else np.nan,
                     "gap_share_boot_median_when_total_gt_1pp": float(np.median(share[ok])) if ok.any() else np.nan,
                     "identity_check": "V(N5,cand) = V(A,cand) + V(N5,A): max abs error over draws %.2e" % float(np.nanmax(np.abs(B[:, 0] - B[:, 1] - B[:, 2]))),
                     "boot_seed": seed})


def cross_cohort(tabs: dict[str, L.EventTable], bfs: dict[str, str], rows: list[dict]) -> None:
    """Independent resampling of two world sets (no pairing between cohorts)."""
    quant = {"baseline_gap V(N5_G140, A)": ("N5_G140", "A"), "V(A, AGE266)": ("A", "AGE266"), "V(N5_G140, AGE266)": ("N5_G140", "AGE266")}
    F = tabs["final"]
    idxF = L.boot_index(F.W, AUDIT_SEED_CROSS)
    for law in ("sec_zero", "sec_const100", "sec_two_state"):
        S = tabs[law]
        idxS = L.boot_index(S.W, AUDIT_SEED_CROSS + 1)
        for name, pair in quant.items():
            bf_, bs_ = L.joint_boot(F, [pair], idxF)[:, 0], L.joint_boot(S, [pair], idxS)[:, 0]
            _add_cross(rows, name, "final (jitter)", law, F, S, pair, bf_, bs_)
        bfS = bfs[law[4:]]
        pair_f, pair_s = ("H116", "AGE266"), (bfS, "AGE266")
        _add_cross(rows, "V(tuned fixed, AGE266)", "final (jitter)", law, F, S, (pair_f, pair_s), L.joint_boot(F, [pair_f], idxF)[:, 0],
                   L.joint_boot(S, [pair_s], idxS)[:, 0])
    # sensing-only gap on the tuning worlds (the cohort the comparator was selected on) vs the two evaluation cohorts
    T = tabs["tune_sensing"]
    idxT = L.boot_index(T.W, AUDIT_SEED_CROSS + 2)
    bt = L.joint_boot(T, [("N5_G140", "A")], idxT)[:, 0]
    for other, tab_o, seed_o in (("final", F, AUDIT_SEED_CROSS), ("sec_zero", tabs["sec_zero"], AUDIT_SEED_CROSS + 1)):
        idxO = L.boot_index(tab_o.W, seed_o)
        bo = L.joint_boot(tab_o, [("N5_G140", "A")], idxO)[:, 0]
        est_t = 100.0 * (T.fail["N5_G140"].sum() - T.fail["A"].sum()) / len(T.w)
        est_o = 100.0 * (tab_o.fail["N5_G140"].sum() - tab_o.fail["A"].sum()) / len(tab_o.w)
        d = bo - bt
        lo, hi = L.ci(d)
        rows.append({"quantity": "baseline_gap V(N5_G140, A)", "cohort_a": "tuning (selection cohort)", "cohort_b": other, "estimate_a_pp": est_t, "estimate_b_pp": est_o,
                     "difference_b_minus_a_pp": est_o - est_t, "ci95_low": lo, "ci95_high": hi,
                     "p_orig_style": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "resampling": "independent world resamples",
                     "note": "the tuning gap is selection-conditioned: N5_G140 was chosen because it did best there"})


def _add_cross(rows, name, ca, cb, F, S, pair, bf_, bs_) -> None:
    def est(tab, p):
        return 100.0 * (tab.fail[p[0]].sum() - tab.fail[p[1]].sum()) / len(tab.w)
    if isinstance(pair[0], tuple):
        pf, ps = pair
    else:
        pf = ps = pair
    ea, eb = est(F, pf), est(S, ps)
    d = bs_ - bf_
    lo, hi = L.ci(d)
    rows.append({"quantity": name, "cohort_a": ca, "cohort_b": cb, "estimate_a_pp": ea, "estimate_b_pp": eb, "difference_b_minus_a_pp": eb - ea,
                 "ci95_low": lo, "ci95_high": hi, "p_orig_style": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                 "resampling": "independent world resamples (cohorts have different worlds)", "note": f"a: {pf}; b: {ps}"})


def law_effects(tabs: dict[str, L.EventTable], bfs: dict[str, str], rows: list[dict]) -> None:
    """Paired delay-law contrasts on the shared secondary worlds."""
    laws = ("zero", "const100", "two_state")
    base = tabs["sec_zero"]
    fail = {}
    for law in laws:
        t = tabs[f"sec_{law}"]
        assert (t.w == base.w).all() and (t.e == base.e).all()
        for a in ("AGE266", "AGESH266", "H316", bfs[law]):
            fail[f"{a}@{law}"] = t.fail[a]
    comb = L.EventTable(base.w, base.e, base.onset_ms, fail, base.W, base.seeds)
    idx = L.boot_index(base.W, AUDIT_SEED_SEC)
    for arm in ("AGE266", "H316", "AGESH266"):
        for l1, l2 in (("const100", "zero"), ("two_state", "zero"), ("two_state", "const100")):
            r = L.paired(comb, f"{arm}@{l1}", f"{arm}@{l2}", idx)
            rows.append({"cohort": "secondary", "law": f"{l1} vs {l2}", "family": "E2b", "status": "exploratory", "contrast_id": f"L_{arm}",
                         "question": "Q4", "label": f"{arm}: V(comparator={l1}, candidate={l2}); positive = fewer failures under {l2}",
                         "comparator": f"{arm}@{l1}", "candidate": f"{arm}@{l2}", "weighting": "event-weighted", "boot_seed": AUDIT_SEED_SEC,
                         "inputs": "derived event_sec_*.csv", **r, "weighting": "event-weighted", "p_mcnemar_exact": L.mcnemar_exact(r["wins"], r["losses"])})
    # the tuned fixed horizon of each law against the other laws' tuned horizon is not a controlled contrast; only AGE266 / H316 / AGESH266 are compared


def main() -> None:
    lock = json.loads((P4 / "eval/comparison_lock.json").read_text())
    bfs = {"zero": lock["best_fixed_by_law"]["zero"], "const100": lock["best_fixed_by_law"]["const100"],
           "two_state": lock["best_fixed_by_law"]["two_state"], "jitter": lock["best_fixed_by_law"]["jitter"]}
    rows: list[dict] = []
    recon: list[dict] = []
    tabs = {c: load_table(c) for c in ("final", "sec_zero", "sec_const100", "sec_two_state", "tune_sensing")}
    # locked-arm sanity: the tuned fixed horizon under jitter is the one named in the lock
    assert bfs["jitter"] == "H116" and lock["sensing_only"] == "N5_G140" and lock["age_arm"] == "AGE266"
    orig_final = load_original(P4 / "eval/final/contrasts_final.csv")
    fin = run_cohort("final", tabs["final"], FINAL_CONTRASTS, AUDIT_SEED_FINAL, orig_final,
                     "derived/event_final.csv (from raw ledgers eval/final)", "jitter U(0,200) ms", rows, recon,
                     {"F0": ["F1", "F2"], "E1": ["F1", "F2", "E1a", "E1b", "E1c", "E1d", "E1e", "E1f"]})
    for law in ("zero", "const100", "two_state"):
        orig = load_original(P4 / f"eval/secondary/contrasts_{law}.csv")
        run_cohort(f"sec_{law}", tabs[f"sec_{law}"], sec_contrasts(bfs[law]), AUDIT_SEED_SEC, orig,
                   f"derived/event_sec_{law}.csv (raw ledgers eval/secondary_{law})", law, rows, recon,
                   {"E2": ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]})
    law_effects(tabs, bfs, rows)
    # tuning-cohort baseline gap (selection-conditioned), descriptive
    run_cohort("tune_sensing", tabs["tune_sensing"],
               [("T1", "T", "descriptive (selection cohort)", "N5_G140", "A", "Q3/Q4", "tuning worlds: A vs N5_G140 (N5_G140 was selected here)")],
               AUDIT_SEED_TUNE, None, "derived/event_tune_sensing.csv", "tuning (zero-delay-independent)", rows, recon, {})
    L.write_csv(OUT / "paired_contrasts.csv", rows, [
        "cohort", "law", "family", "status", "contrast_id", "question", "label", "comparator", "candidate", "weighting", "events",
        "event_bearing_worlds", "fail_comparator", "fail_candidate", "wins", "losses", "net", "joint_success", "joint_failure", "V_pp",
        "boot_mean", "boot_sd", "ci95_low", "ci95_high", "p_orig_style", "p_centered_boot", "p_signflip_world", "p_mcnemar_exact",
        "holm_families", "holm_F0_p_orig_style", "holm_F0_p_centered", "holm_F0_p_signflip", "holm_E1_p_orig_style", "holm_E1_p_centered",
        "holm_E1_p_signflip", "holm_E2_p_orig_style", "holm_E2_p_centered", "holm_E2_p_signflip", "empty_resamples", "boot_seed", "inputs", "note"])
    L.write_csv(OUT / "reconciliation.csv", recon)
    # original two-comparison Holm family: reproduce the reported adjusted p-values from the original draws
    sf = json.loads((P4 / "eval/final/summary_final.json").read_text())["holm"]
    names = {"PRIMARY: age correction vs distribution-tuned fixed (jitter)": ("H116", "AGE266"),
             "PRIMARY: age correction vs best sensing-only": ("N5_G140", "AGE266")}
    mine = {n: next(r["audit_p_orig_style"] for r in recon if r["cohort"] == "final" and (r["comparator"], r["candidate"]) == pr
                    and r["weighting"] == "event-weighted") for n, pr in names.items()}
    hm = L.holm(mine)
    L.write_csv(OUT / "original_test_replication.csv", [
        {"contrast": n, "p_unadjusted_audit_original_draws": mine[n], "p_unadjusted_reported": sf["p_two_sided"][n],
         "holm_audit": hm[n], "holm_reported": sf["holm_adjusted"][n],
         "match": bool(abs(mine[n] - sf["p_two_sided"][n]) < 1e-9 and abs(hm[n] - sf["holm_adjusted"][n]) < 1e-9)} for n in names])
    dec: list[dict] = []
    decomposition("final", "jitter U(0,200) ms", tabs["final"], ["AGE266", "H116"], AUDIT_SEED_FINAL, dec)
    for law in ("zero", "const100", "two_state"):
        decomposition(f"sec_{law}", law, tabs[f"sec_{law}"], ["AGE266", bfs[law]] if bfs[law] != "AGE266" else ["AGE266"], AUDIT_SEED_SEC, dec)
    decomposition("tune_sensing", "tuning worlds (selection cohort)", tabs["tune_sensing"], ["H316"] if "H316" in tabs["tune_sensing"].fail else [], AUDIT_SEED_TUNE, dec)
    L.write_csv(OUT / "baseline_decomposition.csv", dec)
    cc: list[dict] = []
    cross_cohort(tabs, bfs, cc)
    L.write_csv(OUT / "cross_cohort.csv", cc)
    n_ok = sum(1 for r in recon if r["all_match"])
    print(f"reconciliation with original estimates: {n_ok}/{len(recon)} rows identical (V, CI, p, wins, losses)")
    for r in recon:
        if not r["all_match"]:
            print("  MISMATCH", r["cohort"], r["comparator"], r["candidate"], r["weighting"], r["audit_V_pp"], r["orig_V_pp"], r["audit_p_orig_style"], r["orig_p"])


if __name__ == "__main__":
    main()
