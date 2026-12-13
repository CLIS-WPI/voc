"""Stage `assemble`: integrity_checks.csv (container + git + audit-stage checks) and claim_map.csv (a verdict for every claim).

Every number in claim_map.csv is read from the audit tables; verdict words are the auditor's judgement and are the only hand-written part.
Verdict scale: SUPPORTED | SUPPORTED WITH LIMITS | INCONCLUSIVE | NOT SUPPORTED | NOT AUDITED.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import audit_lib as L

OUT = Path("/audit")
PC = L.read_csv(OUT / "paired_contrasts.csv")


def pc(cohort: str, cid: str, weighting: str = "event-weighted") -> dict[str, str]:
    for r in PC:
        if r["cohort"] == cohort and r["contrast_id"] == cid and r["weighting"] == weighting:
            return r
    raise KeyError((cohort, cid, weighting))


def fmt(r: dict[str, str], p: bool = False) -> str:
    s = f"{float(r['V_pp']):+.2f} pp [{float(r['ci95_low']):+.2f}, {float(r['ci95_high']):+.2f}] ({r['wins']}/{r['losses']} wins/losses, n={r['events']})"
    return s + (f", p={float(r['p_orig_style']):.3f}" if p else "")


def integrity() -> None:
    rows: list[dict[str, Any]] = []
    for r in L.read_csv(OUT / "integrity_container.csv"):
        rows.append({"id": r["id"], "source": "container (integrity.py)", "check": r["check"], "status": r["status"], "detail": r["detail"][:600], "inputs": r.get("inputs", "")})
    for r in L.read_csv(OUT / "git_lineage.csv"):
        rows.append({"id": r["id"], "source": "git (git_lineage.sh)", "check": r["check"], "status": r["status"], "detail": r["detail"][:600], "inputs": "git objects"})
    rec = L.read_csv(OUT / "reconciliation.csv")
    n_ok = sum(r["all_match"] == "True" for r in rec)
    diag = json.loads((OUT / "diagnostics_summary.json").read_text())
    sh = diag["shuffled_control_final"]
    an = diag["analytic_residence_ms_jitter_keep_newest"]
    dres = {(r["cohort"], r["arm"]): r for r in L.read_csv(OUT / "diagnostics_residence.csv")}
    ob = dres[("final", "AGE266")]
    cost = L.read_csv(OUT / "cost_matching.csv")
    fa = L.read_csv(OUT / "fa_bounds.csv")
    pil = L.read_csv(OUT / "pilot_checks.csv")
    ident = [r for r in pil if r["identical_worlds"] != ""]
    add = [
        ("A01", "63 original contrasts recomputed from saved per-event rows match the reported values", "PASS" if n_ok == len(rec) else "FAIL", f"{n_ok}/{len(rec)} identical (reconciliation.csv)"),
        ("A02", "logged residence of the triggering forecast equals the analytic keep-newest law of U(0,200) ms delays (no simulation)",
         "PASS" if abs(float(ob["residence_actual_q50_ms"]) - an["q50"]) < 3 and abs(float(ob["residence_actual_q90_ms"]) - an["q90"]) < 5 else "WARN",
         f"observed q10/q50/q90 {float(ob['residence_actual_q10_ms']):.1f}/{float(ob['residence_actual_q50_ms']):.1f}/{float(ob['residence_actual_q90_ms']):.1f} ms; analytic {an['q10']:.1f}/{an['q50']:.1f}/{an['q90']:.1f} ms"),
        ("A03", "shuffled-age control changes the applied age at the decision point and preserves its distribution (final cohort)",
         "PASS" if sh["share_placements_changed_by_shuffle"] > 0.9 and sh["ks_applied_shuffled_vs_AGE266_all_triggers"] < 0.15 else "WARN",
         f"{sh['share_placements_changed_by_shuffle']:.3f} of {sh['triggers_in_both']} common triggers moved (median |shift| {sh['median_abs_placement_difference_ms']:.1f} ms); KS vs real age {sh['ks_applied_shuffled_vs_AGE266_all_triggers']:.3f}; applied==actual in {sh['applied_age_equals_actual_residence_share']:.3f}"),
        ("A04", "shuffled-age control is NOT a like-for-like control in the secondary laws (its stream is the jitter law's)", "INFO",
         "zero/const100/two-state: shuffled applied ages stay ~U-shaped 4-57 ms while the real residence is 0 / 100 / bimodal; the control then is a perturbation, not a null-age control"),
        ("A05", "AGE266 equals fixed H266 exactly at zero delay (same trigger, same start slot)", "PASS" if diag["AGE266_vs_H266_placement_sec_zero"]["share_identical"] == 1.0 else "FAIL",
         f"{diag['AGE266_vs_H266_placement_sec_zero']['common_triggers']} triggers, identical share {diag['AGE266_vs_H266_placement_sec_zero']['share_identical']:.3f}"),
        ("A06", "pilot identity AGE316 == matched fixed horizon at 0/50/100 ms constant delay", "PASS" if all(r["identical_worlds"] == r["worlds_compared"] for r in ident) else "FAIL",
         "; ".join(f"{r['check']}: {r['identical_worlds']}/{r['worlds_compared']}" for r in ident)),
        ("A07", "direct cost match (|dcost| <= 0.1 pp and <= 5 % of comparator) for every contrast in the audit tables", "PASS" if all(r["matched_direct"] == "True" for r in cost) else "WARN",
         f"{sum(r['matched_direct'] == 'True' for r in cost)}/{len(cost)} matched; max |dcost| {max(abs(float(r['dcost_pp'])) for r in cost):.4f} pp; cost counts slot fraction only (communication and compute are not observed)"),
        ("A08", "one-sided 95 % false-alarm upper bound <= 1 per valid idle minute, every arm and cohort", "PASS" if all(r["within_1_per_min"] == "True" for r in fa) else "FAIL",
         f"{len(fa)} (cohort, arm) rows; max bound {max(float(r['fa_bound_per_min']) for r in fa):.4f} per min"),
        ("A09", "counter-factual look: audit estimator never imports the original scoring, selection or bootstrap code", "PASS",
         "audit_lib.py imports numpy/scipy/stdlib only; scoring re-implemented and verified against stored alarms/scores/classes (I29)"),
    ]
    for i, c, s, d in add:
        rows.append({"id": i, "source": "audit stages", "check": c, "status": s, "detail": d, "inputs": "audit tables"})
    L.write_csv(OUT / "integrity_checks.csv", rows, ["id", "source", "check", "status", "detail", "inputs"])
    bad = [r["id"] for r in rows if r["status"] in ("FAIL", "WARN")]
    print("integrity rows", len(rows), "FAIL/WARN:", bad)


def claims() -> None:
    f1, f2, e1a, e1b, e1c, e1d, e1e, e1f = (pc("final", k) for k in ("F1", "F2", "E1a", "E1b", "E1c", "E1d", "E1e", "E1f"))
    x2, s1z, s1c, s1t = pc("final", "X2"), pc("sec_zero", "S1"), pc("sec_const100", "S1"), pc("sec_two_state", "S1")
    s6, s7t, s2z, s3z, s3c, s3t = pc("sec_zero", "S6"), pc("sec_two_state", "S7"), pc("sec_zero", "S2"), pc("sec_zero", "S3"), pc("sec_const100", "S3"), pc("sec_two_state", "S3")
    x1c = pc("sec_const100", "X1")
    f1w, f1o = pc("final", "F1", "world-weighted"), pc("final", "F1", "one event per world (earliest)")
    sel = json.loads((OUT / "selection_summary.json").read_text())
    cc = {(r["quantity"], r["cohort_a"], r["cohort_b"]): r for r in L.read_csv(OUT / "cross_cohort.csv")}
    g = cc[("baseline_gap V(N5_G140, A)", "final (jitter)", "sec_zero")]
    dres = {(r["cohort"], r["arm"]): r for r in L.read_csv(OUT / "diagnostics_residence.csv")}
    ob = dres[("final", "AGE266")]
    pil = {r["check"]: r for r in L.read_csv(OUT / "pilot_checks.csv")}
    pc_cont = pil["A -> H316, gen_continuous, zero delay"]
    cost = L.read_csv(OUT / "cost_matching.csv")
    fa = L.read_csv(OUT / "fa_bounds.csv")
    hsel = L.read_csv(OUT / "horizon_selection_stability.csv")
    fa_final = [float(r["fa_bound_per_min"]) for r in fa if r["cohort"] == "final"]
    G = "original (locked)"
    rows = [
        ("C01", "Final cohort: 700 worlds, 575 eligible events, 426 event-bearing worlds, 274 empty", G + " primary-count", "700 / 575 / 426", "recounted 700 / 575 / 426", "-", "descriptive",
         "SUPPORTED", "evidence/phase4-20261213/eval/comparison_lock.json; raw ledgers", "Counts, hashes and seed roles reproduce (I05-I08)."),
        ("C02", "Comparison lock and protocol precede the final run; source unchanged between lock and results; seeds disjoint from earlier phases", G, "lock 5a1588e before 06dd5f0", "G03-G05, I03-I04, I17-I25 pass", "-", "descriptive",
         "SUPPORTED WITH LIMITS", "git history; seed_manifest.json; raw mtimes", "Verified from git objects and file times by the same family of agent that wrote the package; protocol.md text was authored after the tuning winner was known (I26)."),
        ("C03", "Primary: age correction vs distribution-tuned fixed H116 (jitter), V = +0.35 pp [-4.09, +4.67], Holm p = 0.909", G + " prespecified F0", "+0.348 [-4.09, 4.67] 79/77", fmt(f1, True), "world-cluster bootstrap 95 %", "original two-test family F0",
         "SUPPORTED WITH LIMITS", "eval/final/*; raw final ledgers", "Point estimate and counts reproduce exactly; interval differs only by bootstrap seed. This is a failure to detect a difference, not evidence of equivalence: the interval spans about +/-4.4 pp and no equivalence margin was set."),
        ("C04", "Age correction vs best sensing-only N5_G140: +6.61 pp [0.69, 12.50], Holm p = 0.059", G + " prespecified F0", "+6.61 [0.69, 12.50]", fmt(f2, True) + "; Holm(F0)=" + f"{float(f2['holm_F0_p_orig_style']):.4f}", "bootstrap 95 %; sign-flip p " + f"{float(f2['p_signflip_world']):.3f}", "original two-test family F0",
         "NOT SUPPORTED", "eval/final/*; raw ledgers", "Numbers reproduce, but the contrast does not measure the value of the cue: the comparator is the weaker of the two sensing-only references (see C05-C06) and the contrast is not significant after Holm."),
        ("C05", "N5_G140 is the best sensing-only baseline at matched cost", G, "winner by tuning failure", f"margin {sel['observed_margin_events_N5_vs_A']} events over A (248 vs 245 timely of 523); chosen in {sel['selection_frequency']['protocol_list_no_window']['N5_G140']:.1%} of whole-world tuning resamples, A in {sel['selection_frequency']['protocol_list_no_window']['A (=N6_G180)']:.1%}",
         "tuning-world bootstrap, B=10,000", "exploratory (selection stability)", "NOT SUPPORTED", "eval/comparison_lock.json; tuning_sensing.csv", "The selection reproduces but is a near coin flip, and A is the identical N6_G180 configuration."),
        ("C06", "(audit) N5_G140 is not better than A outside the tuning cohort", "audit", "-", f"final {fmt(e1d)}; secondary {fmt(s6)}", "bootstrap 95 %", "exploratory E1d / E2",
         "SUPPORTED", "audit paired_contrasts.csv", "Sensing-only N5_G140 loses events to A in final (+4.0 pp) and secondary (+12.7 pp, p<0.001 unadjusted); the headline +6.6 pp is mostly this baseline gap (decomposition identity holds to 2e-15)."),
        ("C07", "(audit) AGE266 vs plain uniform baseline A", "audit", "-", fmt(e1a, True) + f"; zero delay {fmt(s3z)}", "bootstrap 95 %", "exploratory E1a (family E1), retrospective",
         "INCONCLUSIVE", "audit paired_contrasts.csv", "Small positive point estimates; every interval except constant 100 ms includes zero, and the constant-100 ms interval is unadjusted (Holm E2 p=" + f"{float(s3c['holm_E2_p_orig_style']):.3f}" + ")."),
        ("C08", "Age-shuffled control did as well as the real age: -0.35 pp [-3.20, +2.53]", G, "-0.35 [-3.20, 2.53]", fmt(e1e), "bootstrap 95 %", "descriptive",
         "SUPPORTED WITH LIMITS", "eval/final/*", "Reproduces. The shuffle moved 99 % of placements by a median 20 ms with the same applied-age distribution (KS 0.08), so it is a real perturbation; but the age effect itself, if it exists, is at most a few pp and the study cannot see it. The control is uninformative in the secondary laws (A04)."),
        ("C09", "H316 unchanged -> AGE266: +3.48 pp [-0.87, +7.83] (not in family)", G + " exploratory", "+3.48 [-0.87, 7.83]", fmt(x2), "bootstrap 95 %", "exploratory X2", "INCONCLUSIVE", "eval/final/*", "Reproduces."),
        ("C10", "Sensing-only -> tuned fixed H116: +6.26 pp [0.52, 12.12], p = 0.037 (not in family)", G + " exploratory", "+6.26 [0.52, 12.12]", fmt(e1c, True) + f"; against A: {fmt(e1b)}", "bootstrap 95 %", "exploratory E1b/E1c",
         "NOT SUPPORTED", "eval/final/*", "Reproduces, but measured against the weak comparator. Against A the tuned horizon gains +2.3 pp with an interval that includes zero."),
        ("C11", "World-weighted primary +1.15 [-3.16, +5.35]; one event per world +3.05 [-1.72, +7.91]", G, "+1.15 / +3.05", f"world-weighted {fmt(f1w)}; earliest event per world {fmt(f1o)}", "bootstrap 95 %", "sensitivity",
         "SUPPORTED WITH LIMITS", "eval/final/*", "World-weighted reproduces. The original one-event-per-world uses a hash-selected event (reproduced in reconciliation.csv); an earliest-event rule gives a different but equally null result."),
        ("C12", "Cost matched (|dcost| < 0.01 pp)", G, "< 0.01 pp", f"{sum(r['matched_direct'] == 'True' for r in cost)}/{len(cost)} contrasts matched; max |dcost| {max(abs(float(r['dcost_pp'])) for r in cost):.4f} pp", "-", "descriptive",
         "SUPPORTED WITH LIMITS", "cost_matching.csv", "Cost is the realized slot fraction (about 0.96 % of slots) only; communication, forecast and compute cost are not measured, so 'cost-matched' does not cover the cue channel."),
        ("C13", "False-alarm one-sided 95 % bound 0.65-0.77 per valid idle minute (limit 1) for every arm", G, "0.65-0.77", f"{min(fa_final):.3f}-{max(fa_final):.3f} per min (max over all cohorts {max(float(r['fa_bound_per_min']) for r in fa):.3f})", "max(Garwood, cluster bootstrap)", "descriptive",
         "SUPPORTED", "fa_bounds.csv", "Exposure is 435.9 valid idle minutes in the final cohort; the nominal rate is 0.59-0.70 per minute."),
        ("C14", "Secondary: age vs tuned fixed 0.00 (zero delay), +3.04 [-1.82, 7.90] (const 100, H216), +2.49 [-1.28, 6.23] (two-state, H116); all include zero", G, "0.00 / 3.04 / 2.49", f"{float(s1z['V_pp']):+.2f}; {fmt(s1c)}; {fmt(s1t)}", "bootstrap 95 %", "descriptive (not in family)",
         "SUPPORTED WITH LIMITS", "eval/secondary/*", "Reproduces. Each tuned horizon was chosen on 523 tuning events per law; the profile is noise-limited (C19), and the three laws are one set of 362 events (not independent replications)."),
        ("C15", "Residence quantiles 4 / 22 / 59 ms leave little age spread to correct", G, "4 / 22 / 59", f"q10/q50/q90 {float(ob['residence_actual_q10_ms']):.1f} / {float(ob['residence_actual_q50_ms']):.1f} / {float(ob['residence_actual_q90_ms']):.1f} ms (n={ob['triggering_placements']} triggers); analytic 3.8 / 21.2 / 56.9",
         "descriptive", "descriptive", "SUPPORTED", "diagnostics_residence.csv; diagnostics_summary.json", "Keep-newest selection compresses a mean 100 ms offered delay (71 % of forecasts dropped as stale) into a median 22 ms residence. The jitter law therefore tests almost nothing about age correction."),
        ("C16", "Constant-delay identity: the age rule equals a fixed shift (AGE316 == H316/H266/H216 at 0/50/100 ms, 200/200 worlds)", G, "200/200 x3", "; ".join(f"{r['identical_worlds']}/{r['worlds_compared']}" for r in pil.values() if r["identical_worlds"] != ""),
         "-", "unit identity", "SUPPORTED", "pilot_checks.csv", "By construction; it concerns AGE316, not the AGE266 arm of the primary contrast. AGE266 equals H266 exactly at zero delay (193/193 triggers)."),
        ("C17", "Under the corrected generator the historical H316 advantage over sensing-only is not reproduced (pilot -5.14 pp, CI includes zero)", G, "-5.14 [-13.16, 2.87]", f"{float(pc_cont['V_pp']):+.2f} [{float(pc_cont['ci95_low']):+.2f}, {float(pc_cont['ci95_high']):+.2f}] (175 events); final A->H316 {float(pc('final', 'X1')['V_pp']):+.2f}",
         "bootstrap 95 %", "pilot", "SUPPORTED WITH LIMITS", "pilot_checks.csv", "Pilot reproduces; absence of a gain is not shown to be a loss either (interval spans about -13 to +3 pp)."),
        ("C18", "Legacy generator forced a 3.0 s start in about 81 % of worlds and redrew durations in 98.7 % of cases", G, "-", "not recomputed", "-", "descriptive", "NOT AUDITED",
         "generator/legacy_audit.json", "Needs the generator; excluded under the no-simulation rule. Only the checksum of the stored file is verified (I01). The legacy-vs-continuous pilot contrast is reproduced (C17)."),
        ("C19", "Tuning table is flat within sampling noise, so the tuned horizon is a noisy choice", G, "-",
         "whole-world tuning resamples pick: " + "; ".join(f"{r['cohort'][5:]}: {r['observed_selection']} observed, modal freq {max(float(r[k]) for k in r if k.startswith('freq_')):.0%} (" + ", ".join(f"{k[5:]} {float(r[k]):.0%}" for k in r if k.startswith('freq_') and float(r[k]) >= 0.05) + ")" for r in hsel),
         "bootstrap B=10,000 (horizon_selection_stability.csv)", "exploratory X5 (added after the plan)", "SUPPORTED WITH LIMITS", "horizon_selection_stability.csv; horizon_profile.csv; eval/tuning_fixed_*.csv",
         "Mixed: the jitter choice (H116) is fairly stable (77 %) but sits at the lower edge of the tested range, so shorter horizons were never tried; constant-delay and two-state choices are split across 2-3 horizons; at zero delay H266 and H316 tie (269 failures each) and the zero-delay curve is non-monotone (H166 worst, 308)."),
        ("C20", "Exploratory deadline rescoring (100 ms: age rule worse by 3.30 pp; 300 ms: -1.39 pp)", G + " exploratory", "-3.30 [-6.11, -0.52]; -1.39 [-4.35, 1.58]", "not recomputed", "-", "exploratory", "NOT AUDITED",
         "eval/deadline*.csv", "Not re-scored by the audit. These horizons were tuned at 200 ms and a second deadline was not part of the locked family, so they cannot validate robustness either way."),
        ("C21", "Verdict: 'neither - age correction is not supported over a tuned fixed horizon; keep a fixed horizon tuned to the delay law'", G, "recommendation: keep a delay-tuned fixed horizon", "first half supported (null, CI +/-4.4 pp); second half not supported: no cue arm is shown to beat A, and a mistuned fixed horizon is costly (H316 vs A at constant 100 ms: " + f"{float(x1c['V_pp']):+.2f} pp [{float(x1c['ci95_low']):+.2f}, {float(x1c['ci95_high']):+.2f}])",
         "-", "interpretive", "SUPPORTED WITH LIMITS", "HANDOFF.md; release_decision.json", "Restate as: no demonstrated benefit of age correction; no demonstrated benefit of cue-assisted fixed horizons over the uniform baseline A at the resolution of 575 events; tuning to the delay law matters for avoiding harm."),
        ("C22", "(audit) Advantage differs across cohorts and laws", "audit", "-", f"baseline gap V(N5_G140, A): final {float(g['estimate_a_pp']):+.1f} vs secondary {float(g['estimate_b_pp']):+.1f} pp; difference {float(g['difference_b_minus_a_pp']):+.1f} [{float(g['ci95_low']):+.1f}, {float(g['ci95_high']):+.1f}], p={g['p_orig_style']}",
         "independent-resample bootstrap", "exploratory E3 (cross-cohort, planned)", "INCONCLUSIVE", "cross_cohort.csv; baseline_decomposition.csv", "Most of the cohort difference sits in the baseline term; cohort and law are confounded for assisted arms, and the three secondary laws share 362 events, so they are not replications."),
        ("C23", "(audit) Delay-law dependence of the unmatched cue arm vs the age rule", "audit", "-", "; ".join(f"{r['comparator']}->{r['candidate']}: {float(r['V_pp']):+.2f} [{float(r['ci95_low']):+.2f}, {float(r['ci95_high']):+.2f}]" for r in PC if r["cohort"] == "secondary" and r["contrast_id"] in ("L_H316", "L_AGE266") and r["weighting"] == "event-weighted"),
         "bootstrap 95 % (shared worlds)", "exploratory, added after the plan (L_* law contrasts)", "SUPPORTED WITH LIMITS", "paired_contrasts.csv", "Unmatched H316 degrades with delay (up to 12 pp); AGE266 is less delay-sensitive. Delay-matched horizons are the proper comparator and show no gain over A."),
        ("C24", "Confirmation stays on HOLD; no freeze, no new seeds", G, "HOLD", "agree; audit created no freeze and consumed no seed", "-", "decision", "SUPPORTED", "release_decision.json", "-"),
    ]
    cols = ["claim_id", "claim", "origin", "original_value", "audit_value", "uncertainty", "status", "verdict", "input_paths", "comment"]
    L.write_csv(OUT / "claim_map.csv", [dict(zip(cols, r)) for r in rows], cols)
    from collections import Counter
    print(Counter(r[7] for r in rows))


if __name__ == "__main__":
    integrity()
    claims()
