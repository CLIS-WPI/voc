"""Print a compact view of the audit tables (read-only helper)."""
import csv
import sys

which = sys.argv[1] if len(sys.argv) > 1 else "contrasts"
weight = sys.argv[2] if len(sys.argv) > 2 else "event-weighted"
f = lambda x, d=2: "nan" if x in ("", None) else f"{float(x):.{d}f}"
if which == "contrasts":
    for r in csv.DictReader(open("/audit/paired_contrasts.csv")):
        if r["weighting"] not in (weight, "n/a"):
            continue
        if not r["V_pp"]:
            print(r["cohort"], r["contrast_id"], r["comparator"], r["candidate"], "absent")
            continue
        print(f"{r['cohort']:13s} {r['contrast_id']:5s} {r['comparator']:>9s}->{r['candidate']:8s} n={r['events']:>3s} w/l={r['wins']:>3s}/{r['losses']:<3s} "
              f"V={f(r['V_pp'])} [{f(r['ci95_low'])},{f(r['ci95_high'])}] bm={f(r['boot_mean'])} po={f(r['p_orig_style'], 4)} pc={f(r['p_centered_boot'], 4)} "
              f"psf={f(r['p_signflip_world'], 4)} pmc={f(r['p_mcnemar_exact'], 4)} holmF0={f(r['holm_F0_p_orig_style'], 4)} holmE1={f(r['holm_E1_p_orig_style'], 4)} holmE2={f(r['holm_E2_p_orig_style'], 4)}")
else:
    for r in csv.DictReader(open(f"/audit/{which}.csv")):
        print({k: (v[:14] if isinstance(v, str) else v) for k, v in r.items()})
