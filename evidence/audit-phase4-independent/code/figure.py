"""Stage `figure`: the same assisted policy (AGE266) against both sensing-only baselines, by cohort and delay law.

Source: paired_contrasts.csv (event-weighted, world-cluster bootstrap 95 % interval). Vector PDF, fonts embedded as TrueType (Type 42), no raster layers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import audit_lib as L  # noqa: E402

OUT = Path("/audit")
CONDS = [("final", "final cohort, jitter", "Final / jitter U(0,200) ms"), ("sec_zero", "secondary, zero delay", "Secondary / zero delay"),
         ("sec_const100", "secondary, constant 100 ms", "Secondary / constant 100 ms"), ("sec_two_state", "secondary, two-state", "Secondary / two-state 25-175 ms")]
BASES = [("N5_G140", "vs locked N5_G140 (original comparator)", "#b2182b", "o"), ("A", "vs A = N6_G180 (uniform baseline)", "#2166ac", "s")]


def main() -> None:
    rows = [r for r in L.read_csv(OUT / "paired_contrasts.csv") if r["weighting"] == "event-weighted" and r["candidate"] == "AGE266"]
    pick = {(r["cohort"], r["comparator"]): r for r in rows if r["comparator"] in ("N5_G140", "A")}
    src = []
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for i, (c, short, label) in enumerate(CONDS):
        for j, (b, blabel, col, mk) in enumerate(BASES):
            r = pick[(c, b)]
            y = len(CONDS) - i + (0.14 if j == 0 else -0.14)
            v, lo, hi = float(r["V_pp"]), float(r["ci95_low"]), float(r["ci95_high"])
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=mk, color=col, capsize=2.5, ms=4.5, lw=1.0, label=blabel if i == 0 else None)
            src.append({"cohort": c, "condition": label, "baseline": b, "candidate": "AGE266", "contrast_id": r["contrast_id"], "events": r["events"],
                        "V_pp": v, "ci95_low": lo, "ci95_high": hi, "wins": r["wins"], "losses": r["losses"], "p_orig_style": r["p_orig_style"],
                        "note": "AGE266 equals fixed H266 exactly at zero delay" if c == "sec_zero" else ""})
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks([len(CONDS) - i for i in range(len(CONDS))])
    ax.set_yticklabels([f"{lab}\n(n = {pick[(c, 'A')]['events']} events)" for c, _, lab in CONDS])
    ax.set_xlabel("Reduction in deadline failures, 100 x (fail_baseline - fail_AGE266), percentage points (right = assisted better)", fontsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=False, fontsize=7)
    ax.set_title("AGE266 (horizon 266 ms, queue-age correction) against both sensing-only baselines\n"
                 "95% world-cluster bootstrap intervals, event-weighted; retrospective, unadjusted", fontsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_assisted_vs_both_baselines.pdf", bbox_inches="tight", metadata={"Creator": "audit figure.py", "CreationDate": None, "ModDate": None})
    import sys
    if len(sys.argv) > 1:  # optional raster preview for human inspection only (not a deliverable)
        fig.savefig(sys.argv[1], dpi=130, bbox_inches="tight")
    L.write_csv(OUT / "fig_assisted_vs_both_baselines_source.csv", src)
    for s in src:
        print(s["cohort"], s["baseline"], f"{s['V_pp']:.2f} [{s['ci95_low']:.2f},{s['ci95_high']:.2f}]")


if __name__ == "__main__":
    main()
