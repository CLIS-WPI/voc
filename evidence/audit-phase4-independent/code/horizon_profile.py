"""Stage `horizon_profile` (exploratory family X5, descriptive only, no multiplicity adjustment).

Profile of the fixed-horizon family against H316 (the longest candidate) on each tuning cohort and against A where A was scored on the same events.
Question 1 diagnostic: is the tuning response surface distinguishable from sampling noise (so that "the tuned horizon" is a stable object)?
Nothing here re-selects an arm: the selection rule and its outcome are fixed as locked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import audit_lib as L
from contrasts import load_table

OUT = Path("/audit")
SEED = 20261225
HS = ["Himm", "H116", "H166", "H216", "H266", "H316"]
COHORTS = ["tune_zero", "tune_const100", "tune_two_state", "tune_jitter", "final", "sec_zero", "sec_const100", "sec_two_state"]


def main() -> None:
    rows = []
    for c in COHORTS:
        tab = load_table(c)
        idx = L.boot_index(tab.W, SEED + len(tab.seeds))
        for ref in ("H316", "A"):
            if ref not in tab.fail:
                continue
            for h in HS:
                if h == ref or h not in tab.fail:
                    continue
                r = L.paired(tab, ref, h, idx)
                rows.append({"family": "X5 exploratory", "cohort": c, "reference": ref, "arm": h, "events": r["events"],
                             "fail_reference": r["fail_comparator"], "fail_arm": r["fail_candidate"], "wins": r["wins"], "losses": r["losses"],
                             "V_pp": r["V_pp"], "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"], "p_orig_style": r["p_orig_style"],
                             "boot_seed": SEED + len(tab.seeds)})
    # selection stability of the tuned fixed horizon: whole-world resampling of the tuning worlds, original rule (lowest failure, ties to the smaller horizon)
    sel_rows = []
    for c in ("tune_zero", "tune_const100", "tune_two_state", "tune_jitter"):
        tab = load_table(c)
        idx = L.boot_index(tab.W, SEED + 1000 + len(tab.seeds))
        hs = ["H116", "H166", "H216", "H266", "H316"]
        fails = np.stack([np.bincount(tab.w, weights=tab.fail[h].astype(float), minlength=tab.W)[idx].sum(1) for h in hs], axis=1)
        pick = np.argmin(fails, axis=1)                               # first minimum = smallest horizon on ties
        obs = [int(tab.fail[h].sum()) for h in hs]
        obs_pick = hs[int(np.argmin(obs))]
        sel_rows.append({"cohort": c, "events": int(len(tab.w)), "observed_failures": "/".join(f"{h}:{v}" for h, v in zip(hs, obs)), "observed_selection": obs_pick,
                         **{f"freq_{h}": float((pick == i).mean()) for i, h in enumerate(hs)}, "boot_seed": SEED + 1000 + len(tab.seeds), "B": int(idx.shape[0])})
    L.write_csv(OUT / "horizon_selection_stability.csv", sel_rows)
    for r in sel_rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    L.write_csv(OUT / "horizon_profile.csv", rows)
    for r in rows:
        print(f"{r['cohort']:14s} {r['reference']:>5s}->{r['arm']:5s} n={r['events']} {r['fail_reference']:>4}/{r['fail_arm']:<4} V={r['V_pp']:+6.2f} [{r['ci95_low']:+6.2f},{r['ci95_high']:+6.2f}]")


if __name__ == "__main__":
    main()
