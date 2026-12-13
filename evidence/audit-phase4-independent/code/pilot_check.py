"""Stage `pilot_check`: generator pilots (A -> H316 at zero delay) and the constant-delay identity AGE316 == matched fixed horizon.

Uses the per-world rows extracted from the raw pilot ledgers. For two arms scored on the same events, V = 100 (timely_cand - timely_comp) / events,
because wins - losses = timely_cand - timely_comp.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import audit_lib as L

D = Path("/audit/derived")
OUT = Path("/audit")
SEED = 20261224
FIELDS = ("eligible", "timely", "late", "missed", "false_alarms", "n_looks", "n_alarms")


def by_arm(cohort: str) -> tuple[list[int], dict[str, dict[int, dict[str, str]]]]:
    rows = L.read_csv(D / f"world_arm_{cohort}.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    out: dict[str, dict[int, dict[str, str]]] = {}
    for r in rows:
        out.setdefault(r["arm"], {})[int(r["seed"])] = r
    for a in out:
        L.require_complete(rows, seeds, a)
    return seeds, out


def main() -> None:
    res = []
    for cohort in ("gen_legacy", "gen_continuous", "gen_no_forced_start"):
        seeds, arms = by_arm(f"pilot_{cohort}")
        el = np.array([int(arms["A"][s]["eligible"]) for s in seeds], float)
        assert all(int(arms["H316"][s]["eligible"]) == int(arms["A"][s]["eligible"]) for s in seeds)
        net = np.array([int(arms["H316"][s]["timely"]) - int(arms["A"][s]["timely"]) for s in seeds], float)
        idx = L.boot_index(len(seeds), SEED)
        den = el[idx].sum(1)
        boot = 100 * net[idx].sum(1) / np.where(den == 0, np.nan, den)
        lo, hi = L.ci(boot)
        res.append({"check": f"A -> H316, {cohort}, zero delay", "worlds": len(seeds), "events": int(el.sum()), "V_pp": 100 * net.sum() / el.sum(),
                    "ci95_low": lo, "ci95_high": hi, "boot_seed": SEED, "identical_worlds": "", "worlds_compared": ""})
    for cohort, fixed in (("queue_zero", "H316"), ("queue_const50", "H266"), ("queue_const100", "H216")):
        seeds, arms = by_arm(f"pilot_{cohort}")
        same = sum(all(arms["AGE316"][s][k] == arms[fixed][s][k] for k in FIELDS) for s in seeds)
        res.append({"check": f"AGE316 equals {fixed} per world ({cohort})", "worlds": len(seeds), "events": sum(int(arms['A'][s]['eligible']) for s in seeds),
                    "V_pp": "", "ci95_low": "", "ci95_high": "", "boot_seed": "", "identical_worlds": same, "worlds_compared": len(seeds)})
    L.write_csv(OUT / "pilot_checks.csv", res)
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
