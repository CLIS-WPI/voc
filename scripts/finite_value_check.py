"""Small exhaustive value-of-information check for Section 8."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "recovery-20261212"


def bayes(p, r, cue):
    if cue:
        return p * r / (p * r + (1 - p) * (1 - r))
    return p * (1 - r) / (p * (1 - r) + (1 - p) * r)


def risk(p, action, q=0.8, fa=0.1, loss=1.0, cost=0.2, false_cost=0.05):
    if action == "wait":
        return p * loss
    # sense: alarm if observed; expected loss plus cost and false alarm penalty
    detect = p * q
    return cost * loss + (1 - detect) * loss + (1 - p) * fa * false_cost


def best(p, actions, **kw):
    return min(risk(p, a, **kw) for a in actions)


def main():
    p = 0.25
    rows = []
    for r in (0.5, 0.7, 0.9, 1.0):
        pc1 = p * r + (1 - p) * (1 - r)
        cue_risk = pc1 * best(bayes(p, r, 1), ("wait", "sense")) + \
            (1 - pc1) * best(bayes(p, r, 0), ("wait", "sense"))
        no_cue = best(p, ("wait", "sense"))
        gross = no_cue - cue_risk
        for access in (0.0, 0.05, 0.20):
            rows.append({"cue": "independent" if r == 0.5 else f"informative_{r}",
                         "reliability": r, "access_cost": access,
                         "gross_value": gross, "net_value": gross - access})
    # Delayed cue: arrival after action, so no policy can use it.
    rows.append({"cue": "delayed", "reliability": 1.0, "access_cost": 0.0,
                 "gross_value": 0.0, "net_value": 0.0})
    # No budget: sense is infeasible.
    rows.append({"cue": "no_budget", "reliability": 1.0, "access_cost": 0.0,
                 "gross_value": 0.0, "net_value": 0.0})
    for r in rows:
        assert r["gross_value"] >= -1e-12 or r["cue"] == "delayed"
    assert all(r["net_value"] >= -1e-12 for r in rows if r["access_cost"] == 0.0)
    (OUT / "finite_value_check.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
