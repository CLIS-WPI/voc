"""Independent table verifier that imports no production scoring/reporting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence" / "recovery-20261212"


def main():
    e = pd.read_csv(EV / "event_pairs.csv")
    c = pd.read_csv(EV / "event_pairs_contingency_5pct.csv").iloc[0]
    e25 = pd.read_csv(EV / "event_pairs_2p5pct.csv")
    checks = {
        "events": len(e) == 24,
        "worlds": e.seed.nunique() == 23,
        "fused_marginal": int(e.timely_fused.sum()) == 6,
        "nocomms_marginal": int(e.timely_nocomms.sum()) == 4,
        "both": int((e.timely_fused & e.timely_nocomms).sum()) == 4,
        "fused_only": int((e.timely_fused & ~e.timely_nocomms).sum()) == 2,
        "nocomms_only": int((~e.timely_fused & e.timely_nocomms).sum()) == 0,
        "neither": int((~e.timely_fused & ~e.timely_nocomms).sum()) == 18,
        "contingency_file": int(c.both) == 4 and int(c.fused_only) == 2 and
                            int(c.nocomms_only) == 0 and int(c.neither) == 18,
        "2p5_marginals": int(e25.timely_fused.sum()) == 3 and
                         int(e25.timely_nocomms.sum()) == 5,
        "2p5_total": len(e25) == 24,
    }
    out = {"ok": all(checks.values()), "checks": checks,
           "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (EV / "event_pairs.csv",
                                EV / "event_pairs_2p5pct.csv",
                                EV / "event_pairs_contingency_5pct.csv")}}
    (EV / "independent_verification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
