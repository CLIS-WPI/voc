"""Phase 3 baseline reproduction: recompute the historical held-out horizon table from raw records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase2 as P
from . import phase2_grid as G
from . import phase3 as P3


def stage_historical(root: Path, workers: int = 0) -> dict[str, Any]:
    """Recompute failures, discordance and paired intervals for no-cue, H200 and H316 (held-out TD)."""
    th = G.load_freeze(root)["thresholds"]["TASK_DRIVEN"]
    base = G.compact(root, G.baseline_cell("TASK_DRIVEN", "dev_heldout_td", 0.05))
    d200 = G.compact(root, G.td_cell("dev_heldout_td", 0.05, 0))
    d316 = G.compact(root, G.td_cell("dev_heldout_td", 0.05, 0, 316))
    pa = G.per_world(base, "A", th[G.ARM_A.group], 200.0)
    p200 = G.per_world(d200, "B", th[G.ARM_B.group], 200.0)
    p316 = G.per_world(d316, "B", th[G.ARM_B.group], 200.0)
    idx = G.boot_index(len(base["seeds"]), 10_000)
    out: dict[str, Any] = {"source": "artifacts/phase2-20261212/grid/TASK_DRIVEN (raw per-world looks, rescored)",
                           "worlds": len(base["seeds"]), "unavailable_inputs": []}
    rows = []
    for name, (x, y) in {"H316_vs_nocue": (pa, p316), "H200_vs_nocue": (pa, p200), "H316_vs_H200": (p200, p316)}.items():
        v, boot, d = G.v_samples(x, y, idx)
        lo, hi = G.pointwise(boot)
        rows.append({"contrast": name, "events": d["events"], "fail_comparator": round(d["p_fail_A"] * d["events"]),
                     "fail_candidate": round(d["p_fail_B"] * d["events"]), "wins": d["n_A_fail_B_succeed"],
                     "losses": d["n_A_succeed_B_fail"], "net": d["net_events_B_over_A"],
                     "V_pp": v, "ci95_low": lo, "ci95_high": hi, "ci_method": "paired world bootstrap (10000), ratio recomputed"})
    out["rows"] = rows
    expect = {"events": 175, "nocue_fail": 97, "H200_fail": 98, "H316_fail": 83, "H316_vs_nocue": (34, 20)}
    got = {"events": rows[0]["events"], "nocue_fail": rows[0]["fail_comparator"], "H200_fail": rows[1]["fail_candidate"],
           "H316_fail": rows[0]["fail_candidate"], "H316_vs_nocue": (rows[0]["wins"], rows[0]["losses"])}
    out["expected"] = {k: list(v) if isinstance(v, tuple) else v for k, v in expect.items()}
    out["recomputed"] = {k: list(v) if isinstance(v, tuple) else v for k, v in got.items()}
    out["match"] = got == expect
    P3.csv_out(root / P3.EVID / "baseline" / "historical_heldout_recompute.csv", rows)
    S._write(root / P3.EVID / "baseline" / "historical_heldout_recompute.json", out)
    return out


def _onsets(seed: int) -> dict[str, Any]:
    from .events import generate_world
    cfg = S.arm_config(Path("."), S.Arm("B", "glrt_uniform", True), "TASK_DRIVEN", None, 0.05, None)
    w = generate_world(int(seed), cfg, "useful")
    warm = int(cfg["study"]["warmup_s"] * 1e9)
    return {"seed": seed, "onsets_ms": [round(e["onset_ns"] / 1e6, 1) for e in w.events
                                       if warm <= e["onset_ns"] and e["end_ns"] <= w.duration_ns],
            "n_events": len(w.events)}


def stage_clock_audit(root: Path, workers: int = 56) -> dict[str, Any]:
    """Generator audit on a historical cohort (no detector, no scheduler): where do onsets fall in absolute time?"""
    from concurrent.futures import ProcessPoolExecutor
    seeds = P.seeds("dev_heldout_td")
    with ProcessPoolExecutor(max_workers=min(workers, 32)) as pool:
        rows = list(pool.map(_onsets, seeds, chunksize=4))
    first = [r["onsets_ms"][0] for r in rows if r["onsets_ms"]]
    allo = [o for r in rows for o in r["onsets_ms"]]
    hist = np.histogram(allo, bins=np.arange(2000, 41000, 500))[0].tolist()
    near3 = [o for o in allo if 3000 <= o <= 3500]
    out = {"cohort": "dev_heldout_td (historical, generator only)", "worlds": len(rows), "eligible_events": len(allo),
           "events_per_world_mean": len(allo) / len(rows), "worlds_without_event": sum(1 for r in rows if not r["onsets_ms"]),
           "events_with_onset_in_[3.0,3.5)s": len(near3), "fraction_in_[3.0,3.5)s": len(near3) / max(len(allo), 1),
           "onset_ms_quantiles(0,5,25,50,75,95,100)": [float(np.percentile(allo, q)) for q in (0, 5, 25, 50, 75, 95, 100)],
           "hist_500ms_bins_from_2s": hist}
    S._write(root / P3.EVID / "baseline" / "clock_audit_generator.json", out)
    return out
