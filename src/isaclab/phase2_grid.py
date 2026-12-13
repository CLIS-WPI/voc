"""Phase 2, section 3 and 4: lead x reliability grid, slices, value surface and boundary model.

Design (frozen in `primary_freeze.json` before any evaluation world is read):

* production detector (Gate A: no compensation), uniform sampling, 10 dB, 200 ms deadline, 5% cap;
* A  = cue disabled; B = scheduling-only cues (horizon placement, cooldown 0); S = sham cues
  (the forecast of 2 s earlier, same placement rule); sensing-only frontier = A plus the
  prespecified maximum-gap curve P0..P360 (cue-independent, so computed once per cohort);
* one threshold per calibration group, calibrated on fresh worlds, shared by A, B and S;
* cells differ only in traffic parameters (lead, delivery probability, false-cue multiplier,
  added delay) or in budget / deadline. A cell is a set of per-world runs of B and S; A and
  the frontier come from the baseline cell of the same cohort, mode and cap.

Alarms never feed back into scheduling, so every stored run is rescored at any threshold and
any deadline without re-running the engine.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import integration_study as S
from . import lead_audit as LA
from . import phase2 as P

LEADS_MS = (-100, -50, 0, 25, 50, 75, 100, 125, 150, 200, 250)
RELIABILITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
DELAYS_MS = (0, 25, 50, 100)
FALSE_MULTS = (0.0, 1.0, 2.0)
CAPS = (0.025, 0.05)
DEADLINES_MS = (100.0, 200.0, 300.0)
BASE_LEAD, BASE_REL = 150.0, 1.0           # nominal stream (the v2 equivalent of the legacy default)
CAL_TARGET_UB = P.CAL_TARGET_UB
GRID = Path("grid")

ARM_A = S.Arm("A", "glrt_uniform", False)
ARM_B = S.Arm("B", "glrt_uniform", True, placement="horizon", cooldown_ms=0.0)
ARM_S = S.Arm("S", "glrt_uniform", True, sham=True, placement="horizon", cooldown_ms=0.0, role="sham")
FRONTIER = [a for a in S.sensing_candidates() if a.id != "A"]          # P0..P360
SENSING = [ARM_A] + FRONTIER
ASSISTED = [ARM_B, ARM_S]
ALL_ARMS = SENSING + ASSISTED


@dataclass(frozen=True)
class Cell:
    name: str
    mode: str = "CONTROLLED_CUE"
    cohort: str = "dev_primary"
    budget: float = 0.05
    traffic: tuple = ()                 # (key, value) pairs
    role: str = "assisted"              # "assisted" (B,S) | "baseline" (A + frontier)
    tuned: bool = False                 # ablation: placement horizon set to the true lead of the cell
    horizon_ms: float | None = None     # explicit placement-horizon override (task-driven horizon sweep)

    @property
    def extra(self) -> dict[str, Any]:
        if self.mode == "CONTROLLED_CUE":
            tr = {"stream_version": 2, **dict(self.traffic)}
        else:
            tr = dict(self.traffic)         # task-driven keeps the legacy stream
        return {"traffic": tr}

    @property
    def arms(self) -> list[S.Arm]:
        if self.role == "baseline":
            return SENSING
        if self.horizon_ms is not None:
            return [replace(a, horizon_ms=float(self.horizon_ms)) for a in ASSISTED]
        if self.tuned:
            # the look STARTS at the nominal onset: cue time + lead (the look is 66 ms long)
            h = max(0.0, float(dict(self.traffic)["lead_ms"])) + 66.0
            return [replace(a, horizon_ms=h) for a in ASSISTED]
        return ASSISTED


def cell_name(mode: str, cohort: str, cap: float, lead=None, rel=None, fm=None, delay=None, tuned=False) -> str:
    parts = [("CC" if mode == "CONTROLLED_CUE" else "TD"), cohort, f"cap{cap * 100:g}"]
    if lead is not None:
        parts.append(f"L{lead:g}")
    if rel is not None:
        parts.append(f"R{rel:g}")
    if fm is not None:
        parts.append(f"F{fm:g}")
    if delay is not None:
        parts.append(f"D{delay:g}")
    if tuned:
        parts.append("tunedstart")
    return "_".join(parts)


def cc_cell(cohort: str, cap: float, lead: float, rel: float, fm: float = 1.0, tuned: bool = False) -> Cell:
    return Cell(cell_name("CONTROLLED_CUE", cohort, cap, lead, rel, fm, tuned=tuned), "CONTROLLED_CUE", cohort, cap,
                (("lead_ms", float(lead)), ("cue_reliability", float(rel)), ("false_cue_multiplier", float(fm))),
                tuned=tuned)


def baseline_cell(mode: str, cohort: str, cap: float) -> Cell:
    return Cell(cell_name(mode, cohort, cap) + "_baseline", mode, cohort, cap, (), "baseline")


def td_cell(cohort: str, cap: float, delay: float, horizon: float | None = None) -> Cell:
    nm = cell_name("TASK_DRIVEN", cohort, cap, delay=delay) + ("" if horizon is None else f"_H{horizon:g}")
    return Cell(nm, "TASK_DRIVEN", cohort, cap, (("added_delay_ms", float(delay)),), horizon_ms=horizon)


# ------------------------------------------------------------------ running and storage

def _raw(root: Path) -> Path:
    return root / P.RAW / GRID


def run_cell(root: Path, state: dict, cell: Cell, th: dict[str, float] | None, workers: int) -> list[dict]:
    th = th or {a.group: 3.0 for a in cell.arms}     # placeholder: alarms never alter scheduling
    return S.run_cohort(P.seeds(cell.cohort), cell.arms, th, _raw(root) / cell.mode / cell.name, workers,
                        cell.budget, state, extra=cell.extra)


def states(root: Path) -> dict[str, dict]:
    return {"CONTROLLED_CUE": P.make_state(root, "CONTROLLED_CUE"),
            "TASK_DRIVEN": P.make_state(root, "TASK_DRIVEN", extra={})}


def calibrate(root: Path, st: dict, mode: str, workers: int) -> dict[str, Any]:
    """One threshold per calibration group on fresh worlds (events + event-free), frozen."""
    cal = "threshold_calibration" if mode == "CONTROLLED_CUE" else "td_calibration"
    stat = "stationary_cal_primary" if mode == "CONTROLLED_CUE" else "td_stationary_calibration"
    arms = ALL_ARMS
    rows: list[dict] = []
    for cohort, stationary in ((cal, False), (stat, True)):
        extra = P.merge(Cell("x", mode).extra, P.STATIONARY if stationary else {})
        th = {a.group: 3.0 for a in arms}
        rows += S.run_cohort(P.seeds(cohort), arms, th,
                             _raw(root) / mode / f"calibration_{cohort}", workers, 0.05, st, extra=extra)
    worlds = {r["seed"]: P._proxy_world(r) for r in rows}
    per = {a.id: S.fit_threshold(rows, a.id, worlds, 200.0, 2.0, target=CAL_TARGET_UB) for a in arms}
    groups: dict[str, list[str]] = {}
    for a in arms:
        groups.setdefault(a.group, []).append(a.id)
    thr = {}
    for g, ids in groups.items():
        vals = [per[i]["threshold"] for i in ids]
        thr[g] = None if any(v is None for v in vals) else float(max(vals))
    return {"mode": mode, "thresholds": thr, "per_arm": per, "calibration_worlds": len(rows)}


def freeze(root: Path, workers: int = 56) -> dict[str, Any]:
    P.assert_fresh()
    st = states(root)
    out = root / P.EVID / "primary_freeze.json"
    cells = {
        "lead_sweep": [cc_cell("dev_primary", 0.05, L, 1.0).name for L in LEADS_MS],
        "grid": [cc_cell("dev_primary", 0.05, L, R).name for L in LEADS_MS for R in RELIABILITIES],
    }
    frozen = {"protocol": P.PROTOCOL_VERSION, "source_sha": os.environ.get("ISAC_SOURCE_SHA", ""),
              "source_tree_hash": os.environ.get("ISAC_TREE_HASH", ""),
              "model_hash": {m: s["model_hash"] for m, s in st.items()},
              "detector": "production GLRT, compensation none (Gate A)",
              "arms": {a.id: a.__dict__ for a in ALL_ARMS},
              "calibration_target_ub95_per_min": CAL_TARGET_UB,
              "primary": {"snr_db": 10, "deadline_ms": 200, "cap": 0.05, "worlds": len(P.seeds("dev_primary"))},
              "grids": {"leads_ms": LEADS_MS, "reliabilities": RELIABILITIES, "delays_ms": DELAYS_MS,
                        "false_multipliers": FALSE_MULTS, "caps": CAPS, "deadlines_ms": DEADLINES_MS},
              "cohorts": {k: list(v) for k, v in P.SEEDS.items()},
              "cells": cells,
              "qualification": {"fa": "both A and B: UB95 <= 1 per valid idle minute (Garwood and world-cluster bootstrap)",
                                "cost_matching": "|dCost| <= 0.1 pp AND <= 5% relative, else sensing-only frontier inside overlap",
                                "bands": "simultaneous 95% paired world-bootstrap sup-t band over the primary grid",
                                "bootstrap": 10000},
              "thresholds": {}}
    for mode in ("CONTROLLED_CUE", "TASK_DRIVEN"):
        c = calibrate(root, st[mode], mode, workers)
        frozen["thresholds"][mode] = c["thresholds"]
        frozen.setdefault("calibration", {})[mode] = {"per_arm": c["per_arm"], "worlds": c["calibration_worlds"]}
    S._write(out, frozen)
    (out.parent / "primary_freeze.sha256").write_text(P.sha_json(frozen) + "\n")
    return frozen


def load_freeze(root: Path) -> dict[str, Any]:
    return json.loads((root / P.EVID / "primary_freeze.json").read_text())


# --------------------------------------------------------------------- reductions

def _read(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def compact(root: Path, cell: Cell, rows: list[dict] | None = None) -> dict[str, Any]:
    """Per-cell compact record: everything needed to rescore at any threshold or deadline."""
    cache = _raw(root) / cell.mode / cell.name / "compact.json.gz"
    if cache.exists():
        return _read(cache)
    if rows is None:
        d = _raw(root) / cell.mode / cell.name
        rows = [_read(d / f"seed_{s}.json.gz") for s in P.seeds(cell.cohort)]
    rec: dict[str, Any] = {"cell": cell.name, "seeds": [], "events": {}, "duration_ns": None, "arms": {},
                           "audit": {}, "bursts": {}}
    for r in rows:
        s = str(r["seed"])
        rec["seeds"].append(r["seed"])
        rec["events"][s] = [[e["onset_ns"], e["end_ns"]] for e in r["events"]]
        rec["duration_ns"] = r["duration_ns"]
        for a, o in r["arms"].items():
            d = rec["arms"].setdefault(a, {})
            sch = o["scheduler"]
            d[s] = {"looks": [[x[0], x[1]] for x in o["looks"]],
                    "realized": sch["realized_fraction"], "granted": sch["granted_fraction"],
                    "requested": sch["requested"], "n_slots": sch["n_slots"],
                    "infeasible": o["counters"]["n_infeasible_proposals"]}
        if cell.role == "assisted":
            for a in ("B", "S"):
                if a not in r["arms"]:
                    continue
                ev, st = LA.arm_event_rows(r["cue_rows"], r["false_bursts"], a, True, a == "S",
                                           r["arms"][a], r["deadline_ns"], r["seed"])
                keep = ("event_index", "input_lead_ns", "actionable_lead_ns", "placement_lead_ns", "path",
                        "cue_timing", "n_assoc_packets", "trigger_time_ns", "granted_samples")
                rec["audit"].setdefault(a, {})[s] = {
                    "events": [{k: x[k] for k in keep} for x in ev],
                    "triggers": [{"t": x["trigger_time_ns"], "assoc": x["associated_event_index"],
                                  "outcome": x["outcome"], "granted": x["granted"]} for x in st]}
            rec["bursts"][s] = [b["kind"] for b in r["bursts"]]
    S._atomic_gz(cache, rec)
    return rec


_PW: dict = {}


def per_world(rec: dict, arm: str, th: float, deadline_ms: float) -> list[dict]:
    key = (rec["cell"], arm, round(float(th), 9), float(deadline_ms))
    if key in _PW:
        return _PW[key]
    out = []
    for s in rec["seeds"]:
        sk = str(s)
        row = {"events": [{"onset_ns": a, "end_ns": b} for a, b in rec["events"][sk]],
               "duration_ns": rec["duration_ns"], "seed": s,
               "arms": {arm: {"looks": rec["arms"][arm][sk]["looks"]}}}
        pw = P.rescore(row, arm, th, deadline_ms)
        c = rec["arms"][arm][sk]
        pw.update({"realized": c["realized"], "granted": c["granted"], "infeasible": c["infeasible"]})
        out.append(pw)
    _PW[key] = out
    return out


def vec(pw: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([r["eligible"] for r in pw], float), np.array([r["timely"] for r in pw], float))


def boot_index(n: int, b: int = 10_000, seed: int = 20261212) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def v_samples(pw_a: list[dict], pw_b: list[dict], idx: np.ndarray) -> tuple[float, np.ndarray, dict]:
    """V_pp = 100 (P_fail,A - P_fail,B), observed and bootstrap (ratios recomputed per replicate)."""
    ea, ta = vec(pw_a)
    eb, tb = vec(pw_b)
    assert (ea == eb).all(), "arms must score the same eligible events"
    pa = 1 - ta.sum() / ea.sum()
    pb = 1 - tb.sum() / eb.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = 100.0 * ((1 - ta[idx].sum(1) / ea[idx].sum(1)) - (1 - tb[idx].sum(1) / eb[idx].sum(1)))
    # V = (n10 - n01) / N with n10 = (A fails, B succeeds) and n01 = (A succeeds, B fails).
    net = float((tb - ta).sum())
    n10 = n01 = 0
    for ra, rb in zip(pw_a, pw_b):
        sa, sb = set(ra["timely_idx"]), set(rb["timely_idx"])
        n10 += len(sb - sa)
        n01 += len(sa - sb)
    assert n10 - n01 == int(net), "discordance identity"
    return 100.0 * (pa - pb), boot, {"events": int(ea.sum()), "p_fail_A": pa, "p_fail_B": pb,
                                    "net_events_B_over_A": net,
                                     "n_A_fail_B_succeed": n10, "n_A_succeed_B_fail": n01}


def sup_t_band(estimates: np.ndarray, boots: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray, float]:
    """Simultaneous band: estimates (k,), boots (k, B). Uses the max studentized deviation."""
    ok = np.isfinite(boots).all(0)
    bt = boots[:, ok]
    se = bt.std(1, ddof=1)
    se = np.where(se > 0, se, np.nan)
    dev = np.nanmax(np.abs(bt - estimates[:, None]) / se[:, None], axis=0)
    c = float(np.quantile(dev, level))
    return estimates - c * se, estimates + c * se, c


def pointwise(boot: np.ndarray) -> tuple[float, float]:
    b = boot[np.isfinite(boot)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def manipulation(rec: dict, th: float, deadline_ms: float) -> dict[str, Any]:
    """Achieved lead, recall, precision, false triggers per idle minute for arm B."""
    ev = [e for s in rec["seeds"] for e in rec["audit"]["B"][str(s)]["events"]]
    trig = [t for s in rec["seeds"] for t in rec["audit"]["B"][str(s)]["triggers"]]
    idle_min = sum(r["idle_s"] for r in per_world(rec, "B", th, deadline_ms)) / 60.0
    n = len(ev)
    cued = [e for e in ev if e["n_assoc_packets"] > 0]
    lead = np.array([e["input_lead_ns"] / 1e6 for e in cued]) if cued else np.array([])
    trig_ev = [e for e in ev if e["trigger_time_ns"] is not None]
    unmatched = [t for t in trig if t["assoc"] is None]
    out = {"events": n, "events_with_cue": len(cued), "missing_fraction": 1 - len(cued) / n if n else None,
           "late_cues": sum(1 for e in cued if e["input_lead_ns"] < 0),
           "input_lead_ms_median": float(np.median(lead)) if lead.size else None,
           "input_lead_ms_p10": float(np.percentile(lead, 10)) if lead.size else None,
           "input_lead_ms_p90": float(np.percentile(lead, 90)) if lead.size else None,
           "event_recall_triggered": len(trig_ev) / n if n else None,
           "triggers": len(trig), "triggers_matched": len(trig) - len(unmatched),
           "precision_matched": (len(trig) - len(unmatched)) / len(trig) if trig else None,
           "false_triggers_per_idle_min": len(unmatched) / idle_min if idle_min > 0 else None,
           "idle_min": idle_min}
    for p in LA.PATH_ORDER:
        out[f"path_{p}"] = sum(1 for e in ev if e["path"] == p)
    return out


def exposure_stats(pw: list[dict]) -> dict[str, Any]:
    return P.fa_stats(pw)


def cell_summary(root: Path, cell: Cell, base: dict, th: dict[str, float], deadline_ms: float, idx: np.ndarray) -> dict:
    """Everything one grid cell contributes to the value surface, at the frozen threshold."""
    rec = compact(root, cell)
    g = ARM_B.group
    thr = th[g]
    pw_a = per_world(base, "A", thr, deadline_ms)
    pw_b = per_world(rec, "B", thr, deadline_ms)
    pw_s = per_world(rec, "S", thr, deadline_ms)
    v, boot, info = v_samples(pw_a, pw_b, idx)
    vs, boot_s, info_s = v_samples(pw_a, pw_s, idx)
    cost_a = 100 * float(np.mean([r["realized"] for r in pw_a]))
    cost_b = 100 * float(np.mean([r["realized"] for r in pw_b]))
    fa_a, fa_b = exposure_stats(pw_a), exposure_stats(pw_b)
    lo, hi = pointwise(boot)
    return {"cell": cell.name, "mode": cell.mode, "cohort": cell.cohort, "cap": cell.budget,
            "deadline_ms": deadline_ms, **dict(cell.traffic),
            "V_pp": v, "V_ci95_low": lo, "V_ci95_high": hi, "boot": boot,
            "V_sham_pp": vs, "boot_sham": boot_s, **info,
            "cost_A_pct": cost_a, "cost_B_pct": cost_b, "cost_diff_pp": cost_b - cost_a,
            "cost_rel_diff": (cost_b - cost_a) / cost_a if cost_a else None,
            "cost_matched_direct": abs(cost_b - cost_a) <= 0.1 and (abs(cost_b - cost_a) <= 0.05 * cost_a),
            "granted_B_pct": 100 * float(np.mean([r["granted"] for r in pw_b])),
            "infeasible_proposals_B": int(sum(r["infeasible"] for r in pw_b)),
            "fa_A_rate": fa_a["rate_per_min"], "fa_A_ub": fa_a["ub95_used_per_min"],
            "fa_B_rate": fa_b["rate_per_min"], "fa_B_ub": fa_b["ub95_used_per_min"],
            "fa_alarms_A": fa_a["alarms"], "fa_alarms_B": fa_b["alarms"], "idle_min": fa_b["idle_min"],
            "qualified_fa": bool(fa_a["ub95_used_per_min"] <= 1.0 and fa_b["ub95_used_per_min"] <= 1.0),
            **{f"manip_{k}": v_ for k, v_ in manipulation(rec, thr, deadline_ms).items()}}


# ------------------------------------------------------------------------- cell lists

def cells_for(stage: str) -> list[Cell]:
    pc, cap = "dev_primary", 0.05
    if stage == "baseline":
        return [baseline_cell("CONTROLLED_CUE", pc, cap), baseline_cell("CONTROLLED_CUE", pc, 0.025),
                baseline_cell("TASK_DRIVEN", "dev_task_driven", cap)]
    if stage == "pilot":      # small reliability slice, development pilot cohort
        out = [baseline_cell("CONTROLLED_CUE", "dev_pilot", cap)]
        out += [cc_cell("dev_pilot", cap, L, R) for L in (50, 150) for R in (0.25, 0.5, 0.75, 1.0)]
        out += [cc_cell("dev_pilot", cap, L, 1.0) for L in (0, 100, 250)]
        return out
    if stage == "lead_sweep":
        return [cc_cell(pc, cap, L, 1.0) for L in LEADS_MS]
    if stage == "grid":
        return [cc_cell(pc, cap, L, R) for L in LEADS_MS for R in RELIABILITIES]
    if stage == "fa_slice":
        return [cc_cell(pc, cap, L, 1.0, fm) for L in (50, 150) for fm in FALSE_MULTS]
    if stage == "budget":
        return [cc_cell(pc, 0.025, L, R) for L in (0, 50, 100, 200) for R in (0.5, 1.0)]
    if stage == "tuned":      # ablation: placement horizon equal to the true lead
        return [cc_cell(pc, cap, L, R, 1.0, True) for L in LEADS_MS for R in (0.5, 1.0)]
    if stage == "td_horizon":     # development sweep of the placement horizon on the natural task-driven stream
        return [td_cell("dev_task_driven", cap, 0, h) for h in TD_HORIZONS_MS]
    if stage == "taskdriven":
        return [td_cell("dev_task_driven", cap, d) for d in DELAYS_MS]
    raise ValueError(stage)


def run_stage(root: Path, stage: str, workers: int = 56) -> dict[str, Any]:
    P.assert_fresh()
    fz = load_freeze(root)
    st = states(root)
    for m, s in st.items():
        if s["model_hash"] != fz["model_hash"][m]:
            raise RuntimeError("model changed since the freeze")
    done = []
    for cell in cells_for(stage):
        rows = run_cell(root, st[cell.mode], cell, None, workers)
        compact(root, cell, rows)
        done.append(cell.name)
    return {"stage": stage, "cells": done}


# ---------------------------------------------------------------------------- reduction

def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    S._csv(path, rows)


def _flat(summ: dict) -> dict:
    return {k: v for k, v in summ.items() if k not in ("boot", "boot_sham")}


def _th(root: Path, mode: str) -> dict[str, float]:
    return load_freeze(root)["thresholds"][mode]


def frontier_gap(base: dict, recs: dict[str, dict], th: dict[str, float], deadline_ms: float,
                 b: int = 10_000) -> dict[str, dict]:
    """Assisted-minus-sensing difference at equal realized cost, per cell (overlap only)."""
    pwa = {a.id: per_world(base, a.id, th[a.group], deadline_ms) for a in SENSING}
    worlds = [{} for _ in base["seeds"]]
    for aid, pw in pwa.items():
        for w, r in zip(worlds, pw):
            w[f"{aid}_eligible"], w[f"{aid}_timely"], w[f"{aid}_used_slot_fraction"] = \
                r["eligible"], r["timely"], r["realized"]
    ids = []
    for name, rec in recs.items():
        pw = per_world(rec, "B", th[ARM_B.group], deadline_ms)
        for w, r in zip(worlds, pw):
            w[f"{name}_eligible"], w[f"{name}_timely"], w[f"{name}_used_slot_fraction"] = \
                r["eligible"], r["timely"], r["realized"]
        ids.append(name)
    res = S.interpolated_gap(worlds, ids, [a.id for a in SENSING], b, 20261212)
    return {r["assisted"]: r for r in res}


def classify_cell(lo: float, hi: float, qualified: bool, infeasible: bool) -> str:
    if infeasible:
        return "infeasible"
    if not qualified:
        return "unqualified"
    if lo > 0:
        return "supported_benefit"
    if hi < 0:
        return "supported_harm"
    return "unresolved"


def surface(root: Path, cells: list[Cell], base: dict, deadline_ms: float, idx: np.ndarray,
            simultaneous: bool = True) -> list[dict]:
    th = _th(root, cells[0].mode)
    summ = [cell_summary(root, c, base, th, deadline_ms, idx) for c in cells]
    recs = {c.name: compact(root, c) for c in cells}
    fg = frontier_gap(base, recs, th, deadline_ms)
    est = np.array([s["V_pp"] for s in summ])
    boots = np.vstack([s["boot"] for s in summ])
    lo, hi, crit = sup_t_band(est, boots)
    rows = []
    for s, l, h, c in zip(summ, lo, hi, cells):
        f = fg.get(c.name, {})
        r = _flat(s)
        r.update({"sup_t_low": float(l), "sup_t_high": float(h), "sup_t_crit": crit,
                  "frontier_status": f.get("status"),
                  "frontier_cost_pct": f.get("realized_cost_pct"),
                  "V_vs_frontier_pp": -f["difference_pp"] if "difference_pp" in f else None,
                  "V_vs_frontier_ci_low": -f["ci95_pp"][1] if f.get("ci95_pp") else None,
                  "V_vs_frontier_ci_high": -f["ci95_pp"][0] if f.get("ci95_pp") else None,
                  "V_sham_pp": s["V_sham_pp"]})
        infeasible = s["cost_B_pct"] > 100 * c.budget * 1.02
        r["class_direct"] = classify_cell(float(l), float(h), s["qualified_fa"], infeasible)
        r["class_pointwise"] = classify_cell(s["V_ci95_low"], s["V_ci95_high"], s["qualified_fa"], infeasible)
        rows.append(r)
    return rows


def event_rows(root: Path, cells: list[Cell], base: dict, deadline_ms: float) -> list[dict]:
    th = _th(root, cells[0].mode)
    pa = per_world(base, "A", th[ARM_A.group], deadline_ms)
    out = []
    for c in cells:
        rec = compact(root, c)
        pb = per_world(rec, "B", th[ARM_B.group], deadline_ms)
        for ra, rb, s in zip(pa, pb, rec["seeds"]):
            ta, tb = set(ra["timely_idx"]), set(rb["timely_idx"])
            ev = {e["event_index"]: e for e in rec["audit"]["B"][str(s)]["events"]}
            for i, e in sorted(ev.items()):
                out.append({"cell": c.name, "seed": s, "event_index": i,
                            "A_timely": int(i in ta), "B_timely": int(i in tb),
                            "input_lead_ms": None if e["input_lead_ns"] is None else e["input_lead_ns"] / 1e6,
                            "actionable_lead_ms": None if e["actionable_lead_ns"] is None else e["actionable_lead_ns"] / 1e6,
                            "placement_lead_ms": None if e["placement_lead_ns"] is None else e["placement_lead_ns"] / 1e6,
                            "path": e["path"], "cue_timing": e["cue_timing"], "n_assoc_packets": e["n_assoc_packets"]})
    return out


def world_rows(root: Path, cells: list[Cell], base: dict, deadline_ms: float) -> list[dict]:
    th = _th(root, cells[0].mode)
    out = []
    for c in cells:
        rec = compact(root, c)
        for arm, b in (("A", base), ("B", rec), ("S", rec)):
            t = th[(ARM_A if arm == "A" else ARM_B).group]
            for r in per_world(b, arm, t, deadline_ms):
                out.append({"cell": c.name, "arm": arm, "seed": r["seed"], "eligible": r["eligible"],
                            "timely": r["timely"], "late": r["late"], "missed": r["missed"],
                            "false_alarms": r["false_alarms"], "idle_s": r["idle_s"],
                            "realized_fraction": r["realized"], "granted_fraction": r["granted"]})
    return out


def invariants(root: Path, cells: list[Cell]) -> dict[str, Any]:
    """Consumer-side checks before the grid is filled."""
    raw = _raw(root)
    res: dict[str, Any] = {"cells": len(cells)}
    seeds = P.seeds(cells[0].cohort)
    phys = {}
    for c in cells:
        d = raw / c.mode / c.name
        phys[c.name] = [_read(d / f"seed_{s}.json.gz").get("physical_hash") for s in seeds]
    ref = next(iter(phys.values()))
    res["physical_hash_identical_across_cells"] = all(v == ref for v in phys.values())
    res["physical_hash_missing"] = any(h is None for h in ref)
    # ledger: no arm exceeds its cap; A never cued
    th = _th(root, cells[0].mode)
    res["max_realized_cost_pct"] = {}
    for c in cells:
        rec = compact(root, c)
        for a in rec["arms"]:
            m = max(v["realized"] for v in rec["arms"][a].values())
            res["max_realized_cost_pct"][f"{c.name}:{a}"] = 100 * m
    res["cap_violations"] = [k for k, v in res["max_realized_cost_pct"].items()
                             if v > 100 * next(c.budget for c in cells if c.name == k.split(":")[0]) + 1e-6]
    res["max_realized_cost_pct"] = max(res["max_realized_cost_pct"].values())
    # at R = 0 nothing is triggered; looks of B equal those of a cue-free arm
    return res


def stage_pilot_report(root: Path, workers: int = 0) -> dict[str, Any]:
    cohort = "dev_pilot"
    cells = [c for c in cells_for("pilot") if c.role == "assisted"]
    base = compact(root, baseline_cell("CONTROLLED_CUE", cohort, 0.05))
    idx = boot_index(len(base["seeds"]), 2000)
    rows = surface(root, cells, base, 200.0, idx)
    # (pilot: bootstrap only 2000 replicates; outcomes are not used to choose design values)
    out = root / P.EVID / "pilot"
    _write_csv(out / "pilot_surface.csv", rows)
    inv = invariants(root, cells + [baseline_cell("CONTROLLED_CUE", cohort, 0.05)])
    S._write(out / "pilot_invariants.json", inv)
    keep = ("cell", "V_pp", "V_ci95_low", "V_ci95_high", "V_vs_frontier_pp", "cost_diff_pp",
            "manip_input_lead_ms_median", "manip_missing_fraction", "manip_event_recall_triggered",
            "manip_late_cues", "V_sham_pp", "fa_B_ub", "class_pointwise")
    return {"invariants": inv, "rows": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                         if k in keep} for r in rows]}


def audit_events(rec: dict, timely_b: dict[str, set]) -> list[dict]:
    """Lead-audit event rows (ns) of arm B for one cell, with the final outcome attached."""
    out = []
    for s in rec["seeds"]:
        for e in rec["audit"]["B"][str(s)]["events"]:
            out.append({**e, "seed": s, "timely": e["event_index"] in timely_b[str(s)]})
    return out


def cell_audit(root: Path, cell: Cell, th: dict[str, float], deadline_ms: float) -> tuple[list[dict], list[dict]]:
    rec = compact(root, cell)
    pb = per_world(rec, "B", th[ARM_B.group], deadline_ms)
    tb = {str(r["seed"]): set(r["timely_idx"]) for r in pb}
    return audit_events(rec, tb), [{**t, "seed": s} for s in rec["seeds"] for t in rec["audit"]["B"][str(s)]["triggers"]]


def lead_tables(root: Path, cells: list[Cell], deadline_ms: float = 200.0) -> tuple[list[dict], list[dict], list[dict]]:
    th = _th(root, cells[0].mode)
    avail, funnel, stream = [], [], []
    for c in cells:
        ev, trig = cell_audit(root, c, th, deadline_ms)
        for key in ("input_lead_ns", "actionable_lead_ns", "placement_lead_ns"):
            for r in LA.lead_availability(ev, key):
                avail.append({"cell": c.name, **r})
        funnel.append({"cell": c.name, **LA.path_counts(ev)})
        stream += [{"cell": c.name, **t} for t in trig]
    return avail, funnel, stream


def cost_failure(root: Path, base: dict, cells: list[Cell], deadline_ms: float, idx: np.ndarray) -> list[dict]:
    th = _th(root, cells[0].mode if cells else base_mode(base))
    rows = []

    def one(rec, arm, label, group):
        pw = per_world(rec, arm, th[group], deadline_ms)
        e, t = vec(pw)
        cost = np.array([r["realized"] for r in pw])
        with np.errstate(divide="ignore", invalid="ignore"):
            fb = 100 * (1 - t[idx].sum(1) / e[idx].sum(1))
        lo, hi = pointwise(fb)
        rows.append({"cell": rec["cell"], "arm": label, "cost_pct": 100 * cost.mean(),
                     "p_fail_pct": 100 * (1 - t.sum() / e.sum()), "p_fail_ci_low": lo, "p_fail_ci_high": hi,
                     "events": int(e.sum())})

    for a in SENSING:
        one(base, a.id, a.id, a.group)
    for c in cells:
        one(compact(root, c), "B", "B@" + c.name, ARM_B.group)
    return rows


def base_mode(base: dict) -> str:
    return "TASK_DRIVEN" if "TD_" in base["cell"] else "CONTROLLED_CUE"


def _drop(rows: list[dict], *keys: str) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in keys} for r in rows]


def stage_reduce(root: Path, workers: int = 0) -> dict[str, Any]:
    out = root / P.EVID / "results"
    pc = "dev_primary"
    base5 = compact(root, baseline_cell("CONTROLLED_CUE", pc, 0.05))
    base25 = compact(root, baseline_cell("CONTROLLED_CUE", pc, 0.025))
    n = len(base5["seeds"])
    idx = boot_index(n, 10_000)
    summary: dict[str, Any] = {"bootstrap_replicates": 10_000, "worlds": n}

    grid = cells_for("grid")
    rows = surface(root, grid, base5, 200.0, idx)
    _write_csv(out / "value_surface_primary.csv", rows)
    summary["grid_classes"] = {k: sum(1 for r in rows if r["class_direct"] == k) for k in
                               ("supported_benefit", "supported_harm", "unresolved", "unqualified", "infeasible")}
    summary["sup_t_crit"] = rows[0]["sup_t_crit"]
    _write_csv(out / "manipulation_checks_primary.csv",
               [{k: v for k, v in r.items() if k in ("cell", "lead_ms", "cue_reliability", "false_cue_multiplier")
                 or k.startswith("manip_")} for r in rows])
    av, fu, st = lead_tables(root, grid)
    _write_csv(out / "lead_availability_by_cell.csv", av)
    _write_csv(out / "funnel_by_cell.csv", fu)
    _write_csv(out / "cue_stream_primary.csv", st)
    _write_csv(out / "per_world_primary.csv", world_rows(root, grid, base5, 200.0))
    _write_csv(out / "per_event_primary.csv", event_rows(root, grid, base5, 200.0))

    tuned = cells_for("tuned")
    trows = surface(root, tuned, base5, 200.0, idx)
    _write_csv(out / "value_surface_tuned_horizon_ablation.csv", trows)

    fa = cells_for("fa_slice")
    frows = surface(root, fa, base5, 200.0, idx)
    _write_csv(out / "false_trigger_slice.csv", frows)

    panel: list[dict] = []
    for cap, base in ((0.05, base5), (0.025, base25)):
        pcells = [cc_cell(pc, cap, L, R) for L in (0, 50, 100, 200) for R in (0.5, 1.0)]
        for d in DEADLINES_MS:
            for r in surface(root, pcells, base, d, idx):
                panel.append(r)
    _write_csv(out / "budget_deadline_panel.csv", panel)

    cf = cost_failure(root, base5, grid, 200.0, idx)
    cf += cost_failure(root, base25, [cc_cell(pc, 0.025, L, R) for L in (0, 50, 100, 200) for R in (0.5, 1.0)], 200.0, idx)
    _write_csv(out / "cost_failure_controlled.csv", cf)

    # task-driven
    tdb = compact(root, baseline_cell("TASK_DRIVEN", "dev_task_driven", 0.05))
    tcells = cells_for("taskdriven")
    tr = surface(root, tcells, tdb, 200.0, boot_index(len(tdb["seeds"]), 10_000))
    _write_csv(out / "task_driven_value.csv", tr)
    tav, tfu, tst = lead_tables(root, tcells)
    _write_csv(out / "task_driven_lead_availability.csv", tav)
    _write_csv(out / "task_driven_funnel.csv", tfu)
    _write_csv(out / "task_driven_cue_stream.csv", tst)
    _write_csv(out / "cost_failure_task_driven.csv", cost_failure(root, tdb, tcells, 200.0,
                                                               boot_index(len(tdb["seeds"]), 10_000)))
    _write_csv(out / "per_event_task_driven.csv", event_rows(root, tcells, tdb, 200.0))
    summary["task_driven"] = [{k: r[k] for k in ("cell", "V_pp", "V_ci95_low", "V_ci95_high", "class_pointwise",
                                                 "manip_input_lead_ms_median", "manip_missing_fraction")}
                              for r in tr]
    S._write(out / "reduce_summary.json", summary)
    return summary


# ------------------------------------------------------------------------- boundary model
#
# V_hat = b0 + 100 * R * pA * kappa^[cap = 2.5%] * G(L - (200 - D))
#   G(x) = a S((x-l1)/w) S((l2-x)/w) - c S((x-l2)/w) - c_lo S((l1-x)/w) S((x-l0)/w),  l0 = l1 - dl0,  S = logistic.
# pA is the observed cue-disabled failure probability of the SAME worlds at (D, cap) (a measured
# covariate of the baseline arm, never an outcome of B). a = fraction of A's failures averted on
# the plateau, [l1, l2] = the lead window in which the fixed look placement covers the onset
# (the look is placed 134-200 ms after the cue and completes ~D after onset), c = fraction of A's
# failures added by the schedule displacement when the cue is too early, b0 = effect with no cue.
# The deadline enters only through the shift (200 - D): a look finishing at a fixed delay after the
# cue meets a shorter deadline only for proportionally later onsets.

HELDOUT_LEADS = (-25, 10, 40, 90, 135, 175, 225)
HELDOUT_RELS = (0.4, 0.9)
HELDOUT_CAP25 = ((40, 0.9), (90, 0.9), (135, 0.9), (225, 0.9))
HELDOUT_TD_DELAYS = (0, 50, 100)
TD_HORIZONS_MS = (200.0, 266.0, 316.0, 366.0, 416.0)
PARAM_NAMES = ("a", "l1", "dw", "w", "c", "b0", "kappa", "c_lo", "dl0")
PARAM_BOUNDS = ((0.0, -200.0, 10.0, 3.0, 0.0, -5.0, 0.05, 0.0, 30.0), (1.5, 250.0, 400.0, 80.0, 1.5, 5.0, 3.0, 1.5, 300.0))
LOCKED_SIGNS = {"a": "+", "dw": "+", "w": "+", "c": "+", "c_lo": "+", "dl0": "+", "kappa": "+"}


def _S(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def G(x: np.ndarray, p: dict[str, float]) -> np.ndarray:
    l2 = p["l1"] + p["dw"]
    l0 = p["l1"] - p["dl0"]
    return (p["a"] * _S((x - p["l1"]) / p["w"]) * _S((l2 - x) / p["w"]) - p["c"] * _S((x - l2) / p["w"])
            - p["c_lo"] * _S((p["l1"] - x) / p["w"]) * _S((x - l0) / p["w"]))


def predict(p: dict[str, float], lead, rel, deadline, cap, p_fail_a):
    lead, rel, deadline, cap, pa = (np.asarray(v, float) for v in (lead, rel, deadline, cap, p_fail_a))
    kap = np.where(cap < 0.04, p["kappa"], 1.0)
    return p["b0"] + 100.0 * rel * pa * kap * G(lead - (200.0 - deadline), p)


def _points(root: Path) -> list[dict]:
    res = root / P.EVID / "results"
    pts = []
    for name in ("value_surface_primary.csv", "budget_deadline_panel.csv", "false_trigger_slice.csv"):
        for r in _read_csv(res / name):
            pts.append({"src": name, "cell": r["cell"], "lead": float(r["lead_ms"]), "rel": float(r["cue_reliability"]),
                        "fm": float(r.get("false_cue_multiplier", 1.0) or 1.0), "deadline": float(r["deadline_ms"]),
                        "cap": float(r["cap"]), "pA": float(r["p_fail_A"]), "V": float(r["V_pp"]),
                        "se": max((float(r["V_ci95_high"]) - float(r["V_ci95_low"])) / 3.92, 0.75)})
    return pts


def _read_csv(path: Path) -> list[dict]:
    import csv
    with path.open() as f:
        return list(csv.DictReader(f))


def fit_boundary(pts: list[dict], seed: int = 20261212) -> dict[str, Any]:
    from scipy.optimize import least_squares
    lead = np.array([p["lead"] for p in pts]); rel = np.array([p["rel"] for p in pts])
    dl = np.array([p["deadline"] for p in pts]); cap = np.array([p["cap"] for p in pts])
    pa = np.array([p["pA"] for p in pts]); v = np.array([p["V"] for p in pts]); se = np.array([p["se"] for p in pts])
    lo, hi = np.array(PARAM_BOUNDS[0]), np.array(PARAM_BOUNDS[1])

    def resid(x):
        p = dict(zip(PARAM_NAMES, x))
        return (predict(p, lead, rel, dl, cap, pa) - v) / se

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(60):
        x0 = lo + (hi - lo) * rng.random(len(lo))
        x0[1] = rng.uniform(-50, 120)
        x0[2] = rng.uniform(40, 200)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = dict(zip(PARAM_NAMES, (float(t) for t in best.x)))
    pred = predict(p, lead, rel, dl, cap, pa)
    return {"params": p, "chi2": float(2 * best.cost), "n": len(pts), "rmse_pp": float(np.sqrt(np.mean((pred - v) ** 2))),
            "pred": pred.tolist()}


def stage_lock(root: Path, workers: int = 0) -> dict[str, Any]:
    out = root / P.EVID / "results"
    pts = _points(root)
    fit = fit_boundary(pts)
    v = np.array([p["V"] for p in pts])
    const = float(v.mean())
    # leave-one-lead-out cross-validation on development points only
    leads = sorted({p["lead"] for p in pts})
    cv_err, cv_const = [], []
    for L in leads:
        tr = [p for p in pts if p["lead"] != L]
        te = [p for p in pts if p["lead"] == L]
        f = fit_boundary(tr)
        pr = predict(f["params"], [p["lead"] for p in te], [p["rel"] for p in te], [p["deadline"] for p in te],
                     [p["cap"] for p in te], [p["pA"] for p in te])
        vt = np.array([p["V"] for p in te])
        cv_err += list(pr - vt)
        cv_const += list(np.mean([p["V"] for p in tr]) - vt)
    lock = {"model": "b0 + 100 R pA kappa^[cap=2.5%] G(L-(200-D)); see phase2_grid.py", "params": fit["params"],
            "signs": LOCKED_SIGNS, "constant_baseline_pp": const,
            "dev_points": fit["n"], "dev_rmse_pp": fit["rmse_pp"],
            "dev_constant_rmse_pp": float(np.sqrt(np.mean((v - const) ** 2))),
            "loo_lead_cv_rmse_pp": float(np.sqrt(np.mean(np.square(cv_err)))),
            "loo_lead_cv_constant_rmse_pp": float(np.sqrt(np.mean(np.square(cv_const)))),
            "heldout_cells": {"controlled_cap5": [[L, R] for L in HELDOUT_LEADS for R in HELDOUT_RELS],
                              "controlled_cap2.5": [list(t) for t in HELDOUT_CAP25],
                              "deadlines_ms": list(DEADLINES_MS), "task_driven_delays_ms": list(HELDOUT_TD_DELAYS)},
            "heldout_cohorts": {"controlled": "dev_heldout", "task_driven": "dev_heldout_td"}}
    lock["lock_sha256"] = P.sha_json({k: v_ for k, v_ in lock.items()})
    pd = [{**p, "V_hat": h} for p, h in zip(pts, fit["pred"])]
    _write_csv(out / "boundary_model_dev_fit.csv", pd)
    S._write(out.parent / "boundary_lock.json", lock)
    return lock


def heldout_cells(kind: str) -> list[Cell]:
    if kind == "cc":
        hc = "dev_heldout"
        out = [baseline_cell("CONTROLLED_CUE", hc, 0.05), baseline_cell("CONTROLLED_CUE", hc, 0.025)]
        out += [cc_cell(hc, 0.05, L, R) for L in HELDOUT_LEADS for R in HELDOUT_RELS]
        out += [cc_cell(hc, 0.025, L, R) for L, R in HELDOUT_CAP25]
        return out
    out = [baseline_cell("TASK_DRIVEN", "dev_heldout_td", 0.05)]
    return out + [td_cell("dev_heldout_td", 0.05, d) for d in HELDOUT_TD_DELAYS]


def stage_heldout_run(root: Path, workers: int = 56) -> dict[str, Any]:
    """Runs the untouched validation worlds. Refuses unless the boundary model is locked and committed."""
    lock = json.loads((root / P.EVID / "boundary_lock.json").read_text())
    if lock.get("lock_sha256") != P.sha_json({k: v for k, v in lock.items() if k != "lock_sha256"}):
        raise RuntimeError("boundary lock does not verify")
    P.assert_fresh()
    fz = load_freeze(root)
    st = states(root)
    done = []
    for kind in ("cc", "td"):
        for cell in heldout_cells(kind):
            compact(root, cell, run_cell(root, st[cell.mode], cell, None, workers))
            done.append(cell.name)
    return {"cells": done}


def _td_predict(lock: dict, audit: list[dict], p_fail_a: float, deadline: float = 200.0) -> float:
    """Per-event application of the locked model: V = 100 pA * mean_i present_i * G(L_i)."""
    p = lock["params"]
    if not audit:
        return float("nan")
    g = [G(np.array(e["input_lead_ns"] / 1e6 - (200.0 - deadline)), p) if e["n_assoc_packets"] > 0 else 0.0 for e in audit]
    return p["b0"] + 100.0 * p_fail_a * float(np.mean(g))


def stage_heldout(root: Path, workers: int = 0) -> dict[str, Any]:
    out = root / P.EVID / "results"
    lock = json.loads((root / P.EVID / "boundary_lock.json").read_text())
    p = lock["params"]
    const = lock["constant_baseline_pp"]
    rows: list[dict] = []
    # controlled cue, three deadlines by rescoring
    base = {0.05: compact(root, baseline_cell("CONTROLLED_CUE", "dev_heldout", 0.05)),
            0.025: compact(root, baseline_cell("CONTROLLED_CUE", "dev_heldout", 0.025))}
    n = len(base[0.05]["seeds"])
    idx = boot_index(n, 10_000)
    cells5 = [cc_cell("dev_heldout", 0.05, L, R) for L in HELDOUT_LEADS for R in HELDOUT_RELS]
    cells25 = [cc_cell("dev_heldout", 0.025, L, R) for L, R in HELDOUT_CAP25]
    for cap, cells in ((0.05, cells5), (0.025, cells25)):
        for d in DEADLINES_MS:
            for r in surface(root, cells, base[cap], d, idx):
                pa = r["p_fail_A"]
                vh = float(predict(p, r["lead_ms"], r["cue_reliability"], d, cap, pa))
                rows.append({"kind": "controlled", **{k: r[k] for k in (
                    "cell", "cap", "deadline_ms", "lead_ms", "cue_reliability", "p_fail_A", "p_fail_B", "V_pp",
                    "V_ci95_low", "V_ci95_high", "sup_t_low", "sup_t_high", "class_direct", "class_pointwise",
                    "manip_input_lead_ms_median")}, "V_hat": vh, "V_const": const})
    # task-driven: per-event application of the locked model, using only cue provenance and A's failure
    tdb = compact(root, baseline_cell("TASK_DRIVEN", "dev_heldout_td", 0.05))
    tcells = [td_cell("dev_heldout_td", 0.05, d) for d in HELDOUT_TD_DELAYS]
    tth = _th(root, "TASK_DRIVEN")
    for r, c in zip(surface(root, tcells, tdb, 200.0, boot_index(len(tdb["seeds"]), 10_000)), tcells):
        ev, _ = cell_audit(root, c, tth, 200.0)
        rows.append({"kind": "task_driven", **{k: r[k] for k in (
            "cell", "cap", "deadline_ms", "p_fail_A", "p_fail_B", "V_pp", "V_ci95_low", "V_ci95_high",
            "class_pointwise", "manip_input_lead_ms_median")},
            "V_hat": _td_predict(lock, ev, r["p_fail_A"]), "V_const": const})
    _write_csv(out / "boundary_heldout_eval.csv", rows)

    def metrics(sub: list[dict]) -> dict[str, Any]:
        if not sub:
            return {}
        v = np.array([r["V_pp"] for r in sub]); h = np.array([r["V_hat"] for r in sub])
        resolved = [r for r in sub if (r["V_ci95_low"] > 0 or r["V_ci95_high"] < 0)]
        def sign_acc(rs, key):
            return float(np.mean([np.sign(r[key]) == np.sign(r["V_pp"]) for r in rs])) if rs else None
        return {"cells": len(sub), "rmse_model_pp": float(np.sqrt(np.mean((h - v) ** 2))),
                "mae_model_pp": float(np.mean(np.abs(h - v))),
                "rmse_constant_pp": float(np.sqrt(np.mean((const - v) ** 2))),
                "mae_constant_pp": float(np.mean(np.abs(const - v))),
                "sign_accuracy_model_all": sign_acc(sub, "V_hat"), "sign_accuracy_constant_all": sign_acc(sub, "V_const"),
                "resolved_cells": len(resolved),
                "sign_accuracy_model_resolved": sign_acc(resolved, "V_hat"),
                "sign_accuracy_constant_resolved": sign_acc(resolved, "V_const"),
                "bias_model_pp": float(np.mean(h - v))}
    summ = {"overall_controlled": metrics([r for r in rows if r["kind"] == "controlled"]),
            "controlled_cap5_deadline200": metrics([r for r in rows if r["kind"] == "controlled" and r["cap"] == 0.05 and r["deadline_ms"] == 200.0]),
            "controlled_cap5_other_deadlines": metrics([r for r in rows if r["kind"] == "controlled" and r["cap"] == 0.05 and r["deadline_ms"] != 200.0]),
            "controlled_cap2.5": metrics([r for r in rows if r["kind"] == "controlled" and r["cap"] == 0.025]),
            "task_driven": metrics([r for r in rows if r["kind"] == "task_driven"]),
            "lock_sha256": lock["lock_sha256"]}
    # zero crossings of V along the lead at R = 0.9, cap 5%, D = 200 (predicted vs observed)
    sub = sorted([r for r in rows if r["kind"] == "controlled" and r["cap"] == 0.05 and r["deadline_ms"] == 200.0
                  and r["cue_reliability"] == 0.9], key=lambda r: r["lead_ms"])
    def cross(vals):
        return [float(a["lead_ms"] + (b["lead_ms"] - a["lead_ms"]) * va / (va - vb)) for (a, va), (b, vb) in
                zip(zip(sub, vals), zip(sub[1:], vals[1:])) if va * vb < 0]
    summ["lead_zero_crossings_R0.9_D200"] = {"observed": cross([r["V_pp"] for r in sub]),
                                             "predicted": cross([r["V_hat"] for r in sub])}
    S._write(out.parent / "boundary_heldout_summary.json", summ)
    return summ


def stage_td_horizon_eval(root: Path, workers: int = 56) -> dict[str, Any]:
    """Select the placement horizon on dev_task_driven, evaluate it once on dev_heldout_td."""
    out = root / P.EVID / "results"
    tdb = compact(root, baseline_cell("TASK_DRIVEN", "dev_task_driven", 0.05))
    idx = boot_index(len(tdb["seeds"]), 10_000)
    dev = surface(root, cells_for("td_horizon"), tdb, 200.0, idx)
    _write_csv(out / "task_driven_horizon_sweep_dev.csv", dev)
    best = max(zip(TD_HORIZONS_MS, dev), key=lambda t: (round(t[1]["V_pp"], 9), -t[0]))
    H = best[0]
    st = states(root)
    ho_cell = td_cell("dev_heldout_td", 0.05, 0, H)
    compact(root, ho_cell, run_cell(root, st["TASK_DRIVEN"], ho_cell, None, workers))
    hb = compact(root, baseline_cell("TASK_DRIVEN", "dev_heldout_td", 0.05))
    hrows = surface(root, [td_cell("dev_heldout_td", 0.05, 0), ho_cell], hb, 200.0,
                    boot_index(len(hb["seeds"]), 10_000))
    _write_csv(out / "task_driven_horizon_heldout.csv", hrows)
    summ = {"selected_horizon_ms": H, "rule": "max V_pp on dev_task_driven, ties -> smaller",
            "dev": [{"horizon_ms": h, "V_pp": r["V_pp"], "ci": [r["V_ci95_low"], r["V_ci95_high"]],
                     "recall": r["manip_event_recall_triggered"], "missing": r["manip_missing_fraction"]}
                    for h, r in zip(TD_HORIZONS_MS, dev)],
            "heldout": [{"cell": r["cell"], "V_pp": r["V_pp"], "ci": [r["V_ci95_low"], r["V_ci95_high"]],
                         "p_fail_A": r["p_fail_A"], "p_fail_B": r["p_fail_B"], "sham_V": r["V_sham_pp"],
                         "V_vs_frontier_pp": r["V_vs_frontier_pp"], "cost_diff_pp": r["cost_diff_pp"],
                         "fa_B_ub": r["fa_B_ub"]} for r in hrows]}
    S._write(out / "task_driven_horizon_summary.json", summ)
    return summ


# ------------------------------------------------------------------------------- figures

def _rows(path: Path) -> list[dict]:
    return [{k: (float(v) if v not in ("", None) and _isnum(v) else v) for k, v in r.items()} for r in _read_csv(path)]


def _isnum(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def stage_report(root: Path, workers: int = 0) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.grid": True, "grid.alpha": 0.25,
                                "figure.dpi": 100})
    res = root / P.EVID / "results"
    fig_dir = root / P.EVID / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}

    def save(fig, name, rows):
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        prev = root / P.RAW / "preview"
        prev.mkdir(parents=True, exist_ok=True)
        fig.savefig(prev / f"{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        _write_csv(fig_dir / f"{name}.csv", rows)
        out[name] = "ok"

    surf = _rows(res / "value_surface_primary.csv")
    tuned = _rows(res / "value_surface_tuned_horizon_ablation.csv")

    # 1. heat map of V over lead x delivery probability
    leads = sorted({r["lead_ms"] for r in surf}); rels = sorted({r["cue_reliability"] for r in surf})
    Z = np.array([[next(r["V_pp"] for r in surf if r["lead_ms"] == L and r["cue_reliability"] == R) for L in leads] for R in rels])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="RdBu", vmin=-25, vmax=25)
    ax.set_xticks(range(len(leads)), [f"{int(L)}" for L in leads]); ax.set_yticks(range(len(rels)), [f"{R:g}" for R in rels])
    for i, R in enumerate(rels):
        for j, L in enumerate(leads):
            r = next(r for r in surf if r["lead_ms"] == L and r["cue_reliability"] == R)
            mark = {"supported_benefit": "+", "supported_harm": "-"}.get(r["class_direct"], "")
            ax.text(j, i, f"{r['V_pp']:.0f}{mark}", ha="center", va="center", fontsize=6)
    ax.set_xlabel("assigned cue lead (ms)"); ax.set_ylabel("delivery probability"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="V (pp), fixed horizon placement")
    ax.set_title("Value of scheduling-only cues; +/- = supported benefit/harm (simultaneous 95%)", fontsize=8)
    save(fig, "fig1_value_surface", [{k: r[k] for k in ("cell", "lead_ms", "cue_reliability", "V_pp", "V_ci95_low", "V_ci95_high",
                                                          "sup_t_low", "sup_t_high", "class_direct")} for r in surf])

    # 2. lead sweep: fixed heuristic vs lead-matched placement
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    rows2 = []
    for ax, R in zip(axes, (0.5, 1.0)):
        for lab, data, col in (("fixed 200 ms horizon", surf, "C3"), ("lead-matched placement (ablation)", tuned, "C0")):
            d = sorted([r for r in data if r["cue_reliability"] == R], key=lambda r: r["lead_ms"])
            x = np.array([r["lead_ms"] for r in d]); y = np.array([r["V_pp"] for r in d])
            lo = np.array([r["sup_t_low"] for r in d]); hi = np.array([r["sup_t_high"] for r in d])
            ax.plot(x, y, "o-", ms=3, color=col, label=lab); ax.fill_between(x, lo, hi, color=col, alpha=0.18)
            rows2 += [{"delivery": R, "arm": lab, "lead_ms": a, "V_pp": b, "sup_t_low": c, "sup_t_high": e} for a, b, c, e in zip(x, y, lo, hi)]
        ax.axhline(0, color="k", lw=0.6); ax.set_title(f"delivery probability {R:g}", fontsize=8); ax.set_xlabel("assigned cue lead (ms)")
    axes[0].set_ylabel("V (pp), matched cost"); axes[0].legend(fontsize=6, loc="lower center")
    save(fig, "fig2_lead_sweep", rows2)

    # 3. budget and deadline panel
    pan = _rows(res / "budget_deadline_panel.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), sharey=True)
    rows3 = []
    for i, cap in enumerate((0.05, 0.025)):
        for j, d in enumerate(DEADLINES_MS):
            ax = axes[i, j]
            for R, col in ((0.5, "C1"), (1.0, "C3")):
                s = sorted([r for r in pan if r["cap"] == cap and r["deadline_ms"] == d and r["cue_reliability"] == R], key=lambda r: r["lead_ms"])
                x = [r["lead_ms"] for r in s]; y = [r["V_pp"] for r in s]
                e = [[r["V_pp"] - r["V_ci95_low"] for r in s], [r["V_ci95_high"] - r["V_pp"] for r in s]]
                ax.errorbar(x, y, yerr=e, fmt="o-", ms=3, color=col, capsize=2, label=f"R={R:g}")
                rows3 += [{"cap": cap, "deadline_ms": d, "R": R, "lead_ms": a, "V_pp": b} for a, b in zip(x, y)]
            ax.axhline(0, color="k", lw=0.6); ax.set_title(f"cap {cap * 100:g}%, deadline {d:g} ms", fontsize=7)
            if i == 1: ax.set_xlabel("lead (ms)")
            if j == 0: ax.set_ylabel("V (pp)")
    axes[0, 0].legend(fontsize=6)
    save(fig, "fig3_budget_deadline", rows3)

    # 4. cost vs failure
    cf = _rows(res / "cost_failure_controlled.csv"); cft = _rows(res / "cost_failure_task_driven.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for ax, data, title in ((axes[0], [r for r in cf if r["cell"].startswith("CC_dev_primary_cap5")], "controlled cue, cap 5%"),
                            (axes[1], cft, "natural task-driven stream")):
        fr = sorted([r for r in data if "@" not in r["arm"]], key=lambda r: r["cost_pct"])
        ax.plot([r["cost_pct"] for r in fr], [r["p_fail_pct"] for r in fr], "k-o", ms=3, label="sensing-only frontier (P0..P360, A)")
        b = [r for r in data if "@" in r["arm"]]
        ax.scatter([r["cost_pct"] for r in b], [r["p_fail_pct"] for r in b], s=6, c="C3", alpha=0.6, label="assisted B cells")
        ax.set_xscale("log"); ax.set_xlabel("realized slot cost (%)"); ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("failure probability (%)"); axes[0].legend(fontsize=6)
    save(fig, "fig4_cost_failure", [{k: r[k] for k in ("cell", "arm", "cost_pct", "p_fail_pct", "p_fail_ci_low", "p_fail_ci_high")} for r in cf + cft])

    # 5. manipulation check: achieved vs assigned lead, recall vs delivery
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    s1 = [r for r in surf if r["cue_reliability"] == 1.0]
    axes[0].plot([r["lead_ms"] for r in s1], [r["manip_input_lead_ms_median"] for r in s1], "o", ms=3)
    axes[0].plot([-100, 250], [-100, 250], "k--", lw=0.6)
    axes[0].set_xlabel("assigned lead (ms)"); axes[0].set_ylabel("median achieved input lead (ms)")
    for L, col in ((100, "C0"), (150, "C1")):
        s = sorted([r for r in surf if r["lead_ms"] == L], key=lambda r: r["cue_reliability"])
        axes[1].plot([r["cue_reliability"] for r in s], [r["manip_event_recall_triggered"] for r in s], "o-", ms=3, color=col, label=f"lead {L} ms")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.6); axes[1].set_xlabel("assigned delivery probability"); axes[1].set_ylabel("events with a triggered look"); axes[1].legend(fontsize=6)
    save(fig, "fig5_manipulation_checks", [{k: r[k] for k in ("cell", "lead_ms", "cue_reliability", "manip_input_lead_ms_median", "manip_event_recall_triggered", "manip_missing_fraction")} for r in surf])

    # 6. boundary model: held-out predicted vs observed
    ho = _rows(res / "boundary_heldout_eval.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for kind, col in (("controlled", "C0"), ("task_driven", "C3")):
        s = [r for r in ho if r["kind"] == kind]
        ax.errorbar([r["V_hat"] for r in s], [r["V_pp"] for r in s], yerr=[[r["V_pp"] - r["V_ci95_low"] for r in s], [r["V_ci95_high"] - r["V_pp"] for r in s]],
                    fmt="o", ms=3, color=col, alpha=0.7, label=kind, lw=0.5)
    ax.plot([-30, 30], [-30, 30], "k--", lw=0.6); ax.set_xlabel("locked-model prediction (pp)"); ax.set_ylabel("observed V on untouched worlds (pp)"); ax.legend(fontsize=6)
    save(fig, "fig6_boundary_heldout", [{k: r[k] for k in ("kind", "cell", "deadline_ms", "V_hat", "V_pp", "V_ci95_low", "V_ci95_high")} for r in ho])

    # 7. task-driven: lead distribution and horizon sweep
    ev = _rows(res / "per_event_task_driven.csv")
    nat = [r["input_lead_ms"] for r in ev if r["cell"].endswith("_D0") and r["input_lead_ms"] != ""]
    sw = _rows(res / "task_driven_horizon_sweep_dev.csv"); hh = _rows(res / "task_driven_horizon_heldout.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    axes[0].hist(nat, bins=20, color="C2"); axes[0].set_xlabel("input lead of cue, natural task-driven stream (ms)"); axes[0].set_ylabel("events")
    H = list(TD_HORIZONS_MS)
    axes[1].errorbar(H, [r["V_pp"] for r in sw], yerr=[[r["V_pp"] - r["V_ci95_low"] for r in sw], [r["V_ci95_high"] - r["V_pp"] for r in sw]], fmt="o-", ms=3, capsize=2, label="development")
    axes[1].axhline(0, color="k", lw=0.6)
    sel = json.loads((res / "task_driven_horizon_summary.json").read_text())["selected_horizon_ms"]
    r2 = hh[1]
    axes[1].errorbar([sel + 6], [r2["V_pp"]], yerr=[[r2["V_pp"] - r2["V_ci95_low"]], [r2["V_ci95_high"] - r2["V_pp"]]], fmt="s", color="C3", capsize=2, label="held-out (selected)")
    axes[1].set_xlabel("placement horizon (ms)"); axes[1].set_ylabel("V (pp)"); axes[1].legend(fontsize=6)
    save(fig, "fig7_task_driven", [{"input_lead_ms": x} for x in nat] + [{"horizon_ms": h, "V_pp": r["V_pp"], "set": "dev"} for h, r in zip(H, sw)] + [{"horizon_ms": sel, "V_pp": r2["V_pp"], "set": "heldout"}])
    return out


def stage_tables(root: Path, workers: int = 0) -> dict[str, Any]:
    res = root / P.EVID / "results"
    fz = load_freeze(root)
    rows = []
    for mode, d in fz["grids"].items() if "grids" in fz and isinstance(fz.get("grids"), dict) and False else []:
        pass
    cal = []
    for mode, spec in fz["calibration"].items() if "calibration" in fz else []:
        for arm, v in spec["per_arm"].items():
            cal.append({"mode": mode, "arm": arm, **v})
    if not cal:                                           # fall back to the structure found in the freeze file
        def walk(o, path=()):
            if isinstance(o, dict):
                if "fa_upper95_per_min" in o and "threshold" in o:
                    cal.append({"mode": path[-3] if len(path) >= 3 else "", "arm": path[-1], **o})
                else:
                    for k, v in o.items():
                        walk(v, path + (k,))
        walk(fz)
    _write_csv(res / "detector_calibration_primary.csv", cal)
    fa = []
    for name in ("value_surface_primary.csv", "value_surface_tuned_horizon_ablation.csv", "false_trigger_slice.csv",
                 "budget_deadline_panel.csv", "task_driven_value.csv", "boundary_heldout_eval.csv"):
        p = res / name
        if not p.exists():
            continue
        for r in _read_csv(p):
            keep = {k: v for k, v in r.items() if k in ("cell", "cap", "deadline_ms", "fa_A_rate", "fa_A_ub", "fa_B_rate",
                                                        "fa_B_ub", "fa_alarms_A", "fa_alarms_B", "idle_min", "qualified_fa",
                                                        "manip_false_triggers_per_idle_min")}
            if "fa_B_ub" in keep:
                fa.append({"source": name, **keep})
    _write_csv(res / "fa_exposure_primary.csv", fa)
    return {"calibration_rows": len(cal), "fa_rows": len(fa),
            "max_fa_ub_A": max(float(r["fa_A_ub"]) for r in fa), "max_fa_ub_B": max(float(r["fa_B_ub"]) for r in fa),
            "unqualified_cells": sum(1 for r in fa if r["qualified_fa"] in ("False", "false"))}


def stage_facts(root: Path, workers: int = 0) -> dict[str, Any]:
    res = root / P.EVID / "results"
    surf = _rows(res / "value_surface_primary.csv")
    tuned = _rows(res / "value_surface_tuned_horizon_ablation.csv")
    f: dict[str, Any] = {}
    f["cells_primary"] = len(surf)
    f["events_per_cell"] = int(surf[0]["events"])
    f["max_abs_cost_diff_pp"] = max(abs(r["cost_diff_pp"]) for r in surf + tuned)
    f["all_direct_cost_matched"] = all(str(r["cost_matched_direct"]) in ("True", "1.0", "true") for r in surf + tuned)
    f["max_fa_ub_used"] = max(max(r["fa_A_ub"], r["fa_B_ub"]) for r in surf + tuned)
    f["max_abs_sham_V_pp"] = max(abs(r["V_sham_pp"]) for r in surf + tuned)
    f["sham_V_mean_pp"] = float(np.mean([r["V_sham_pp"] for r in surf if r["cue_reliability"] > 0]))
    f["V_at_R0_pp"] = float(np.mean([r["V_pp"] for r in surf if r["cue_reliability"] == 0.0]))
    def lst(rows, cond):
        return sorted({r["lead_ms"] for r in rows if cond(r)})
    f["fixed_heuristic_R1"] = {"supported_benefit_leads": lst(surf, lambda r: r["cue_reliability"] == 1 and r["class_direct"] == "supported_benefit"),
                               "supported_harm_leads": lst(surf, lambda r: r["cue_reliability"] == 1 and r["class_direct"] == "supported_harm"),
                               "peak_V_pp": max(r["V_pp"] for r in surf if r["cue_reliability"] == 1),
                               "min_V_pp": min(r["V_pp"] for r in surf)}
    f["lead_matched_R1"] = {"supported_benefit_leads": lst(tuned, lambda r: r["cue_reliability"] == 1 and r["class_direct"] == "supported_benefit"),
                            "unresolved_leads": lst(tuned, lambda r: r["cue_reliability"] == 1 and r["class_direct"] == "unresolved"),
                            "supported_harm_leads": lst(tuned, lambda r: r["class_direct"] == "supported_harm"),
                            "V_range_pp": [min(r["V_pp"] for r in tuned if r["cue_reliability"] == 1), max(r["V_pp"] for r in tuned if r["cue_reliability"] == 1)]}
    # delivery scaling: slope of V on R through the b0 intercept at fixed lead, plateau leads
    sl = {}
    for L in (100, 125, 150):
        pts = sorted([(r["cue_reliability"], r["V_pp"]) for r in surf if r["lead_ms"] == L])
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        sl[str(L)] = {"slope_pp_per_unit_R": float(np.polyfit(x, y, 1)[0]), "r2": float(np.corrcoef(x, y)[0, 1] ** 2)}
    f["delivery_linearity"] = sl
    ident = []
    for r in surf:
        if r["cue_reliability"] == 1.0 and r["lead_ms"] in (-50, 0, 100, 150, 250):
            ident.append({"cell": r["cell"], "V_pp": r["V_pp"], "n_A_fail_B_succeed": r["n_A_fail_B_succeed"],
                          "n_A_succeed_B_fail": r["n_A_succeed_B_fail"], "events": r["events"],
                          "V_from_counts_pp": 100.0 * (r["n_A_fail_B_succeed"] - r["n_A_succeed_B_fail"]) / r["events"]})
    f["identity_check"] = ident
    # all-event availability of leads in the natural task-driven stream
    ev = _rows(res / "per_event_task_driven.csv")
    nat = [r for r in ev if r["cell"].endswith("_D0")]
    n = len(nat)
    f["task_driven_natural"] = {"eligible_events": n,
                                "input_lead_available_fraction_of_all": {str(L): sum(1 for r in nat if r["input_lead_ms"] != "" and r["input_lead_ms"] >= L) / n for L in (0, 50, 100, 150, 200, 250, 300)},
                                "missing_fraction": sum(1 for r in nat if r["input_lead_ms"] == "") / n}
    ho = _rows(res / "boundary_heldout_eval.csv")
    f["heldout_controlled_cap5_deadline200"] = [{"cell": r["cell"], "V": r["V_pp"], "V_hat": r["V_hat"]} for r in ho
                                                if r["kind"] == "controlled" and r["cap"] == 0.05 and r["deadline_ms"] == 200.0]
    S._write(res / "key_facts.json", f)
    return f
