"""Phase 3 locked comparison: fresh calibration, tuning-only selection, one-use final evaluation.

Everything reuses `integration_study.run_cohort` (production engine and GLRT) and the Phase 2 reductions.
Alarms never feed back into scheduling, so every stored run is rescored at any threshold or deadline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase2 as P
from . import phase2_grid as G
from . import phase3 as P3

MODE = "TASK_DRIVEN"
CAP = 0.05
DEADLINE = 200.0
PRIMARY_EXTRA = {"traffic": {"added_delay_ms": 0.0}}          # identical to the Phase 2 task-driven cells
HORIZONS = (None, 100.0, 150.0, 200.0, 266.0, 316.0, 366.0, 416.0)   # None = immediate placement
NS = (4, 5, 6, 8)
GAPS = tuple(range(100, 261, 20))
EVAL_DIR = "eval"


def hid(h: float | None) -> str:
    return "imm" if h is None else f"{int(h)}"


def cue_arm(h: float | None) -> S.Arm:
    if h is None:
        return S.Arm("Himm", "glrt_uniform", True, placement="immediate", cooldown_ms=0.0, role="cue")
    return S.Arm(f"H{hid(h)}", "glrt_uniform", True, placement="horizon", cooldown_ms=0.0, horizon_ms=float(h), role="cue")


def sham_arm(h: float | None) -> S.Arm:
    a = cue_arm(h)
    return replace(a, id=f"Sx{hid(h)}", sham=True, role="sham")


CUE = [cue_arm(h) for h in HORIZONS]
SHAM = [sham_arm(h) for h in HORIZONS]
A0 = S.Arm("A", "glrt_uniform", False)
CURVE = [a for a in S.sensing_candidates() if a.id != "A"]
GRID = [S.Arm(f"N{n}_G{g}", "glrt_uniform", False, n=n, gap_ms=float(g), role="grid") for n in NS for g in GAPS]
DX = S.Arm("DX", "glrt_true_lead_diagnostic", True, placement="horizon", cooldown_ms=0.0, horizon_ms=316.0, role="diagnostic")
DX_OFFSETS_MS = (0.0, 50.0, 100.0, 150.0, 200.0, 250.0)
DXO = [S.Arm(f"DXo{int(o)}", "glrt_true_lead_diagnostic", True, placement="horizon", cooldown_ms=0.0, horizon_ms=316.0,
             offset_ms=o, role="diagnostic") for o in DX_OFFSETS_MS]
ALL = [A0] + CURVE + GRID + CUE + SHAM + [DX]
BY_ID = {a.id: a for a in ALL}
BY_DXO = {a.id: a for a in DXO}


def _raw(root: Path, *parts: str) -> Path:
    return root / P3.RAW / EVAL_DIR / Path(*parts)


def _state(root: Path) -> dict[str, Any]:
    return P.make_state(root, MODE, extra={})         # the Phase 2 forecast fit (seeds 45000-45029, training-only reuse)


def _proxy(row: dict) -> Any:
    return P._proxy_world(row)


def load_rows(root: Path, name: str, seeds: list[int]) -> list[dict]:
    d = _raw(root, name)
    rows = [S._read_gz(d / f"seed_{s}.json.gz") for s in seeds]
    assert all(r is not None for r in rows), f"{name}: incomplete raw records"
    return rows


def run(root: Path, name: str, cohort_seeds: list[int], arms: list[S.Arm], th: dict, workers: int,
        extra: dict | None = None, cap: float = CAP, state: dict | None = None) -> list[dict]:
    P3.assert_fresh(root)
    st = state or _state(root)
    return S.run_cohort(cohort_seeds, arms, th, _raw(root, name), workers, cap, st, extra=P.merge(PRIMARY_EXTRA, extra or {}))


# ------------------------------------------------------------------------------------ calibration

_CAL: dict[str, Any] = {}


def _fit_one(arm_id: str) -> tuple[str, dict]:
    return arm_id, S.fit_threshold(_CAL["rows"], arm_id, _CAL["worlds"], DEADLINE, 2.0, target=P.CAL_TARGET_UB)


def fit_all(rows: list[dict], worlds: dict, ids: list[str], workers: int) -> dict[str, dict]:
    """Per-arm threshold fits are independent and deterministic; run them in forked workers."""
    from concurrent.futures import ProcessPoolExecutor
    _CAL.update({"rows": rows, "worlds": worlds})
    with ProcessPoolExecutor(max_workers=min(workers, 48)) as pool:
        return dict(pool.map(_fit_one, ids, chunksize=1))


def stage_eval_calibrate(root: Path, workers: int = 56) -> dict[str, Any]:
    """One threshold per calibration group on fresh worlds (events and event-free), frozen before any tuning."""
    out = root / P3.EVID / EVAL_DIR / "calibration_freeze.json"
    if out.exists():
        raise SystemExit("calibration already frozen")
    st = _state(root)
    th0 = {a.group: 3.0 for a in ALL}
    rows: list[dict] = []
    for name, cohort, extra in (("cal_events", "calibration", None), ("cal_stationary", "calibration_stationary", P.STATIONARY)):
        rows += run(root, name, P3.seeds(cohort), ALL, th0, workers, extra, state=st)
    worlds = {r["seed"]: _proxy(r) for r in rows}
    per = fit_all(rows, worlds, [a.id for a in ALL], workers)
    groups: dict[str, list[str]] = {}
    for a in ALL:
        groups.setdefault(a.group, []).append(a.id)
    thr = {}
    for g, ids in groups.items():
        vals = [per[i]["threshold"] for i in ids]
        thr[g] = None if any(v is None for v in vals) else float(max(vals))
    frozen = {"protocol": P3.PROTOCOL_VERSION, "thresholds": thr, "per_arm": per, "groups": groups,
              "calibration_worlds": len(rows), "target_ub95_per_min": P.CAL_TARGET_UB,
              "cohorts": {k: list(P3.SEEDS[k]) for k in ("calibration", "calibration_stationary")},
              "model_hash": st["model_hash"], "arms": [a.id for a in ALL]}
    frozen["sha256"] = P3.sha_json({k: v for k, v in frozen.items() if k != "sha256"})
    S._write(out, frozen)
    return {"thresholds": thr, "worlds": len(rows)}


def thresholds(root: Path) -> dict[str, float]:
    f = json.loads((root / P3.EVID / EVAL_DIR / "calibration_freeze.json").read_text())
    assert all(v is not None for v in f["thresholds"].values()), "a calibration group has no threshold"
    return f["thresholds"]


# ------------------------------------------------------------------------------------ reductions

def per_world(rows: list[dict], arm: S.Arm, th: dict[str, float], deadline: float = DEADLINE) -> list[dict]:
    out = []
    for r in rows:
        pw = P.rescore(r, arm.id, th[arm.group], deadline)
        pw["realized"] = r["arms"][arm.id]["scheduler"]["realized_fraction"]
        pw["granted"] = r["arms"][arm.id]["scheduler"]["granted_fraction"]
        out.append(pw)
    return out


def arm_stats(pw: list[dict]) -> dict[str, Any]:
    el = sum(r["eligible"] for r in pw)
    ti = sum(r["timely"] for r in pw)
    late = sum(r["late"] for r in pw)
    mis = sum(r["missed"] for r in pw)
    return {"events": el, "timely": ti, "late": late, "missed": mis, "p_fail": 1 - ti / el if el else None,
            "cost_pct": 100 * float(np.mean([r["realized"] for r in pw]))}


def stage_eval_tune(root: Path, workers: int = 56) -> dict[str, Any]:
    """Run every candidate on the tuning worlds, select the fixed horizon and the sensing-only arm, count final events."""
    ev = root / P3.EVID / EVAL_DIR
    if (ev / "comparison_lock.json").exists():
        raise SystemExit("comparison already locked")
    th = thresholds(root)
    rows = run(root, "tune", P3.seeds("tune"), ALL, th, workers)
    stats = {a.id: arm_stats(per_world(rows, a, th)) for a in ALL}
    P3.csv_out(ev / "tuning_arms.csv", [{"arm": k, "group": BY_ID[k].group, **v} for k, v in stats.items()])
    # best fixed horizon: lowest tuning failure, ties to the smaller horizon (immediate = 0)
    key = lambda a: (round(stats[a.id]["p_fail"], 12), 0.0 if a.horizon_ms is None else a.horizon_ms)
    best_h = min(CUE, key=key)
    ref_cost = stats[best_h.id]["cost_pct"]
    cand = [a for a in [A0] + CURVE + GRID if abs(stats[a.id]["cost_pct"] - ref_cost) <= 0.1
            and abs(stats[a.id]["cost_pct"] - ref_cost) <= 0.05 * ref_cost]
    so = min(cand, key=lambda a: (round(stats[a.id]["p_fail"], 12), stats[a.id]["cost_pct"])) if cand else None
    # true-lead diagnostic: the look-start offset after the true onset is tuned on the tuning worlds too
    rows_dx = run(root, "tune_dx", P3.seeds("tune"), DXO, th, workers)
    stats_dx = {a.id: arm_stats(per_world(rows_dx, a, th)) for a in DXO}
    best_dx = min(DXO, key=lambda a: (round(stats_dx[a.id]["p_fail"], 12), a.offset_ms))
    P3.csv_out(ev / "tuning_true_lead_offsets.csv", [{"arm": k, "offset_ms": BY_DXO[k].offset_ms, **v} for k, v in stats_dx.items()])
    # outcome-blind final event count: generator only, no arm is run
    final_seeds = P3.seeds("final")
    n_final = count_events(root, final_seeds, workers)
    use_reserve = n_final["eligible_events"] < 500
    worlds = final_seeds + (P3.seeds("final_reserve") if use_reserve else [])
    lock = {"protocol": P3.PROTOCOL_VERSION, "calibration_sha256": json.loads((ev / "calibration_freeze.json").read_text())["sha256"],
            "best_fixed_horizon": best_h.id, "best_fixed_horizon_ms": best_h.horizon_ms, "best_fixed_tune_p_fail": stats[best_h.id]["p_fail"],
            "sensing_only": None if so is None else so.id, "sensing_only_candidates": [a.id for a in cand],
            "tuning_reference_cost_pct": ref_cost, "tune_stats": stats,
            "final_event_count_outcome_blind": n_final, "final_reserve_used": use_reserve, "final_worlds": [worlds[0], worlds[-1], len(worlds)],
            "true_lead_offset_ms": best_dx.offset_ms, "true_lead_tune_stats": stats_dx,
            "final_arms": [a.id for a in final_arms(best_h, so, best_dx)], "thresholds": th,
            "rules": {"horizon": "lowest tuning failure, ties to the smaller horizon (immediate = 0)",
                      "sensing_only": "within |dcost|<=0.1pp and <=5% of the best fixed arm on tuning, lowest tuning failure, ties lower cost",
                      "reserve": "added whole iff the outcome-blind eligible-event count of the final block is < 500"}}
    lock["sha256"] = P3.sha_json({k: v for k, v in lock.items() if k != "sha256"})
    S._write(ev / "comparison_lock.json", lock)
    return {k: lock[k] for k in ("best_fixed_horizon", "sensing_only", "tuning_reference_cost_pct", "final_event_count_outcome_blind", "final_reserve_used")}


def _dx(lock: dict[str, Any]) -> S.Arm:
    return next(a for a in DXO if a.offset_ms == lock["true_lead_offset_ms"])


def final_arms(best_h: S.Arm, so: S.Arm | None, dx: S.Arm) -> list[S.Arm]:
    sham = replace(sham_arm(best_h.horizon_ms), id="S_best")
    arms = [A0] + CURVE + ([so] if so is not None else []) + CUE + [sham, replace(dx, id="DX")]
    seen, out = set(), []
    for a in arms:
        if a.id not in seen:
            seen.add(a.id); out.append(a)
    return out


def _count(seed: int) -> tuple[int, int]:
    from .events import generate_world
    from .lead_audit import eligible_indices
    cfg = S.arm_config(Path("."), A0, MODE, None, CAP, PRIMARY_EXTRA)
    w = generate_world(int(seed), cfg, "useful")
    return seed, len(eligible_indices(w, int(cfg["study"]["warmup_s"] * 1e9)))


def count_events(root: Path, seeds: list[int], workers: int) -> dict[str, Any]:
    """Outcome-blind: the generator only (no detector, no scheduler)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, 32)) as pool:
        res = list(pool.map(_count, seeds, chunksize=8))
    n = [c for _, c in res]
    return {"worlds": len(seeds), "eligible_events": int(sum(n)), "event_bearing_worlds": int(sum(1 for c in n if c > 0)),
            "max_events_per_world": int(max(n))}


def stage_eval_smoke(root: Path, workers: int = 4) -> dict[str, Any]:
    th = {a.group: 3.0 for a in ALL}
    rows = run(root, "smoke", P3.seeds("smoke"), ALL, th, workers)
    stats = {a.id: arm_stats(per_world(rows, a, th)) for a in ALL}
    ex = {k: stats[k] for k in ("A", "P0", "H200", "H316", "Himm", "Sx316", "DX", "N6_G180")}
    ids = [r["arms"]["DX"]["placements"][:2] for r in rows][:1]
    return {"worlds": len(rows), "stats": ex, "dx_placement_sample": ids,
            "exogenous_hashes_equal_across_arms": all(len({r["exogenous_hash"]}) == 1 for r in rows)}


# ------------------------------------------------------------------------------------ final evaluation

BOOT_B = 10_000
BOOT_SEED = 20261215


def event_table(rows: list[dict], arms: list[S.Arm], th: dict[str, float], deadline: float = DEADLINE) -> dict[str, Any]:
    """Flat per-event arrays: world index, event index, onset, and a timely / late / missed class per arm."""
    from .metrics import score_episode
    w, ev, onset = [], [], []
    cls = {a.id: [] for a in arms}
    for k, r in enumerate(rows):
        evs = [e for e in r["events"]]                         # eligible events, in score_episode order
        for a in arms:
            sc = score_episode(_proxy(r), S._alarm_times(r["arms"][a.id]["looks"], float(th[a.group])), deadline, 2.0,
                               matched_exposure=True)
            m: dict[int, str] = {}
            for c in sc.classifications:
                if c["class"] in ("timely", "late") and c["event"] not in m:
                    m[c["event"]] = c["class"]
            labels = [m.get(i, "missed") for i in range(sc.n_eligible)]
            assert (labels.count("timely"), labels.count("late"), labels.count("missed")) == (sc.timely, sc.late, sc.missed)
            cls[a.id] += labels
        for i, e in enumerate(evs):
            w.append(k); ev.append(i); onset.append(e["onset_ns"] / 1e6)
    return {"w": np.asarray(w, int), "event": np.asarray(ev, int), "onset_ms": np.asarray(onset, float),
            "cls": {k: np.asarray(v) for k, v in cls.items()}, "n_worlds": len(rows), "seeds": [r["seed"] for r in rows]}


def strict_mask(tab: dict[str, Any]) -> np.ndarray:
    """One eligible event per event-bearing world: the smallest sha256('seed:event'), an outcome-blind rule."""
    keep = np.zeros(len(tab["w"]), bool)
    best: dict[int, tuple[str, int]] = {}
    for j, (w, e) in enumerate(zip(tab["w"], tab["event"])):
        h = hashlib.sha256(f"{tab['seeds'][w]}:{e}".encode()).hexdigest()
        if w not in best or h < best[w][0]:
            best[w] = (h, j)
    for _, j in best.values():
        keep[j] = True
    return keep


def vstat(tab: dict[str, Any], comp: str, cand: str, mask: np.ndarray | None, idx: np.ndarray, mode: str = "event") -> dict[str, Any]:
    """V_pp = 100 (failure of the comparator - failure of the candidate), paired, clustered by world.

    mode 'event': ratio of sums, ratios recomputed per replicate; 'world': mean over event-bearing worlds of the
    per-world failure-rate difference."""
    m = np.ones(len(tab["w"]), bool) if mask is None else mask
    fc = (tab["cls"][comp] != "timely").astype(float)
    fd = (tab["cls"][cand] != "timely").astype(float)
    W = tab["n_worlds"]
    num = np.bincount(tab["w"][m], weights=(fc - fd)[m], minlength=W)
    den = np.bincount(tab["w"][m], minlength=W).astype(float)
    if mode == "event":
        est = 100 * num.sum() / den.sum()
        boot = 100 * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1.0)
    else:
        has = den > 0
        dw = np.where(has, num / np.maximum(den, 1.0), 0.0)
        est = 100 * dw[has].mean()
        boot = 100 * (dw * has)[idx].sum(1) / np.maximum(has[idx].sum(1), 1.0)
    b = boot[np.isfinite(boot)]
    n10 = int(((fc == 1) & (fd == 0) & m).sum())       # comparator fails, candidate succeeds
    n01 = int(((fc == 0) & (fd == 1) & m).sum())
    N = int(m.sum())
    se_mcnemar = 100 * float(np.sqrt(max(n10 + n01 - (n10 - n01) ** 2 / max(N, 1), 0.0))) / max(N, 1)
    return {"events": N, "fail_comparator": int(fc[m].sum()), "fail_candidate": int(fd[m].sum()), "wins": n10, "losses": n01,
            "net": n10 - n01, "V_pp": float(est), "ci95_low": float(np.quantile(b, 0.025)), "ci95_high": float(np.quantile(b, 0.975)),
            "p_two_sided": float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))), "boot_sd": float(b.std(ddof=1)),
            "se_paired_discordance": se_mcnemar, "weighting": mode}


def _worlds_for_frontier(rows, pws: dict[str, list[dict]]) -> list[dict]:
    worlds = [{} for _ in rows]
    for aid, pw in pws.items():
        for w, r in zip(worlds, pw):
            w[f"{aid}_eligible"], w[f"{aid}_timely"], w[f"{aid}_used_slot_fraction"] = r["eligible"], r["timely"], r["realized"]
    return worlds


def analyse(rows: list[dict], arms: list[S.Arm], th: dict[str, float], lock: dict[str, Any], tag: str, deadline: float = DEADLINE,
            out: Path | None = None) -> dict[str, Any]:
    """Arm table, locked contrasts, matched-cost check and false-alarm exposure for one set of worlds."""
    ids = [a.id for a in arms]
    by = {a.id: a for a in arms}
    pws = {a.id: per_world(rows, a, th, deadline) for a in arms}
    tab = event_table(rows, arms, th, deadline)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(rows), size=(BOOT_B, len(rows)))
    bf, so = lock["best_fixed_horizon"], lock["sensing_only"]
    arm_rows, fa = [], {}
    for a in arms:
        st = arm_stats(pws[a.id])
        f = P.fa_stats(pws[a.id])
        fa[a.id] = f
        arm_rows.append({"tag": tag, "arm": a.id, "role": a.role, "events": st["events"], "timely": st["timely"], "late": st["late"],
                         "missed": st["missed"], "p_fail": st["p_fail"], "cost_pct": st["cost_pct"],
                         "fa_alarms": f["alarms"], "fa_idle_min": f["idle_min"], "fa_rate_per_min": f["rate_per_min"],
                         "fa_ub95_used": f["ub95_used_per_min"], "fa_class": P.classify_fa(f)})
    pairs = [("primary: best fixed vs best sensing-only", so, bf), ("best fixed vs sham", "S_best", bf), ("H316 vs H200", "H200", "H316"),
             ("H316 vs best sensing-only", so, "H316"), ("H200 vs best sensing-only", so, "H200"), ("A (180 rule) vs best sensing-only", "A", so),
             ("best fixed vs H316", "H316", bf), ("best fixed vs immediate", "Himm", bf), ("true-lead diagnostic vs best fixed", bf, "DX"),
             ("continuous P0 vs best fixed", bf, "P0")]
    crows = []
    strict = strict_mask(tab)
    fallback_like = (tab["onset_ms"] >= 3000) & (tab["onset_ms"] < 3500)
    for name, comp, cand in pairs:
        if comp not in ids or cand not in ids or comp == cand:
            continue
        pc, pd_ = pws[comp], pws[cand]
        cost_c, cost_d = arm_stats(pc)["cost_pct"], arm_stats(pd_)["cost_pct"]
        matched = abs(cost_d - cost_c) <= 0.1 and abs(cost_d - cost_c) <= 0.05 * cost_c
        for weighting, mask, mode in (("event-weighted", None, "event"), ("world-weighted", None, "world"),
                                      ("strict one event per world", strict, "event"),
                                      ("stratum: onset 3.0-3.5 s (fixed fallback start)", fallback_like, "event"),
                                      ("stratum: other onsets", ~fallback_like, "event")):
            r = vstat(tab, comp, cand, mask, idx, mode)
            crows.append({"tag": tag, "contrast": name, "comparator": comp, "candidate": cand, "estimate": weighting,
                          "cost_comparator_pct": cost_c, "cost_candidate_pct": cost_d, "dcost_pp": cost_d - cost_c,
                          "cost_matched_direct": bool(matched), "fa_pass_comparator": P.classify_fa(fa[comp]),
                          "fa_pass_candidate": P.classify_fa(fa[cand]), **r})
    # sensing-only frontier at the realized cost of each cue arm (inside the overlap only)
    sens = [a.id for a in arms if a.role in ("curve", "grid") or a.id == "A" or a.id == so]
    cue = [a.id for a in arms if a.role in ("cue",)]
    fr = S.interpolated_gap(_worlds_for_frontier(rows, pws), cue, sens, BOOT_B, BOOT_SEED)
    out_d = {"tag": tag, "arms": arm_rows, "contrasts": crows, "frontier": fr, "fa": fa, "n_worlds": len(rows),
             "n_event_worlds": int(len(set(tab["w"].tolist()))), "n_events": int(len(tab["w"])),
             "classes": {k: {c: int((v == c).sum()) for c in ("timely", "late", "missed")} for k, v in tab["cls"].items()}}
    if out is not None:
        P3.csv_out(out / f"arms_{tag}.csv", arm_rows)
        P3.csv_out(out / f"contrasts_{tag}.csv", crows)
        P3.csv_out(out / f"frontier_{tag}.csv", [{"tag": tag, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}} for r in fr])
        P3.csv_out(out / f"fa_exposure_{tag}.csv", [{"tag": tag, "arm": k, **{kk: vv for kk, vv in v.items()}} for k, v in fa.items()])
        ev_rows = [{"seed": tab["seeds"][w], "event": int(e), "onset_ms": float(o), **{a: str(tab["cls"][a][j]) for a in ids}}
                   for j, (w, e, o) in enumerate(zip(tab["w"], tab["event"], tab["onset_ms"]))]
        P3.csv_out(out / f"per_event_{tag}.csv", ev_rows)
        wr = []
        for k, r in enumerate(rows):
            wr.append({"seed": r["seed"], "eligible_events": pws[ids[0]][k]["eligible"], "exogenous_hash": r["exogenous_hash"],
                       "physical_hash": r["physical_hash"],
                       **{f"{a}_timely": pws[a][k]["timely"] for a in ids}, **{f"{a}_cost_pct": 100 * pws[a][k]["realized"] for a in ids[:8]},
                       **{f"{a}_fa": pws[a][k]["false_alarms"] for a in ids}, "idle_s": pws[ids[0]][k]["idle_s"]})
        P3.csv_out(out / f"per_world_{tag}.csv", wr)
    return out_d


def stage_eval_final(root: Path, workers: int = 56) -> dict[str, Any]:
    """One-use independent development evaluation, run only after the comparison lock is committed."""
    ev = root / P3.EVID / EVAL_DIR
    lock = json.loads((ev / "comparison_lock.json").read_text())
    res_path = ev / "final" / "summary_final.json"
    if res_path.exists():
        raise SystemExit("the final cohort is one-use: summary_final.json exists")
    th = lock["thresholds"]
    best = BY_ID[lock["best_fixed_horizon"]]
    so = BY_ID.get(lock["sensing_only"]) if lock["sensing_only"] else None
    arms = final_arms(best, so, _dx(lock))
    seeds = P3.seeds("final") + (P3.seeds("final_reserve") if lock["final_reserve_used"] else [])
    rows = run(root, "final", seeds, arms, th, workers)
    # the exogenous stream is identical across arms by construction (one world per seed); record it
    assert all(r["exogenous_hash"] for r in rows)
    out = analyse(rows, arms, th, lock, "final", out=ev / "final")
    fam = {c["contrast"]: c["p_two_sided"] for c in out["contrasts"] if c["estimate"] == "event-weighted" and c["contrast"] in
           ("primary: best fixed vs best sensing-only", "best fixed vs sham", "H316 vs H200")}
    from .phase3_gate import holm
    out["holm_family_event_weighted"] = {"p_two_sided": fam, "holm_adjusted": holm(fam)}
    out["lock_sha256"] = lock["sha256"]
    S._write(res_path, {k: v for k, v in out.items() if k != "fa"})
    return {"events": out["n_events"], "worlds": out["n_worlds"], "holm": out["holm_family_event_weighted"]}


# ------------------------------------------------------------------------------------ secondary checks

CONDITIONS: dict[str, dict[str, Any]] = {
    "nominal": {"extra": {}, "cap": CAP},
    "cap_2p5": {"extra": {}, "cap": 0.025},
    "clock_randomised": {"extra": {"robot": {"task_lattice_shift_ms": "random", "task_clock_origin_s": "random"}}, "cap": CAP},
    "timing_shift_lag75": {"extra": {"robot": {"motion_lag_ms": 75.0}}, "cap": CAP},
    "false_cue_x3": {"extra": {"traffic": {"false_cue_rate_hz": 0.06}}, "cap": CAP},
    "lo_offset_p0.1Hz": {"extra": {"radio": {"drift_model": "common_lo", "drift_hz": 0.1}}, "cap": CAP},
    "lo_offset_m0.1Hz": {"extra": {"radio": {"drift_model": "common_lo", "drift_hz": -0.1}}, "cap": CAP},
    "queued_forecast_delay_100ms": {"extra": {"scheduler": {"forecast_queue_delay_ms": 100.0}}, "cap": CAP},
    "stale_feature_delay_100ms": {"extra": {"traffic": {"added_delay_ms": 100.0}}, "cap": CAP},
}


def stage_eval_secondary(root: Path, workers: int = 56) -> dict[str, Any]:
    """Limited secondary checks on the `secondary` worlds with the locked arms, one factor at a time."""
    ev = root / P3.EVID / EVAL_DIR
    lock = json.loads((ev / "comparison_lock.json").read_text())
    if not (ev / "final" / "summary_final.json").exists():
        raise SystemExit("secondary checks start only after the primary is locked and evaluated")
    th = lock["thresholds"]
    best = BY_ID[lock["best_fixed_horizon"]]
    so = BY_ID.get(lock["sensing_only"]) if lock["sensing_only"] else None
    arms = final_arms(best, so, _dx(lock))
    st = _state(root)
    summary: dict[str, Any] = {}
    for name, c in CONDITIONS.items():
        rows = run(root, f"sec_{name}", P3.seeds("secondary"), arms, th, workers, c["extra"], c["cap"], st)
        summary[name] = analyse(rows, arms, th, lock, name, out=ev / "secondary")
        summary[name].pop("fa", None)
        if name == "nominal":
            for d in (100.0, 300.0):
                summary[f"nominal_deadline_{int(d)}ms"] = analyse(rows, arms, th, lock, f"deadline{int(d)}", d, out=ev / "secondary")
                summary[f"nominal_deadline_{int(d)}ms"].pop("fa", None)
    S._write(ev / "secondary" / "summary_secondary.json", summary)
    return {k: {"events": v["n_events"], "worlds": v["n_worlds"]} for k, v in summary.items()}


def stage_eval_dryrun(root: Path, workers: int = 0) -> dict[str, Any]:
    """Exercise the analysis code on TUNING worlds (never the final cohort) to catch defects before the final is opened."""
    ev = root / P3.EVID / EVAL_DIR
    lock = json.loads((ev / "comparison_lock.json").read_text())
    th = lock["thresholds"]
    best = BY_ID[lock["best_fixed_horizon"]]
    so = BY_ID.get(lock["sensing_only"])
    dx = _dx(lock)
    arms = final_arms(best, so, dx)
    rows = load_rows(root, "tune", P3.seeds("tune"))
    rows_dx = load_rows(root, "tune_dx", P3.seeds("tune"))
    for r, q in zip(rows, rows_dx):                     # graft the chosen true-lead arm and the renamed sham onto the tune rows
        r["arms"]["DX"] = q["arms"][dx.id]
        r["arms"]["S_best"] = r["arms"][f"Sx{hid(best.horizon_ms)}"]
    out = analyse(rows, arms, th, lock, "tune_dryrun", out=root / P3.RAW / "dryrun")
    return {"events": out["n_events"], "contrast_rows": len(out["contrasts"]), "frontier": out["frontier"][:3],
            "first_contrasts": [(c["contrast"], c["estimate"], round(c["V_pp"], 2), c["wins"], c["losses"]) for c in out["contrasts"][:6]]}


# ------------------------------------------------------------------------------------ figures

def _read_csv(path: Path) -> list[dict]:
    return G._read_csv(path)


def _num(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def stage_eval_report(root: Path, workers: int = 0) -> dict[str, Any]:
    """Three vector figures (with source CSVs) from saved records only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.grid": True, "grid.alpha": 0.25})
    ev = root / P3.EVID
    fig_dir = ev / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ev / EVAL_DIR / "comparison_lock.json").read_text())
    bf, so = lock["best_fixed_horizon"], lock["sensing_only"]

    def save(fig, name, rows):
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        prev = root / P3.RAW / "preview"
        prev.mkdir(parents=True, exist_ok=True)
        fig.savefig(prev / f"{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        P3.csv_out(fig_dir / f"{name}.csv", rows)

    # 1. prediction vs baseline (Gate P)
    scr = _num(_read_csv(ev / "gate" / "screen_contrasts.csv"))
    clk = _num(_read_csv(ev / "gate" / "clock_contrasts.csv"))
    loss = _num(_read_csv(ev / "gate" / "screen_mean_loss.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    names = ["pool", "age", "ctx", "traffic", "shuffled_traffic", "phase", "clock"]
    lab = {"pool": "pooled law", "age": "cue age", "ctx": "cue age + load", "traffic": "all traffic (candidate)",
           "shuffled_traffic": "shuffled traffic", "phase": "phase only (artefact)", "clock": "clock only (artefact)"}
    vals = [next(r["timing_cond"] for r in loss if r["model"] == n) for n in names]
    cols = ["0.6", "C0", "C0", "C3", "0.8", "C1", "C1"]
    axes[0].barh([lab[n] for n in names], vals, color=cols)
    axes[0].set_xlabel("conditional timing Brier loss, screening cohort (lower is better)"); axes[0].invert_yaxis()
    want = [("timing: baseline - candidate", "timing: candidate vs best baseline (gate)"),
            ("occurrence: baseline - candidate", "occurrence: candidate vs best baseline (gate)"),
            ("timing: shuffled - candidate", "timing: candidate vs shuffled traffic"),
            ("timing: pool - age (diagnostic)", "timing: cue age vs pooled (diagnostic)"),
            ("timing: pool - clock-only (clock diagnostic)", "timing: clock only vs pooled (artefact)")]
    rows1 = []
    for i, (k, t) in enumerate(want):
        for src, tag, off, col in ((scr, "screening", 0.15, "C0"), (clk, "clock-randomised", -0.15, "C2")):
            r = next(r for r in src if r["contrast"] == k)
            axes[1].errorbar(r["est"], i + off, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o", ms=3, color=col, capsize=2,
                             label=tag if i == 0 else None)
            rows1.append({"contrast": k, "cohort": tag, "est": r["est"], "lo": r["lo"], "hi": r["hi"]})
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_yticks(range(len(want)), [t for _, t in want]); axes[1].invert_yaxis()
    axes[1].set_xlabel("loss difference (positive favours the second model), 95% world bootstrap"); axes[1].legend(fontsize=6)
    save(fig, "fig1_prediction_vs_baseline", rows1 + [{"model": r["model"], "timing_cond_loss": r["timing_cond"], "occ_loss": r["occurrence"]} for r in loss])

    # 2. matched cost vs deadline failure (final cohort)
    fin = _num(_read_csv(ev / EVAL_DIR / "final" / "arms_final.csv"))
    pwf = _num(_read_csv(ev / EVAL_DIR / "final" / "per_world_final.csv"))
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(pwf), size=(2000, len(pwf)))
    el = np.array([r["eligible_events"] for r in pwf], float)
    rows2 = []
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for r in fin:
        a = r["arm"]
        ti = np.array([w[f"{a}_timely"] for w in pwf], float)
        b = 100 * (1 - ti[idx].sum(1) / np.maximum(el[idx].sum(1), 1))
        lo, hi = np.quantile(b, [0.025, 0.975])
        kind = r["role"] if a not in ("A", "S_best", "DX", bf, so) else a
        rows2.append({"arm": a, "role": r["role"], "cost_pct": r["cost_pct"], "p_fail_pct": 100 * r["p_fail"], "ci_low": lo, "ci_high": hi})
    sens = sorted([x for x in rows2 if x["role"] in ("curve", "core") or x["arm"] in ("A", so)], key=lambda x: x["cost_pct"])
    ax.plot([x["cost_pct"] for x in sens], [x["p_fail_pct"] for x in sens], "k-o", ms=3, label="sensing-only frontier (A, P0..P360)")
    for grp, col, mk, lab_ in (("cue", "C3", "s", "fixed-horizon cue arms"), ("sham", "0.5", "x", "sham (same placement)"), ("diagnostic", "C2", "*", "true-lead diagnostic")):
        g = [x for x in rows2 if x["role"] == grp]
        if g:
            ax.errorbar([x["cost_pct"] for x in g], [x["p_fail_pct"] for x in g], yerr=[[x["p_fail_pct"] - x["ci_low"] for x in g], [x["ci_high"] - x["p_fail_pct"] for x in g]],
                        fmt=mk, color=col, ms=4, lw=0.6, label=lab_, capsize=1.5)
    for x in rows2:
        if x["arm"] in ("H200", "H316", bf, "P0", "DX", "A"):
            ax.annotate(x["arm"], (x["cost_pct"], x["p_fail_pct"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("realized slot cost (% of slots, includes event-free worlds)"); ax.set_ylabel("deadline failure, 200 ms (%)")
    ax.legend(fontsize=6)
    save(fig, "fig2_cost_vs_failure", rows2)

    # 3. paired gains across conditions
    conds = [("final (primary)", ev / EVAL_DIR / "final" / "contrasts_final.csv")]
    sec = ev / EVAL_DIR / "secondary"
    for tag in ("nominal", "deadline100", "deadline300", "cap_2p5", "clock_randomised", "timing_shift_lag75", "false_cue_x3",
                "lo_offset_p0.1Hz", "lo_offset_m0.1Hz", "queued_forecast_delay_100ms", "stale_feature_delay_100ms"):
        p = sec / f"contrasts_{tag}.csv"
        if p.exists():
            conds.append((tag, p))
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    rows3 = []
    for j, (cname, p) in enumerate(conds):
        c = _num(_read_csv(p))
        for k, (nm, col, off) in enumerate((("primary: best fixed vs best sensing-only", "C3", 0.18), ("H316 vs best sensing-only", "C0", 0.0),
                                            ("H316 vs H200", "C2", -0.18))):
            r = next((r for r in c if r["contrast"] == nm and r["estimate"] == "event-weighted"), None)
            if r is None:
                continue
            ax.errorbar(r["V_pp"], j + off, xerr=[[r["V_pp"] - r["ci95_low"]], [r["ci95_high"] - r["V_pp"]]], fmt="o", ms=3, color=col, capsize=1.5,
                        label=nm if j == 0 else None)
            rows3.append({"condition": cname, "contrast": nm, "events": r["events"], "V_pp": r["V_pp"], "ci_low": r["ci95_low"], "ci_high": r["ci95_high"],
                          "wins": r["wins"], "losses": r["losses"], "dcost_pp": r["dcost_pp"]})
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(range(len(conds)), [c for c, _ in conds]); ax.invert_yaxis()
    ax.set_xlabel("V (pp): failure of comparator minus failure of candidate; paired 95% world bootstrap"); ax.legend(fontsize=6, loc="lower right")
    save(fig, "fig3_paired_gains_across_conditions", rows3)
    return {"figures": 3, "conditions": [c for c, _ in conds]}


def stage_verify_replay(root: Path, workers: int = 4) -> dict[str, Any]:
    """Deterministic replay: regenerate four locked final worlds from an empty directory and compare with the saved raw records."""
    ev = root / P3.EVID / EVAL_DIR
    lock = json.loads((ev / "comparison_lock.json").read_text())
    arms = final_arms(BY_ID[lock["best_fixed_horizon"]], BY_ID.get(lock["sensing_only"]), _dx(lock))
    seeds = P3.seeds("final")[:4]
    d = _raw(root, "replay")
    assert not d.exists() or not any(d.glob("seed_*.json.gz")), "replay directory must start empty"
    st = _state(root)
    S.run_cohort(seeds, arms, lock["thresholds"], d, workers, CAP, st, extra=PRIMARY_EXTRA)
    same = {}
    for s in seeds:
        a, b = S._read_gz(_raw(root, "final", f"seed_{s}.json.gz")), S._read_gz(d / f"seed_{s}.json.gz")
        same[str(s)] = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    out = {"seeds": seeds, "identical": same, "all_identical": all(same.values())}
    S._write(ev / "replay_check.json", out)
    return out
