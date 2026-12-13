"""Phase 4 evaluation: falsification pilot, tuning and lock, one-use evaluation, secondary checks, figures.

Everything runs through `integration_study.run_cohort` (production engine, GLRT, scheduler, ledger, scoring) and the
Phase 2/3 reductions. Added here: arm lists, delay laws, the tuning/lock logic and Phase 4 contrasts.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase2 as P
from . import phase3_eval as E3
from . import phase4 as P4
from . import phase4_gen as G4
from .phase4_clock import QUEUE_PRIMARY, queue_extra

EV = "eval"
MODE, CAP, DEADLINE = E3.MODE, E3.CAP, E3.DEADLINE
FIXED_H = (316.0, 266.0, 216.0, 166.0, 116.0)
BOOT_B, BOOT_SEED = 10_000, 20261216
TWO_STATE = {"law": "two_state", "low_ms": 25.0, "high_ms": 175.0, "p_high": 0.5, "p_stay": 0.95, "half_width_ms": 25.0,
             "order": "reorder_drop"}
LAWS: dict[str, dict | None] = {
    "zero": None,
    "const50": {"law": "constant", "delay_ms": 50.0},
    "const100": {"law": "constant", "delay_ms": 100.0},
    "jitter": QUEUE_PRIMARY,
    "two_state": TWO_STATE,
}


def extra(root: Path, law: str) -> dict:
    return {**G4.continuous_extra(root), **queue_extra(LAWS[law])}


def fixed(h: float | None) -> S.Arm:
    return E3.cue_arm(h)


def age_arm(h: float, mode: str = "queue", stream: tuple | None = None, aid: str | None = None) -> S.Arm:
    ident = aid or (f"AGE{int(h)}" if mode == "queue" else f"AGESH{int(h)}")
    return S.Arm(ident, "glrt_uniform", True, placement="horizon", cooldown_ms=0.0, horizon_ms=float(h), role="age" if mode == "queue" else "age_shuffled",
                 age_correction=mode, age_stream_ms=stream)


SENSING = [E3.A0] + E3.CURVE + E3.GRID
FIXED = [fixed(None)] + [fixed(h) for h in FIXED_H]


def run(root: Path, name: str, seeds: list[int], arms: list[S.Arm], th: dict, workers: int, law: str, state: dict | None = None,
        cap: float = CAP, gen: str = "continuous") -> list[dict]:
    P4.assert_fresh(root)
    ex = extra(root, law) if gen == "continuous" else {**{"robot": {"task_process": gen}}, **queue_extra(LAWS[law])}
    return S.run_cohort(seeds, arms, th, root / P4.RAW / EV / name, workers, cap, state or E3._state(root), extra=ex)


def load(root: Path, name: str, seeds: list[int]) -> list[dict]:
    return [S._read_gz(root / P4.RAW / EV / name / f"seed_{s}.json.gz") for s in seeds]


def _pw(rows, arms, th, deadline=DEADLINE):
    return {a.id: E3.per_world(rows, a, th, deadline) for a in arms}


def _stats(rows, arms, th):
    return {a.id: E3.arm_stats(E3.per_world(rows, a, th)) for a in arms}


def _event_count(root: Path, seeds: list[int], workers: int) -> dict[str, Any]:
    """Outcome-blind: the generator only."""
    rows = G4._map(root, [(s, "continuous_time", G4.continuous_extra(root)) for s in seeds], min(workers, 56))
    n = [r["n_eligible"] for r in rows]
    return {"worlds": len(seeds), "eligible_events": int(sum(n)), "event_bearing_worlds": int(sum(1 for c in n if c > 0)),
            "empty_worlds": int(sum(1 for c in n if c == 0)), "max_events_per_world": int(max(n))}


# ------------------------------------------------------------------------------------------------- pilot

def _same(rows, a: str, b: str) -> dict[str, Any]:
    looks = sum(1 for r in rows if r["arms"][a]["looks"] == r["arms"][b]["looks"])
    alarms = sum(1 for r in rows if r["arms"][a]["alarms_ns"] == r["arms"][b]["alarms_ns"])
    ledger = sum(1 for r in rows if r["arms"][a]["look_ledger"] == r["arms"][b]["look_ledger"])
    return {"worlds": len(rows), "identical_looks": looks, "identical_alarms": alarms, "identical_ledgers": ledger,
            "all_identical": looks == alarms == ledger == len(rows)}


def stage_pilot(root: Path, workers: int = 56) -> dict[str, Any]:
    """Falsification pilot: (a) the generator effect on A and H316, (b) constant 0/50/100 ms queue delay with the
    equivalence controls AGE316 = H316 (0 ms), AGE316 = H266 (50 ms), AGE316 = H216 (100 ms)."""
    th = E3.thresholds(root)
    seeds = P4.seeds("pilot")
    out: dict[str, Any] = {"protocol": P4.PROTOCOL_VERSION, "worlds": len(seeds)}
    ev = root / P4.EVID / "pilot"
    st = E3._state(root)
    # (a) generator effect: same pilot seeds under each process, zero delay
    gen_arms = [E3.A0, fixed(316.0)]
    gen = {}
    for g in ("legacy", "no_forced_start", "continuous"):
        rows = run(root, f"gen_{g}", seeds, gen_arms, th, workers, "zero", st, gen="continuous" if g == "continuous" else g)
        s = _stats(rows, gen_arms, th)
        idx = np.random.default_rng(BOOT_SEED).integers(0, len(rows), size=(2000, len(rows)))
        tab = E3.event_table(rows, gen_arms, th)
        v = E3.vstat(tab, "A", "H316", None, idx) if len(tab["w"]) else None
        gen[g] = {"stats": s, "H316_vs_A_V_pp": None if v is None else {k: v[k] for k in ("events", "V_pp", "ci95_low", "ci95_high", "wins", "losses")}}
    out["generator_effect"] = gen
    # (b) constant queue delays and equivalence
    arms = [E3.A0] + [fixed(h) for h in (316.0, 266.0, 216.0, 166.0, 116.0)] + [age_arm(316.0)]
    eq, cond_stats = {}, {}
    for law, partner in (("zero", "H316"), ("const50", "H266"), ("const100", "H216")):
        rows = run(root, f"queue_{law}", seeds, arms, th, workers, law, st)
        cond_stats[law] = _stats(rows, arms, th)
        eq[law] = {"age_vs": partner, **_same(rows, "AGE316", partner)}
        # every cue-triggered placement of the correction is identical to the fixed arm's (start slot and residence)
        pl_a = [[(p["start_slot"], p["time_ns"]) for p in r["arms"]["AGE316"]["placements"] if p.get("trigger")] for r in rows]
        pl_f = [[(p["start_slot"], p["time_ns"]) for p in r["arms"][partner]["placements"] if p.get("trigger")] for r in rows]
        eq[law]["identical_trigger_placements"] = sum(a == b for a, b in zip(pl_a, pl_f))
    out["equivalence"] = eq
    out["constant_delay_stats"] = cond_stats
    out["equivalence_all_pass"] = all(v["all_identical"] for v in eq.values())
    P4.csv_out(ev / "constant_delay_arms.csv", [{"law": law, "arm": a, **v} for law, d in cond_stats.items() for a, v in d.items()])
    S._write(ev / "pilot_summary.json", out)
    return {"equivalence_all_pass": out["equivalence_all_pass"], "equivalence": eq}


# ------------------------------------------------------------------------------------------------- tuning and lock

def _stream(rows, arm_id: str) -> list[float]:
    return [float(p["residence_ms"]) for r in rows for p in r["arms"][arm_id]["placements"]
            if p.get("trigger") and p.get("residence_ms") is not None]


def stage_tune(root: Path, workers: int = 56) -> dict[str, Any]:
    """Every choice, on tuning worlds only: zero-delay horizon h0 (base of the correction), the distribution-tuned fixed
    horizon under each delay law, the sensing-only baseline, and the shuffled-age stream. Writes the comparison lock."""
    ev = root / P4.EVID / EV
    if (ev / "comparison_lock.json").exists():
        raise SystemExit("comparison already locked")
    th = E3.thresholds(root)
    seeds = P4.seeds("tune")
    st = E3._state(root)
    stats: dict[str, dict] = {}
    # sensing-only candidates run once (a sensing-only arm ignores the queue)
    rows_s = run(root, "tune_sensing", seeds, SENSING, th, workers, "zero", st)
    stats["sensing"] = _stats(rows_s, SENSING, th)
    best: dict[str, str] = {}
    rows_j: list[dict] = []
    for law in ("zero", "const100", "jitter", "two_state"):
        rows = run(root, f"tune_{law}", seeds, FIXED, th, workers, law, st)
        if law == "jitter":
            rows_j = rows
        stats[law] = _stats(rows, FIXED, th)
        key = lambda a: (round(stats[law][a.id]["p_fail"], 12), 0.0 if a.horizon_ms is None else a.horizon_ms)
        best[law] = min([a for a in FIXED if a.horizon_ms is not None], key=key).id      # the five declared horizons
    h0 = float(best["zero"][1:])
    # the correction at the zero-delay horizon on the jitter law; its observed residences are the shuffled-age stream
    ages = [age_arm(h0)] + ([age_arm(316.0)] if h0 != 316.0 else [])
    rows_a = run(root, "tune_age_jitter", seeds, ages, th, workers, "jitter", st)
    stats["age_jitter"] = _stats(rows_a, ages, th)
    stream = tuple(round(x, 3) for x in _stream(rows_a, ages[0].id))
    shuffled = age_arm(h0, "shuffled", stream)
    rows_sh = run(root, "tune_age_shuffled", seeds, [shuffled], th, workers, "jitter", st)
    stats["age_shuffled_jitter"] = _stats(rows_sh, [shuffled], th)
    # sensing-only baseline: matched realized cost to the cue arms on the jitter tuning cohort, lowest tuning failure
    ref_cost = float(np.mean([stats["jitter"][f"H{int(h)}"]["cost_pct"] for h in FIXED_H]))
    cand = [a for a in SENSING if abs(stats["sensing"][a.id]["cost_pct"] - ref_cost) <= 0.1
            and abs(stats["sensing"][a.id]["cost_pct"] - ref_cost) <= 0.05 * ref_cost]
    so = min(cand, key=lambda a: (round(stats["sensing"][a.id]["p_fail"], 12), stats["sensing"][a.id]["cost_pct"])) if cand else None
    # outcome-blind final size
    n_final = _event_count(root, P4.seeds("final"), workers)
    use_reserve = n_final["eligible_events"] < 500
    final_worlds = P4.seeds("final") + (P4.seeds("final_reserve") if use_reserve else [])
    # expected precision from tuning discordance of correction vs distribution-tuned fixed (jitter)
    merged = [{**rj, "arms": {**rj["arms"], **ra["arms"]}} for rj, ra in zip(rows_j, rows_a)]
    tab = E3.event_table(merged, [age_arm(h0), fixed(float(best["jitter"][1:]))], th)
    ids = [age_arm(h0).id, best["jitter"]]
    fa_, ff_ = (tab["cls"][ids[0]] != "timely"), (tab["cls"][ids[1]] != "timely")
    n_t = len(fa_)
    disc = float(((fa_ != ff_).sum()) / max(n_t, 1))
    n_exp = n_final["eligible_events"]
    se = 100 * float(np.sqrt(disc / max(n_exp, 1)))
    lock: dict[str, Any] = {
        "protocol": P4.PROTOCOL_VERSION, "task_process": "continuous_time", "task_rate_hz": G4.chosen_rate(root),
        "queue_laws": {k: v for k, v in LAWS.items() if v is not None},
        "zero_delay_horizon_ms": h0, "best_fixed_by_law": best, "sensing_only": None if so is None else so.id,
        "sensing_only_candidates": [a.id for a in cand], "tuning_reference_cost_pct": ref_cost,
        "age_arm": age_arm(h0).id, "age316_arm": "AGE316", "shuffled_arm": shuffled.id, "shuffled_age_stream_ms": list(stream),
        "shuffled_stream_n": len(stream), "tune_stats": stats, "thresholds": th,
        "final_event_count_outcome_blind": n_final, "final_reserve_used": use_reserve,
        "final_worlds": [final_worlds[0], final_worlds[-1], len(final_worlds)],
        "expected_precision": {"tuning_discordance_rate_age_vs_best_fixed": disc, "expected_events": n_exp,
                               "expected_se_pp": se, "expected_95pct_halfwidth_pp": 1.96 * se,
                               "minimum_detectable_effect_pp_80pct_power": 2.8 * se},
        "primary_contrast": f"{age_arm(h0).id} vs {best['jitter']} (distribution-tuned fixed horizon under the jitter law)",
        "holm_family": ["age vs tuned fixed (jitter)", "age vs sensing-only (jitter)"],
        "rules": {"h0": "lowest tuning failure among H316/H266/H216/H166/H116 at zero delay, ties to the smaller horizon",
                  "fixed_per_law": "same rule under each delay law; Himm is run as a reference arm but is not a tuned-fixed candidate",
                  "sensing_only": "within |dcost|<=0.1pp and <=5% of the mean cue-arm tuning cost, lowest tuning failure, ties lower cost",
                  "reserve": "added whole iff the outcome-blind eligible-event count of the final block is < 500"},
    }
    lock["sha256"] = P4.sha_json({k: v for k, v in lock.items() if k != "sha256"})
    for law in ("zero", "const100", "jitter", "two_state"):
        P4.csv_out(ev / f"tuning_fixed_{law}.csv", [{"arm": k, **v} for k, v in stats[law].items()])
    P4.csv_out(ev / "tuning_sensing.csv", [{"arm": k, **v} for k, v in stats["sensing"].items()])
    P4.csv_out(ev / "tuning_age_jitter.csv", [{"arm": k, **v} for d in (stats["age_jitter"], stats["age_shuffled_jitter"]) for k, v in d.items()])
    S._write(ev / "comparison_lock.json", lock)
    return {k: lock[k] for k in ("zero_delay_horizon_ms", "best_fixed_by_law", "sensing_only", "shuffled_stream_n",
                                 "final_event_count_outcome_blind", "final_reserve_used", "expected_precision")}


# ------------------------------------------------------------------------------------------------- analysis

def _lock(root: Path) -> dict[str, Any]:
    return json.loads((root / P4.EVID / EV / "comparison_lock.json").read_text())


def locked_arms(lock: dict[str, Any], tag: str = "jitter") -> list[S.Arm]:
    h0 = float(lock["zero_delay_horizon_ms"])
    stream = tuple(lock["shuffled_age_stream_ms"])
    best = lock["best_fixed_by_law"][tag] if tag in lock["best_fixed_by_law"] else lock["best_fixed_by_law"]["jitter"]
    arms = [E3.A0] + E3.CURVE + ([E3.BY_ID[lock["sensing_only"]]] if lock["sensing_only"] and lock["sensing_only"] not in ("A",) else [])
    arms += [fixed(None)] + [fixed(h) for h in FIXED_H]
    arms += [age_arm(h0)] + ([age_arm(316.0)] if h0 != 316.0 else []) + [age_arm(h0, "shuffled", stream)]
    seen, out = set(), []
    for a in arms:
        if a.id not in seen:
            seen.add(a.id)
            out.append(a)
    return out


def diagnostics_table(rows: list[dict], arms: list[S.Arm], tag: str) -> list[dict]:
    out = []
    for a in arms:
        pl = [p for r in rows for p in r["arms"][a.id]["placements"] if p.get("trigger")]
        res = np.array([p["residence_ms"] for p in pl if p.get("residence_ms") is not None], float)
        mage = np.array([p["cue_age_s"] * 1e3 for p in pl if p.get("cue_age_s") is not None], float)
        fage = np.array([p["forecast_age_ms"] for p in pl if p.get("forecast_age_ms") is not None], float)
        cnt: dict[str, int] = {}
        for r in rows:
            for k, v in (r["arms"][a.id].get("policy_counters") or {}).items():
                cnt[k] = cnt.get(k, 0) + int(v)
        qs = [r["arms"][a.id].get("queue_stats") for r in rows if r["arms"][a.id].get("queue_stats")]
        q = lambda x, p: float(np.quantile(x, p)) if x.size else None
        out.append({"tag": tag, "arm": a.id, "cue_looks": len(pl), "infeasible_proposals": int(sum(r["arms"][a.id]["counters"].get("n_infeasible_proposals") or 0 for r in rows)),
                    "residence_ms_q10": q(res, .1), "residence_ms_q50": q(res, .5), "residence_ms_q90": q(res, .9),
                    "measurement_age_ms_q50": q(mage, .5), "measurement_age_ms_q90": q(mage, .9),
                    "forecast_age_ms_q50": q(fage, .5), "forecast_age_ms_q90": q(fage, .9),
                    "skipped_remaining": cnt.get("skipped_remaining", 0), "skipped_timestamp": cnt.get("skipped_timestamp", 0),
                    "displaced_baseline_looks": cnt.get("displaced_baseline", 0),
                    "stale_drops": int(sum(x["n_stale_drops"] for x in qs)), "forecasts_created": int(sum(x["n_forecasts"] for x in qs)),
                    "unfinished_looks": int(sum(r["arms"][a.id]["counters"].get("n_unfinished_looks") or 0 for r in rows))})
    return out


def analyse(rows: list[dict], arms: list[S.Arm], th: dict, pairs: list[tuple[str, str, str]], tag: str,
            deadline: float = DEADLINE, out: Path | None = None, holm_names: list[str] | None = None) -> dict[str, Any]:
    ids = [a.id for a in arms]
    pws = {a.id: E3.per_world(rows, a, th, deadline) for a in arms}
    tab = E3.event_table(rows, arms, th, deadline)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(rows), size=(BOOT_B, len(rows)))
    arm_rows, fa = [], {}
    for a in arms:
        s = E3.arm_stats(pws[a.id])
        f = P.fa_stats(pws[a.id])
        fa[a.id] = f
        arm_rows.append({"tag": tag, "arm": a.id, "role": a.role, "events": s["events"], "timely": s["timely"], "late": s["late"],
                         "missed": s["missed"], "p_fail": s["p_fail"], "cost_pct": s["cost_pct"], "fa_alarms": f["alarms"],
                         "fa_idle_min": f["idle_min"], "fa_rate_per_min": f["rate_per_min"], "fa_ub95_used": f["ub95_used_per_min"],
                         "fa_class": P.classify_fa(f)})
    strict = E3.strict_mask(tab)
    crow = []
    for name, comp, cand in pairs:
        if comp not in ids or cand not in ids or comp == cand:
            continue
        cc, cd = E3.arm_stats(pws[comp])["cost_pct"], E3.arm_stats(pws[cand])["cost_pct"]
        matched = abs(cd - cc) <= 0.1 and abs(cd - cc) <= 0.05 * cc
        for weighting, mask, mode in (("event-weighted", None, "event"), ("world-weighted", None, "world"),
                                      ("strict one event per world", strict, "event")):
            r = E3.vstat(tab, comp, cand, mask, idx, mode)
            crow.append({"tag": tag, "contrast": name, "comparator": comp, "candidate": cand, "estimate": weighting,
                         "cost_comparator_pct": cc, "cost_candidate_pct": cd, "dcost_pp": cd - cc, "cost_matched_direct": bool(matched),
                         "fa_pass_comparator": P.classify_fa(fa[comp]), "fa_pass_candidate": P.classify_fa(fa[cand]), **r})
    holm = {}
    if holm_names:
        from .phase3_gate import holm as holm_fn
        fam = {c["contrast"]: c["p_two_sided"] for c in crow if c["estimate"] == "event-weighted" and c["contrast"] in holm_names}
        holm = {"p_two_sided": fam, "holm_adjusted": holm_fn(fam)} if fam else {}
    sens = [a.id for a in arms if a.role in ("curve", "grid") or a.id in ("A",) or a.role == "sensing"]
    cue = [a.id for a in arms if a.role in ("cue", "age", "age_shuffled")]
    fr = S.interpolated_gap(E3._worlds_for_frontier(rows, pws), cue, sens, BOOT_B, BOOT_SEED) if sens and cue else []
    diag = diagnostics_table(rows, [a for a in arms if a.comms], tag)
    res = {"tag": tag, "arms": arm_rows, "contrasts": crow, "frontier": fr, "holm": holm, "diagnostics": diag, "n_worlds": len(rows),
           "n_event_worlds": int(len(set(tab["w"].tolist()))), "n_events": int(len(tab["w"])),
           "classes": {k: {c: int((v == c).sum()) for c in ("timely", "late", "missed")} for k, v in tab["cls"].items()}}
    if out is not None:
        P4.csv_out(out / f"arms_{tag}.csv", arm_rows)
        P4.csv_out(out / f"contrasts_{tag}.csv", crow)
        P4.csv_out(out / f"frontier_{tag}.csv", [{"tag": tag, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}} for r in fr])
        P4.csv_out(out / f"fa_exposure_{tag}.csv", [{"tag": tag, "arm": k, **v} for k, v in fa.items()])
        P4.csv_out(out / f"decision_diagnostics_{tag}.csv", diag)
        P4.csv_out(out / f"per_event_{tag}.csv", [{"seed": tab["seeds"][w], "event": int(e), "onset_ms": float(o), **{a: str(tab["cls"][a][j]) for a in ids}}
                                                  for j, (w, e, o) in enumerate(zip(tab["w"], tab["event"], tab["onset_ms"]))])
        P4.csv_out(out / f"per_world_{tag}.csv", [{"seed": r["seed"], "eligible_events": pws[ids[0]][k]["eligible"], "exogenous_hash": r["exogenous_hash"],
                                                  "physical_hash": r["physical_hash"], "idle_s": pws[ids[0]][k]["idle_s"],
                                                  **{f"{a}_timely": pws[a][k]["timely"] for a in ids},
                                                  **{f"{a}_cost_pct": 100 * pws[a][k]["realized"] for a in ids},
                                                  **{f"{a}_fa": pws[a][k]["false_alarms"] for a in ids}} for k, r in enumerate(rows)])
    return res


def primary_pairs(lock: dict[str, Any], tag: str = "jitter") -> list[tuple[str, str, str]]:
    age, bf = lock["age_arm"], lock["best_fixed_by_law"][tag]
    so = lock["sensing_only"] or "A"
    return [("PRIMARY: age correction vs distribution-tuned fixed (jitter)", bf, age),
            ("PRIMARY: age correction vs best sensing-only", so, age),
            ("age correction vs H316 (unchanged)", "H316", age),
            ("age correction vs shuffled-age control", lock["shuffled_arm"], age),
            ("tuned fixed vs best sensing-only", so, bf),
            ("H316 vs best sensing-only", so, "H316"),
            ("H316 vs tuned fixed (jitter)", "H316", bf),
            ("age correction vs immediate cue", "Himm", age),
            ("shuffled-age control vs tuned fixed", bf, lock["shuffled_arm"]),
            ("AGE316 vs age correction", "AGE316", age)]


def stage_eval_final(root: Path, workers: int = 56) -> dict[str, Any]:
    """One-use independent development evaluation under the primary jitter law (run only after the lock is committed)."""
    ev = root / P4.EVID / EV
    lock = _lock(root)
    res_path = ev / "final" / "summary_final.json"
    if res_path.exists():
        raise SystemExit("the final cohort is one-use: summary_final.json exists")
    th = lock["thresholds"]
    arms = locked_arms(lock)
    seeds = P4.seeds("final") + (P4.seeds("final_reserve") if lock["final_reserve_used"] else [])
    rows = run(root, "final", seeds, arms, th, workers, "jitter")
    out = analyse(rows, arms, th, primary_pairs(lock), "final", out=ev / "final",
                  holm_names=["PRIMARY: age correction vs distribution-tuned fixed (jitter)", "PRIMARY: age correction vs best sensing-only"])
    out["lock_sha256"] = lock["sha256"]
    for dl in (100.0, 300.0):
        r2 = analyse(rows, arms, th, primary_pairs(lock), f"final_deadline{int(dl)}", deadline=dl, out=ev / "final")
        out[f"deadline_{int(dl)}"] = {"contrasts": [c for c in r2["contrasts"] if c["estimate"] == "event-weighted"]}
    S._write(res_path, out)
    return {"events": out["n_events"], "worlds": out["n_worlds"], "holm": out["holm"]}


SECONDARY = ("two_state", "zero", "const100")


def stage_eval_secondary(root: Path, workers: int = 56) -> dict[str, Any]:
    """Matched-mean correlated two-state delay, zero delay and constant 100 ms on separate worlds (never read as a paired
    delay effect). Each condition compares against the fixed horizon tuned for that same law."""
    ev = root / P4.EVID / EV
    lock = _lock(root)
    if not (ev / "final" / "summary_final.json").exists():
        raise SystemExit("run eval_final first")
    th = lock["thresholds"]
    h0 = float(lock["zero_delay_horizon_ms"])
    stream = tuple(lock["shuffled_age_stream_ms"])
    out = {}
    for law in SECONDARY:
        bf_id = lock["best_fixed_by_law"]["zero" if law == "zero" else law] if law in lock["best_fixed_by_law"] else lock["best_fixed_by_law"]["jitter"]
        bf = fixed(float(bf_id[1:]))
        arms = [E3.A0] + E3.CURVE + ([E3.BY_ID[lock["sensing_only"]]] if lock["sensing_only"] not in (None, "A") else []) + \
               [fixed(316.0), bf, age_arm(h0), age_arm(h0, "shuffled", stream)]
        seen, uniq = set(), []
        for a in arms:
            if a.id not in seen:
                seen.add(a.id)
                uniq.append(a)
        rows = run(root, f"secondary_{law}", P4.seeds("secondary"), uniq, th, workers, law)
        so = lock["sensing_only"] or "A"
        pairs = [(f"age correction vs tuned fixed ({law})", bf.id, age_arm(h0).id), (f"age correction vs best sensing-only ({law})", so, age_arm(h0).id),
                 (f"age correction vs H316 ({law})", "H316", age_arm(h0).id), (f"age correction vs shuffled ({law})", age_arm(h0, "shuffled", stream).id, age_arm(h0).id),
                 (f"H316 vs best sensing-only ({law})", so, "H316"), (f"tuned fixed vs best sensing-only ({law})", so, bf.id)]
        r = analyse(rows, uniq, th, pairs, law, out=ev / "secondary")
        out[law] = {"events": r["n_events"], "worlds": r["n_worlds"], "best_fixed": bf.id}
    S._write(ev / "secondary" / "summary_secondary.json", out)
    return out


def stage_verify_replay(root: Path, workers: int = 4) -> dict[str, Any]:
    """Deterministic replay: regenerate four locked final worlds from an empty directory and compare to the saved records."""
    ev = root / P4.EVID / EV
    lock = _lock(root)
    arms = locked_arms(lock)
    seeds = P4.seeds("final")[:4]
    d = root / P4.RAW / EV / "replay"
    assert not d.exists() or not any(d.glob("seed_*.json.gz")), "replay directory must start empty"
    P4.assert_fresh(root)
    S.run_cohort(seeds, arms, lock["thresholds"], d, workers, CAP, E3._state(root), extra=extra(root, "jitter"))
    same = {}
    for s in seeds:
        a, b = S._read_gz(root / P4.RAW / EV / "final" / f"seed_{s}.json.gz"), S._read_gz(d / f"seed_{s}.json.gz")
        same[str(s)] = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    out = {"seeds": seeds, "identical": same, "all_identical": all(same.values())}
    S._write(ev / "replay_check.json", out)
    return out
