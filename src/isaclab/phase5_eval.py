"""Phase 5 reductions: paired estimators, balance diagnostics, alignment histograms, verdict, figures.

Failure = late or missed. V(X, B) = 100 [P(fail X) - P(fail B)]: positive favours B. The unit of the primary analysis is
one event per event-bearing recipient world (deterministic salted hash), paired across A, B, C. The pooled all-event
estimator with a paired world-cluster bootstrap is a required sensitivity analysis.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import phase2 as P
from . import phase3_eval as E3
from . import phase5 as P5
from . import phase5_run as R

Z = 1.959963984540054


# --------------------------------------------------------------------------------------------- estimators

def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(n11: int, n10: int, n01: int, n00: int, z: float = Z) -> tuple[float, float]:
    """Newcombe (1998, method 10) 95% interval for the paired difference p1 - p2 with p1 = (n11 + n10)/N the comparator
    failure rate and p2 = (n11 + n01)/N the candidate failure rate; n10 = comparator fails, candidate timely."""
    n = n11 + n10 + n01 + n00
    if n == 0:
        return float("nan"), float("nan")
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n, z)
    l2, u2 = wilson(n11 + n01, n, z)
    a = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    if a == 0:
        phi = 0.0
    else:
        b = n11 * n00 - n10 * n01
        c = b - n / 2.0 if b > n / 2.0 else (0.0 if b >= 0 else b)
        phi = c / math.sqrt(a)
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))
    return lo, hi


def mcnemar_exact(n10: int, n01: int) -> float:
    from scipy.stats import binom
    d = n10 + n01
    if d == 0:
        return 1.0
    return float(min(1.0, 2.0 * binom.cdf(min(n10, n01), d, 0.5)))


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def select_mask(seeds_w: list[int], w: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """One eligible event per event-bearing world: the smallest sha256(f'{salt}:{seed}:{event}'). Outcome-blind."""
    keep = np.zeros(len(w), bool)
    best: dict[int, tuple[str, int]] = {}
    for j, (ww, e) in enumerate(zip(w, ev)):
        h = hashlib.sha256(f"{P5.SELECT_SALT}:{seeds_w[ww]}:{int(e)}".encode()).hexdigest()
        if ww not in best or h < best[ww][0]:
            best[ww] = (h, j)
    for _, j in best.values():
        keep[j] = True
    return keep


def paired(fx: np.ndarray, fb: np.ndarray) -> dict[str, Any]:
    """Counts and estimators for comparator X versus candidate B on aligned failure indicators."""
    fx, fb = fx.astype(bool), fb.astype(bool)
    n11, n10 = int((fx & fb).sum()), int((fx & ~fb).sum())
    n01, n00 = int((~fx & fb).sum()), int((~fx & ~fb).sum())
    n = n11 + n10 + n01 + n00
    lo, hi = newcombe_paired(n11, n10, n01, n00)
    return {"n": n, "both_fail": n11, "comparator_fail_candidate_timely": n10, "comparator_timely_candidate_fail": n01,
            "both_timely": n00, "net_wins_for_candidate": n10 - n01, "p_fail_comparator": (n11 + n10) / n if n else None,
            "p_fail_candidate": (n11 + n01) / n if n else None, "V_pp": 100.0 * (n10 - n01) / n if n else None,
            "ci95_low_pp": 100.0 * lo, "ci95_high_pp": 100.0 * hi, "p_mcnemar_exact": mcnemar_exact(n10, n01),
            "discordance": (n10 + n01) / n if n else None}


# --------------------------------------------------------------------------------------------- loading

def raw_dir(root: Path) -> Path:
    return root / P5.RAW / "eval" / "records"


def load_rows(root: Path, man: list[dict]) -> list[dict]:
    rows = []
    for m in man:
        r = S._read_gz(raw_dir(root) / f"seed_{m['recipient_seed']}.json.gz")
        if r is None:
            raise SystemExit(f"missing or unreadable record for recipient {m['recipient_seed']}")
        assert r["unit"]["donor_seed"] == m["donor_seed"] and r["exogenous_hash"] == m["exogenous_hash"], "pairing/hash mismatch"
        rows.append(r)
    return rows


# --------------------------------------------------------------------------------------------- balance

def _per_world_counts(rows: list[dict], arm: str) -> dict[str, np.ndarray]:
    W = len(rows)
    out = {k: np.zeros(W) for k in ("trig", "cue_ticks", "looks_reg", "looks_adm", "granted_all", "granted_trig", "realized", "alarms", "valid_min",
                                    "offered_usable", "offered_runs")}
    src = "donor" if arm == "C" else "recipient"
    for k, r in enumerate(rows):
        a = r["arms"][arm]
        led = {L["gid"]: L for L in a["look_ledger"]}
        tr = r["cue_traces"][arm]
        out["trig"][k] = len(tr)
        out["cue_ticks"][k] = sum(c["n_ticks"] for c in a["cue_log"])
        out["looks_reg"][k] = sum(1 for t in tr if t[3] is not None)
        out["looks_adm"][k] = sum(1 for t in tr if t[3] is not None and led.get(t[3], {}).get("granted", 0) > 0)
        out["granted_all"][k] = sum(L["granted"] for L in a["look_ledger"])
        out["granted_trig"][k] = sum(led[t[3]]["granted"] for t in tr if t[3] in led)
        out["realized"][k] = a["scheduler"]["realized_fraction"]
        out["alarms"][k] = len(a["alarms_ns"])
        out["valid_min"][k] = (r["duration_ns"] - r["warmup_ns"]) / 6e10
        s = r["streams"][src]
        out["offered_usable"][k] = s["n_usable_valid"]
        out["offered_runs"][k] = sum(1 for run in s["runs"] if run[0] * s["step_ns"] >= s["warm_ns"])
    return out


def _boot_ratio(num_b: np.ndarray, num_c: np.ndarray, den: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    b = num_b[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    c = num_c[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    r = b / np.where(c > 0, c, np.nan)
    return float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5)), float(np.nanmean(r))


def _pool(rows: list[dict], arm: str, key: str, ix: int) -> np.ndarray:
    out = []
    for r in rows:
        tr = r["cue_traces"][arm]
        if key == "gap":
            t = sorted(x[0] for x in tr)
            out += [(b - a) / 1e6 for a, b in zip(t, t[1:])]
        else:
            out += [x[ix] for x in tr]
    return np.asarray(out, float)


def balance(rows: list[dict], idx: np.ndarray) -> dict[str, Any]:
    cb, cc = _per_world_counts(rows, "B"), _per_world_counts(rows, "C")
    mins = cb["valid_min"]
    table = []
    metrics = [("offered_usable_forecast_steps_per_min", "offered_usable", "valid_min"), ("offered_usable_runs_per_min", "offered_runs", "valid_min"),
               ("cue_ticks_seen_by_policy_per_min", "cue_ticks", "valid_min"), ("triggers_before_scheduler_per_min", "trig", "valid_min"),
               ("trigger_looks_registered_per_min", "looks_reg", "valid_min"), ("trigger_looks_admitted_per_min", "looks_adm", "valid_min"),
               ("granted_samples_all_looks_per_min", "granted_all", "valid_min"), ("granted_samples_trigger_looks_per_min", "granted_trig", "valid_min"),
               ("realized_cost_fraction_mean", "realized", None), ("observed_alarms_per_min", "alarms", "valid_min")]
    for name, key, den in metrics:
        d = mins if den else np.ones(len(rows))
        tb, tc = float(cb[key].sum()), float(cc[key].sum())
        rb, rc = tb / float(d.sum()), tc / float(d.sum())
        lo, hi, _ = _boot_ratio(cb[key], cc[key], d, idx)
        table.append({"metric": name, "B_total": tb, "C_total": tc, "B_rate": rb, "C_rate": rc, "ratio_B_over_C": rb / rc if rc > 0 else None,
                      "rel_diff": (rb - rc) / rc if rc > 0 else None, "ratio_ci95_low": lo, "ratio_ci95_high": hi,
                      "within_5pct_point": (abs(rb - rc) / rc <= P5.BALANCE_TOL) if rc > 0 else None})
    gate = next(t for t in table if t["metric"] == "triggers_before_scheduler_per_min")
    informative = gate["B_total"] > 0 and gate["C_total"] > 0
    adm_b = cb["looks_adm"].sum() / max(1.0, cb["looks_reg"].sum())
    adm_c = cc["looks_adm"].sum() / max(1.0, cc["looks_reg"].sum())
    from scipy.stats import ks_2samp
    dist = []
    for name, key, ix in (("inter_trigger_gap_ms", "gap", 0), ("trigger_confidence_p", "p", 1), ("delivered_age_ms", "age", 2)):
        xb, xc = _pool(rows, "B", key, ix), _pool(rows, "C", key, ix)
        if key == "age":
            xb, xc = xb * 1e3, xc * 1e3
        q = [0.1, 0.25, 0.5, 0.75, 0.9]
        ks = ks_2samp(xb, xc) if len(xb) and len(xc) else None
        dist.append({"metric": name, "n_B": int(len(xb)), "n_C": int(len(xc)),
                     "B_quantiles": [float(v) for v in np.quantile(xb, q)] if len(xb) else [],
                     "C_quantiles": [float(v) for v in np.quantile(xc, q)] if len(xc) else [],
                     "quantile_levels": q, "ks_stat_descriptive": None if ks is None else float(ks.statistic)})
    phase = {}
    for arm in ("B", "C"):
        t = _pool(rows, arm, "t", 0)
        phase[arm] = {"mod100ms_hist10": [int(v) for v in np.histogram((t % 100e6) / 100e6, bins=10, range=(0, 1))[0]],
                      "mod180ms_hist10": [int(v) for v in np.histogram((t % 180e6) / 180e6, bins=10, range=(0, 1))[0]]}
    return {"table": table, "distributions": dist, "phase": phase, "admission_fraction": {"B": float(adm_b), "C": float(adm_c)},
            "gate_metric": "triggers_before_scheduler_per_min", "gate_relative_difference": gate["rel_diff"],
            "gate_ratio_ci95": [gate["ratio_ci95_low"], gate["ratio_ci95_high"]], "gate_counts": {"B": gate["B_total"], "C": gate["C_total"]},
            "manipulation_informative": bool(informative),
            "balance_ok": bool(informative and gate["within_5pct_point"]),
            "rule": "aggregate offered trigger rate per valid minute; |B - C| / C <= 5% (point estimate), interval and counts reported; "
                    "zero trigger count in either arm => manipulation uninformative; no trimming, rematching or replacement"}


# --------------------------------------------------------------------------------------------- alignment

def alignment(rows: list[dict], lo_ms: int = -1000, hi_ms: int = 500, bin_ms: int = 20) -> dict[str, Any]:
    """Offline event-centred trigger histograms (never used in scheduling). The chance reference pairs each world's
    eligible events with the B triggers of the next recipient world in the manifest (an independent world)."""
    W = len(rows)
    edges = np.arange(lo_ms, hi_ms + bin_ms, bin_ms, dtype=float)
    H = {"B": np.zeros(len(edges) - 1), "C": np.zeros(len(edges) - 1), "chance_B_other_world": np.zeros(len(edges) - 1)}
    n_events = 0
    win = {"B": 0, "C": 0, "chance_B_other_world": 0}
    prec = (-400.0, 0.0)
    for k, r in enumerate(rows):
        onsets = np.asarray([e["onset_ns"] / 1e6 for e in r["events"]], float)
        if onsets.size == 0:
            continue
        n_events += onsets.size
        sources = {"B": r["cue_traces"]["B"], "C": r["cue_traces"]["C"], "chance_B_other_world": rows[(k + 1) % W]["cue_traces"]["B"]}
        for name, tr in sources.items():
            t = np.asarray([x[0] / 1e6 for x in tr], float)
            if t.size == 0:
                continue
            rel = (t[None, :] - onsets[:, None])
            H[name] += np.histogram(rel.ravel(), bins=edges)[0]
            win[name] += int(((rel >= prec[0]) & (rel < prec[1])).any(axis=1).sum())
    return {"bin_edges_ms": edges.tolist(), "events": int(n_events), "counts": {k: v.tolist() for k, v in H.items()},
            "events_with_trigger_in_minus400_to_0ms": win,
            "fraction_of_events_with_trigger_in_minus400_to_0ms": {k: v / n_events if n_events else None for k, v in win.items()},
            "note": "descriptive only; B-C is the value of correct pairing under this sham design, not of every communication feature"}


# --------------------------------------------------------------------------------------------- analysis

def contrasts_spec() -> list[tuple[str, str, str]]:
    return [("B_over_A", "A", "B"), ("B_over_C", "C", "B"), ("C_over_A", "A", "C")]


def _boot_idx(W: int):
    rng = np.random.default_rng(P5.BOOTSTRAP_NAMESPACE["seed"])
    done = 0
    while done < P5.BOOT_B:
        n = min(500, P5.BOOT_B - done)
        yield rng.integers(0, W, size=(n, W))
        done += n


def stage_analyse(root: Path, workers: int = 0) -> dict[str, Any]:
    lock = R._verify_lock(root, strict_tree=False)
    out = root / P5.EVID / "results"
    guard = out / "summary_final.json"
    if guard.exists():
        raise SystemExit("analysis already finalised (one-use guard)")
    done = json.loads((root / P5.RAW / "eval" / "run_complete.json").read_text())
    if done["lock_sha256"] != lock["sha256"]:
        raise SystemExit("run completed under a different lock")
    man = P5.load_manifest(root)
    manifest = json.loads((root / P5.RAW / "eval" / "raw_manifest.json").read_text())
    bad = [n for n, v in manifest.items() if P5.sha_file(raw_dir(root) / n) != v["sha256"]]
    if bad or len(manifest) != len(man):
        raise SystemExit(f"raw records altered or incomplete: {bad[:3]}")
    rows = load_rows(root, man)
    th = R.thresholds(root)
    res, tabs = analyse_rows(rows, man, th, int(lock["event_bearing_recipient_worlds"]), lock["sha256"])
    for name, trows in tabs.items():
        P5.write_csv(out / f"{name}.csv", trows)
    P5.write_json(out / "summary.json", res)
    import shutil
    shutil.copy(root / P5.RAW / "eval" / "raw_manifest.json", out / "raw_manifest.json")
    shutil.copy(root / P5.RAW / "eval" / "run_complete.json", out / "run_complete.json")
    S._write(guard, {"lock_sha256": lock["sha256"], "verdict": res["verdict"], "summary_sha256": P5.sha_file(out / "summary.json")})
    prim, cost, integ = res["primary_one_event"], res["cost_match"], res["integrity"]
    return {"verdict": res["verdict"], "primary": {k: {f: v[f] for f in ("n", "V_pp", "ci95_low_pp", "ci95_high_pp", "p_mcnemar_exact", "net_wins_for_candidate")}
                                                   for k, v in prim.items()}, "balance_ok": res["balance"]["balance_ok"],
            "cost_ok": all(c["matched"] for k, c in cost.items() if k != "C_over_A"), "fa_ok": res["fa_ok"], "integrity_ok": integ["ok"]}


def analyse_rows(rows: list[dict], man: list[dict], th: dict[str, float], target_event_worlds: int, lock_sha: str) -> tuple[dict, dict]:
    """The whole primary reduction on in-memory records: returns the summary dict and the flat tables (no file access)."""
    W = len(rows)
    tab = E3.event_table(rows, R.ARMS, th)
    seeds_w = tab["seeds"]
    sel = select_mask(seeds_w, tab["w"], tab["event"])
    fail = {a.id: (tab["cls"][a.id] != "timely") for a in R.ARMS}
    res: dict[str, Any] = {"protocol": P5.PROTOCOL_VERSION, "lock_sha256": lock_sha, "recipient_worlds": W,
                           "event_bearing_worlds": int(len(set(tab["w"].tolist()))), "eligible_events": int(len(tab["w"])),
                           "one_event_sample": int(sel.sum())}
    classes = {a: {c: int((tab["cls"][a] == c).sum()) for c in ("timely", "late", "missed")} for a in tab["cls"]}
    res["classes_all_events"] = classes
    res["classes_one_event"] = {a: {c: int((tab["cls"][a][sel] == c).sum()) for c in ("timely", "late", "missed")} for a in tab["cls"]}
    # primary
    prim = {}
    for name, x, b in contrasts_spec():
        prim[name] = {"comparator": x, "candidate": b, **paired(fail[x][sel], fail[b][sel])}
    pv = {k: prim[k]["p_mcnemar_exact"] for k in ("B_over_A", "B_over_C")}
    hp = holm(pv)
    for k in ("B_over_A", "B_over_C"):
        prim[k]["p_raw"], prim[k]["p_holm"] = pv[k], hp[k]
    idv = prim["B_over_A"]["net_wins_for_candidate"] - (prim["B_over_C"]["net_wins_for_candidate"] + prim["C_over_A"]["net_wins_for_candidate"])
    res["primary_one_event"] = prim
    res["identity_V_A_B_eq_V_C_B_plus_V_A_C"] = {"net_win_difference": idv, "exact": idv == 0,
                                                 "V_A_B": prim["B_over_A"]["V_pp"], "V_C_B": prim["B_over_C"]["V_pp"], "V_A_C": prim["C_over_A"]["V_pp"]}
    # pooled all-event + world-cluster paired bootstrap (identical indices for every contrast)
    pooled = {}
    num, den_w = {}, np.bincount(tab["w"], minlength=W).astype(float)
    for name, x, b in contrasts_spec():
        d = fail[x].astype(float) - fail[b].astype(float)
        num[name] = np.bincount(tab["w"], weights=d, minlength=W)
    eb = (den_w > 0).astype(float)
    est_ev = {k: 100.0 * v.sum() / den_w.sum() for k, v in num.items()}
    ratew = {k: np.where(den_w > 0, v / np.maximum(den_w, 1), 0.0) for k, v in num.items()}
    est_wd = {k: 100.0 * ratew[k].sum() / eb.sum() for k in num}
    boots_ev = {k: [] for k in num}
    boots_wd = {k: [] for k in num}
    balance_idx_chunks = []
    for idx in _boot_idx(W):
        for k in num:
            boots_ev[k].append(100.0 * num[k][idx].sum(1) / np.maximum(den_w[idx].sum(1), 1.0))
            boots_wd[k].append(100.0 * ratew[k][idx].sum(1) / np.maximum(eb[idx].sum(1), 1.0))
        balance_idx_chunks.append(idx[:100])           # first 100 draws of every chunk (deterministic) feed the balance CI
    for k in num:
        be, bw = np.concatenate(boots_ev[k]), np.concatenate(boots_wd[k])
        pooled[k] = {"event_weighted_V_pp": est_ev[k], "ci95_low": float(np.percentile(be, 2.5)), "ci95_high": float(np.percentile(be, 97.5)),
                     "world_weighted_V_pp": est_wd[k], "world_ci95_low": float(np.percentile(bw, 2.5)), "world_ci95_high": float(np.percentile(bw, 97.5)),
                     "bootstrap_draws": int(len(be)), "sign_agrees_with_primary": bool(np.sign(est_ev[k]) == np.sign(prim[k]["V_pp"])),
                     "difference_from_primary_pp": est_ev[k] - prim[k]["V_pp"]}
    res["pooled_all_event_sensitivity"] = pooled
    res["pooled_note"] = ("event-weighted = ratio of sums over all eligible events (worlds with more events weigh more); world-weighted = mean over "
                          "event-bearing worlds of the per-world failure-rate difference; one-event = one event per event-bearing world (equal world weight). "
                          "Differences between the three are weighting differences.")
    # resources, cost, alarms
    pws = {a.id: E3.per_world(rows, a, th) for a in R.ARMS}
    arms_tab, fa = [], {}
    for a in R.ARMS:
        s = E3.arm_stats(pws[a.id])
        f = P.fa_stats(pws[a.id])
        fa[a.id] = f
        gran = float(np.mean([r["granted"] for r in pws[a.id]]))
        arms_tab.append({"arm": a.id, "role": a.role, "events": s["events"], "timely": s["timely"], "late": s["late"], "missed": s["missed"],
                         "p_fail": s["p_fail"], "granted_cost_pct": 100 * gran, "realized_cost_pct": s["cost_pct"],
                         "observed_alarms_total": int(sum(len(r["arms"][a.id]["alarms_ns"]) for r in rows)),
                         "false_alarms_scored": f["alarms"], "idle_min": f["idle_min"], "fa_rate_per_min": f["rate_per_min"],
                         "fa_ub95_used_per_min": f["ub95_used_per_min"], "fa_class": P.classify_fa(f, P5.FA_LIMIT_PER_MIN)})
    cost = {}
    for name, x, b in contrasts_spec():
        cc = next(t for t in arms_tab if t["arm"] == x)["realized_cost_pct"]
        cd = next(t for t in arms_tab if t["arm"] == b)["realized_cost_pct"]
        cost[name] = {"cost_comparator_pct": cc, "cost_candidate_pct": cd, "dcost_pp": cd - cc,
                      "matched": bool(abs(cd - cc) <= P5.COST_ABS_PP and abs(cd - cc) <= P5.COST_REL * cc)}
    res["arms"], res["cost_match"], res["fa_exposure"] = arms_tab, cost, fa
    res["fa_ok"] = all(t["fa_class"] == "pass" for t in arms_tab)
    # balance and alignment
    bidx = np.concatenate(balance_idx_chunks)[:P5.BOOT_B // 10]
    res["balance"] = balance(rows, bidx)
    res["alignment"] = alignment(rows)
    # integrity
    integ = {"records": len(rows), "raw_manifest_hashes_verified": True, "identity_exact": res["identity_V_A_B_eq_V_C_B_plus_V_A_C"]["exact"],
             "donor_ids_disjoint_from_recipients": not ({r["donor"]["seed"] for r in rows} & {r["seed"] for r in rows}),
             "donors_unique": len({r["donor"]["seed"] for r in rows}) == W,
             "donor_rng_keys_differ_from_recipient": all(r["rng_seeds_sha256"] != r["donor"]["rng_seeds_sha256"] for r in rows),
             "stream_sha_donor_differs": all(r["streams"]["donor"]["sha256"] != r["streams"]["recipient"]["sha256"] for r in rows),
             "one_event_sample_equals_event_bearing_worlds": int(sel.sum()) == res["event_bearing_worlds"],
             "target_met": res["event_bearing_worlds"] >= target_event_worlds and res["event_bearing_worlds"] >= P5.MIN_EVENT_WORLDS}
    integ["ok"] = all(v for v in integ.values() if isinstance(v, bool))
    res["integrity"] = integ
    res["verdict"] = verdict(res)
    al = res["alignment"]
    tabs: dict[str, list[dict]] = {}
    tabs["arms"] = arms_tab
    tabs["primary_one_event"] = [{"contrast": k, **v} for k, v in prim.items()]
    tabs["pooled_all_event"] = [{"contrast": k, **v} for k, v in pooled.items()]
    tabs["cost_match"] = [{"contrast": k, **v} for k, v in cost.items()]
    tabs["fa_exposure"] = [{"arm": k, **v} for k, v in fa.items()]
    tabs["balance_marginals"] = res["balance"]["table"]
    tabs["balance_distributions"] = [{**d, "B_quantiles": json.dumps(d["B_quantiles"]), "C_quantiles": json.dumps(d["C_quantiles"]),
                                      "quantile_levels": json.dumps(d["quantile_levels"])} for d in res["balance"]["distributions"]]
    tabs["alignment_histogram"] = [{"bin_start_ms": al["bin_edges_ms"][i], "bin_end_ms": al["bin_edges_ms"][i + 1],
                                    **{k: al["counts"][k][i] for k in al["counts"]}} for i in range(len(al["counts"]["B"]))]
    tabs["per_world"] = ([{"index": m["index"], "recipient_seed": m["recipient_seed"], "donor_seed": m["donor_seed"],
                                         "eligible_events": pws["A"][k]["eligible"], "exogenous_hash": rows[k]["exogenous_hash"],
                                         "donor_exogenous_hash": rows[k]["donor"]["exogenous_hash"], "idle_s": pws["A"][k]["idle_s"],
                                         **{f"{a}_timely": pws[a][k]["timely"] for a in pws}, **{f"{a}_late": pws[a][k]["late"] for a in pws},
                                         **{f"{a}_missed": pws[a][k]["missed"] for a in pws},
                                         **{f"{a}_realized_cost_pct": 100 * pws[a][k]["realized"] for a in pws},
                                         **{f"{a}_false_alarms": pws[a][k]["false_alarms"] for a in pws},
                                         "B_triggers": len(rows[k]["cue_traces"]["B"]), "C_triggers": len(rows[k]["cue_traces"]["C"])}
                                        for k, m in enumerate(man)])
    tabs["per_event"] = [{"recipient_seed": seeds_w[w], "event": int(e), "onset_ms": float(o), "selected_primary": bool(s),
                          **{a: str(tab["cls"][a][j]) for a in ("A", "B", "C")}}
                         for j, (w, e, o, s) in enumerate(zip(tab["w"], tab["event"], tab["onset_ms"], sel))]
    return res, tabs


def verdict(res: dict[str, Any]) -> dict[str, Any]:
    """The conclusion table of the protocol, applied mechanically. Failed qualifications withhold the affected claim."""
    p = res["primary_one_event"]
    a, c = p["B_over_A"], p["B_over_C"]
    # joint advantage: both lower bounds > 0 and both paired exact tests reject at the prespecified level (an
    # intersection-union rule, no multiplicity adjustment); a standalone claim needs its Holm-adjusted p < alpha
    joint = a["ci95_low_pp"] > 0 and c["ci95_low_pp"] > 0 and a["p_raw"] < P5.ALPHA and c["p_raw"] < P5.ALPHA
    sig_a = a["ci95_low_pp"] > 0 and a["p_holm"] < P5.ALPHA
    sig_c = c["ci95_low_pp"] > 0 and c["p_holm"] < P5.ALPHA
    if joint:
        sig_a = sig_c = True
    fail = []
    if not res["integrity"]["ok"]:
        fail.append("integrity")
    if not res["balance"]["balance_ok"]:
        fail.append("sham_matching")
    if not all(res["cost_match"][k]["matched"] for k in ("B_over_A", "B_over_C")):
        fail.append("cost_match")
    if not res["fa_ok"]:
        fail.append("alarm_exposure")
    if sig_a and sig_c:
        label = "B beats A and C"
        text = "evidence of useful cue alignment and net practical gain in this simulated setting"
    elif sig_c:
        label = "B beats C only"
        text = "alignment helps relative to the sham, practical improvement over uniform sensing is unproven"
    elif sig_a:
        label = "B beats A only"
        text = "net improvement observed, attribution unresolved"
    else:
        label = "neither"
        text = "no demonstrated joint advantage at this precision, stop expanding the simulator"
    withheld = []
    if "integrity" in fail:
        withheld.append("all claims")
    if "sham_matching" in fail:
        withheld.append("attribution of any B-over-C difference to correct pairing")
    if "cost_match" in fail:
        withheld.append("matched-cost claim")
    if "alarm_exposure" in fail:
        withheld.append("alarm-exposure qualification")
    return {"primary_table_row": label, "primary_text": text, "B_over_A_significant": bool(sig_a), "B_over_C_significant": bool(sig_c),
            "joint_advantage": bool(sig_a and sig_c), "failed_conditions": fail, "claims_withheld": withheld,
            "claim_after_qualifications": ("no claim: " + "; ".join(withheld)) if fail else text,
            "holm_adjusted": {"B_over_A": a["p_holm"], "B_over_C": c["p_holm"]},
            "no_equivalence_claim": "nonsignificance is not treated as absence of an effect"}


# --------------------------------------------------------------------------------------------- figures

def stage_figures(root: Path, workers: int = 0) -> dict[str, Any]:
    ev = root / P5.EVID
    return make_figures(json.loads((ev / "results" / "summary.json").read_text()), ev / "figures")


def make_figures(res: dict[str, Any], fdir: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir.mkdir(parents=True, exist_ok=True)
    col = {"B": "#0072B2", "C": "#D55E00", "chance": "#7f7f7f", "A": "#009E73"}
    # Figure 1: both primary effects with intervals (one-event Newcombe; all-event bootstrap as a second marker)
    p, q = res["primary_one_event"], res["pooled_all_event_sensitivity"]
    names = [("B_over_A", "B over A\n(uniform sensing)"), ("B_over_C", "B over C\n(matched sham)")]
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=200)
    rows1 = []
    for i, (k, lab) in enumerate(names):
        y = len(names) - 1 - i
        ax.errorbar(p[k]["V_pp"], y + 0.12, xerr=[[p[k]["V_pp"] - p[k]["ci95_low_pp"]], [p[k]["ci95_high_pp"] - p[k]["V_pp"]]], fmt="o", color=col["B"], capsize=3,
                    label="one event per world (primary)" if i == 0 else None)
        ax.errorbar(q[k]["event_weighted_V_pp"], y - 0.12, xerr=[[q[k]["event_weighted_V_pp"] - q[k]["ci95_low"]], [q[k]["ci95_high"] - q[k]["event_weighted_V_pp"]]],
                    fmt="s", color=col["chance"], capsize=3, label="all events, paired bootstrap (sensitivity)" if i == 0 else None)
        rows1 += [{"contrast": k, "analysis": "one_event_primary", "V_pp": p[k]["V_pp"], "ci_low": p[k]["ci95_low_pp"], "ci_high": p[k]["ci95_high_pp"], "n": p[k]["n"]},
                  {"contrast": k, "analysis": "all_event_bootstrap", "V_pp": q[k]["event_weighted_V_pp"], "ci_low": q[k]["ci95_low"], "ci_high": q[k]["ci95_high"], "n": res["eligible_events"]}]
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(3.0, color="k", lw=0.6, ls=":")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[1] for n in names][::-1])
    ax.set_ylim(-0.6, 1.9)
    ax.set_xlabel("V (pp) = failure(comparator) - failure(B); positive favours B", fontsize=8)
    ax.set_title("Phase 5 primary effects, 95% intervals (dotted line: 3 pp design effect)", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(fdir / "fig1_primary_effects.png")
    plt.close(fig)
    P5.write_csv(fdir / "fig1_primary_effects_source.csv", rows1)
    # Figure 2: B/C alignment and marginal balance
    al, bal = res["alignment"], res["balance"]
    edges = np.asarray(al["bin_edges_ms"])
    ctr = 0.5 * (edges[:-1] + edges[1:])
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.8), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
    ne = max(1, al["events"])
    srcs = [("B", "B (own cue stream)", col["B"]), ("C", "C (donor cue stream)", col["C"]), ("chance_B_other_world", "chance: B triggers, other world", col["chance"])]
    rows2 = [{"panel": "alignment", "series": k, "bin_center_ms": float(c), "triggers_per_event_per_bin": al["counts"][k][i] / ne}
             for k, _l, _c in srcs for i, c in enumerate(ctr)]
    for k, lab, cc in srcs:
        axs[0].step(ctr, np.asarray(al["counts"][k]) / ne, where="mid", color=cc, label=lab, lw=1.2)
    axs[0].axvline(0, color="k", lw=0.6)
    axs[0].set_xlabel("trigger time minus event onset (ms)")
    axs[0].set_ylabel("triggers per event per 20 ms bin")
    axs[0].set_title("Event-centred trigger histogram (offline, never used for scheduling)", fontsize=8)
    axs[0].legend(fontsize=7)
    tb = [t for t in bal["table"] if t["ratio_B_over_C"] is not None]
    for i, t in enumerate(tb):
        axs[1].errorbar(t["ratio_B_over_C"], i, xerr=[[t["ratio_B_over_C"] - t["ratio_ci95_low"]], [t["ratio_ci95_high"] - t["ratio_B_over_C"]]], fmt="o", color=col["B"], capsize=2)
        rows2.append({"panel": "balance", "series": t["metric"], "ratio_B_over_C": t["ratio_B_over_C"], "ci_low": t["ratio_ci95_low"], "ci_high": t["ratio_ci95_high"]})
    axs[1].axvspan(0.95, 1.05, color=col["chance"], alpha=0.2, label="5% tolerance")
    axs[1].axvline(1.0, color="k", lw=0.6)
    axs[1].set_yticks(range(len(tb)))
    axs[1].set_yticklabels([t["metric"].replace("_", " ") for t in tb], fontsize=6)
    axs[1].set_xlabel("B / C (rate ratio, paired bootstrap 95% interval)")
    axs[1].set_title("Marginal balance, B vs C", fontsize=8)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig2_alignment_and_balance.png")
    plt.close(fig)
    P5.write_csv(fdir / "fig2_alignment_and_balance_source.csv", rows2)
    return {"figures": ["fig1_primary_effects.png", "fig2_alignment_and_balance.png"]}
