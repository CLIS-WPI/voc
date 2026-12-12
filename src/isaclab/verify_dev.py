"""Independent recomputation of the development study from its raw per-world records.

Nothing here imports the scorer, the engine or the reduction code. The reference
scorer is written from the evaluation rules in the specification, so a bug that is
shared by `metrics.score_episode` and the study reduction cannot hide in both.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def reference_score(events, alarms_ns, deadline_ns, warmup_ns, duration_ns, post_ns=100_000_000,
                    early_ns=1_000_000_000) -> dict[str, Any]:
    """Event matching and false-alarm exposure from the written rules.

    An alarm is timely if it falls in [onset, onset + deadline] of an event not yet
    credited, late if it falls after the deadline but no later than end + 100 ms of an
    uncredited event. Any other alarm is a false alarm unless it lies inside an event's
    [onset, end + 100 ms] window. Alarms before warm-up are ignored. Idle exposure is the
    time after warm-up outside every [onset, end + 100 ms].
    """
    ev = sorted(events, key=lambda e: e["onset_ns"])
    credited = [None] * len(ev)
    false = early = dup = 0
    for a in sorted(a for a in alarms_ns if warmup_ns <= a <= duration_ns):
        pick = next((i for i, e in enumerate(ev) if credited[i] is None
                     and e["onset_ns"] <= a <= e["onset_ns"] + deadline_ns), None)
        if pick is not None:
            credited[pick] = "timely"
            continue
        pick = next((i for i, e in enumerate(ev) if credited[i] is None
                     and e["onset_ns"] + deadline_ns < a <= e["end_ns"] + post_ns), None)
        if pick is not None:
            credited[pick] = "late"
            continue
        inside = any(e["onset_ns"] <= a <= e["end_ns"] + post_ns for e in ev)
        before = any(0 < e["onset_ns"] - a <= early_ns for e in ev)
        if before:
            early += 1
        if inside:
            dup += 1
        if before or not inside:
            false += 1
    intervals = sorted((max(e["onset_ns"], warmup_ns), e["end_ns"] + post_ns) for e in ev)
    covered = 0
    cur_lo = cur_hi = None
    for lo, hi in intervals:
        hi = min(hi, duration_ns)
        if hi <= lo:
            continue
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                covered += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        covered += cur_hi - cur_lo
    idle = (duration_ns - warmup_ns) - covered
    return {"timely": credited.count("timely"), "late": credited.count("late"),
            "missed": credited.count(None), "false_alarms": false, "early": early,
            "duplicate": dup, "idle_s": idle / 1e9, "n_eligible": len(ev)}


def reference_alarms(looks, threshold, refractory_ns=1_000_000_000) -> list[int]:
    out, reset = [], -1
    for t_ns, z, _n, _why in sorted(looks):
        if z is None or t_ns < reset:
            continue
        if z >= threshold:
            out.append(t_ns)
            reset = t_ns + refractory_ns
    return out


def _load(dirpath: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(dirpath.glob("seed_*.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def _pct_diff_boot(el, tl, er, tr, b, seed):
    rng = np.random.default_rng(seed)
    n = len(el)
    out = []
    for _ in range(b):
        ix = rng.integers(0, n, n)
        de, dr = sum(el[i] for i in ix), sum(er[i] for i in ix)
        if de and dr:
            out.append(100 * ((1 - sum(tl[i] for i in ix) / de) - (1 - sum(tr[i] for i in ix) / dr)))
    return out


def verify_run(root: Path, tag: str) -> dict[str, Any]:
    ev_dir = Path(root) / "evidence/integration-20261212" / tag
    summary = json.loads((ev_dir / "summary.json").read_text())
    manifest = json.loads((ev_dir / "manifest_before_generation.json").read_text())
    rows = _load(Path(manifest["raw_dir"]) / "evaluation")
    thresholds = summary["thresholds"]
    problems: list[str] = []
    checks: dict[str, Any] = {"worlds": len(rows)}

    arms_meta = {a["arm"]: a for a in summary["arms"]}
    group_of = {}
    for a in json.loads((ev_dir / "calibration_map.json").read_text())["arms"]:
        geom = "endpoint" if a["policy"] == "glrt_endpoint" else "uniform"
        group_of[a["id"]] = f"{geom}_n{a['n']}_g{int(a['gap_ms'])}"

    mismatches = replay_mismatch = invariant_fail = 0
    totals: dict[str, dict[str, float]] = {a: {"timely": 0, "elig": 0, "fa": 0, "idle": 0.0}
                                           for a in arms_meta}
    for r in rows:
        for aid, p in r["arms"].items():
            ref = reference_score(r["events"], p["alarms_ns"], r["deadline_ns"],
                                  r["warmup_ns"], r["duration_ns"])
            sc = p["score"]
            for key in ("timely", "late", "missed", "false_alarms", "n_eligible"):
                if int(ref[key]) != int(sc[key]):
                    mismatches += 1
                    problems.append(f"seed {r['seed']} arm {aid}: {key} ref={ref[key]} stored={sc[key]}")
            if abs(ref["idle_s"] - sc["idle_s"]) > 1e-6:
                mismatches += 1
                problems.append(f"seed {r['seed']} arm {aid}: idle ref={ref['idle_s']} stored={sc['idle_s']}")
            th = thresholds.get(group_of[aid])
            if th is not None:
                rep = reference_alarms(p["looks"], float(th))
                eng = sorted(int(a) for a in p["alarms_ns"])
                # engine alarms are stamped on slot boundaries; the look time is the
                # completion time, which is the same slot grid.
                if rep != eng:
                    replay_mismatch += 1
                    problems.append(f"seed {r['seed']} arm {aid}: replayed alarms differ "
                                    f"({len(rep)} vs {len(eng)})")
            c = p["counters"]
            led = p["look_ledger"]
            inv_ok = (
                c["n_detector_attempted"] == c["n_detector_invalid"] + c["n_detector_scored"]
                and c["n_detector_scored"] == c["n_detector_threshold_tested"]
                and len(p["alarms_ns"]) + c["n_refractory_suppressed"] <= c["n_detector_threshold_tested"]
                and len(led) == c["n_look_requests"]
                and sum(1 for L in led if L["outcome"] != "expired_at_episode_end")
                == c["n_detector_attempted"]
                and c["n_unfinished_looks"] == sum(1 for L in led if L["outcome"] == "expired_at_episode_end")
                and sum(1 for L in led if L["outcome"] == "scored") == c["n_detector_scored"])
            if not inv_ok:
                invariant_fail += 1
                problems.append(f"seed {r['seed']} arm {aid}: counter/ledger invariant {c} ledger={len(led)}")
            t = totals[aid]
            t["timely"] += sc["timely"]
            t["elig"] += sc["n_eligible"]
            t["fa"] += sc["false_alarms"]
            t["idle"] += sc["idle_s"]
    checks["score_mismatches"] = mismatches
    checks["alarm_replay_mismatches"] = replay_mismatch
    checks["counter_ledger_invariant_failures"] = invariant_fail

    # Summary table recomputed from the raw totals.
    summ_bad = 0
    for aid, t in totals.items():
        m = arms_meta[aid]
        if m["timely"] != t["timely"] or m["eligible"] != t["elig"] or m["false_alarms"] != t["fa"] \
                or abs(m["idle_s"] - t["idle"]) > 1e-6:
            summ_bad += 1
            problems.append(f"summary row for {aid} does not match raw totals")
    checks["summary_rows_inconsistent"] = summ_bad

    # CSV agrees with raw: per_world totals per arm.
    pw = list(csv.DictReader((ev_dir / "per_world.csv").open(encoding="utf-8")))
    csv_bad = 0
    for aid, t in totals.items():
        if sum(int(float(r[f"{aid}_timely"])) for r in pw) != t["timely"]:
            csv_bad += 1
            problems.append(f"per_world.csv timely total for {aid} differs from raw")
    checks["per_world_csv_inconsistent"] = csv_bad

    # Cap: realized slot fraction never exceeds the declared cap (+ one slot of slack).
    cap = float(manifest["budget_fraction"])
    over = [(r["seed"], aid) for r in rows for aid, p in r["arms"].items()
            if p["scheduler"]["realized_fraction"] > cap + 1e-3]
    checks["worlds_over_cap"] = len(over)
    if over:
        problems.append(f"realized fraction above the cap in {len(over)} world-arms")

    # Independent bootstrap for every reported paired contrast.
    boot_bad = 0
    check_boot = []
    for c in summary["paired"]:
        left, right = c["contrast"].split("-")
        el = [r["arms"][left]["score"]["n_eligible"] for r in rows]
        tl = [r["arms"][left]["score"]["timely"] for r in rows]
        er = [r["arms"][right]["score"]["n_eligible"] for r in rows]
        tr = [r["arms"][right]["score"]["timely"] for r in rows]
        point = 100 * ((1 - sum(tl) / sum(el)) - (1 - sum(tr) / sum(er)))
        boots = _pct_diff_boot(el, tl, er, tr, 5000, 987654)
        lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
        # The point estimate is deterministic and must match exactly. The interval ends
        # are Monte Carlo quantities from a different seed and resample count, so they
        # only need to agree within the resolution of the data (one event is worth
        # 100/events pp) plus a small Monte Carlo allowance.
        step = 100.0 / max(1, sum(el))
        tol = max(0.75, 3.0 * step)
        ok = (abs(point - c["difference_pp"]) < 1e-9
              and abs(lo - c["ci95_pp"][0]) < tol and abs(hi - c["ci95_pp"][1]) < tol)
        boot_bad += (not ok)
        check_boot.append({"contrast": c["contrast"], "point_stored": c["difference_pp"],
                           "point_recomputed": point, "ci_stored": c["ci95_pp"],
                           "ci_recomputed_5000": [lo, hi], "agree": bool(ok)})
        if not ok:
            problems.append(f"paired contrast {c['contrast']} not reproduced")
    checks["paired_contrasts"] = check_boot
    checks["paired_contrasts_not_reproduced"] = boot_bad
    snip = ev_dir / "results_snippet.md"
    if snip.exists() and not snippet_current(snip.read_text(encoding="utf-8"), summary):
        problems.append("results_snippet.md is stale: it no longer matches summary.json")
    checks["results_snippet_checked"] = snip.exists()
    ok = not problems
    out = {"tag": tag, "ok": ok, "problem_count": len(problems), "problems": problems[:50],
           "checks": checks}
    (ev_dir / "verification.json").write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    return out


def snippet_current(text: str, summary: dict[str, Any]) -> bool:
    """True when a written Results snippet still matches the numbers it was built from."""
    return text == render_results(summary)


def render_results(summary: dict[str, Any]) -> str:
    """Deterministic text for the Results snippet; verification re-renders and compares."""
    by = {a["arm"]: a for a in summary["arms"]}
    lines = [f"Development evidence, {summary['tag']}; {summary['n_evaluation_worlds']} evaluation worlds."]
    for a in ("A", "B", "C", "D", "S"):
        if a in by:
            r = by[a]
            lines.append(f"- {a}: {r['timely']}/{r['eligible']} timely, {r['false_alarms']} false alarms "
                         f"in {r['idle_s'] / 60:.1f} idle min, used-slot fraction "
                         f"{100 * r['used_slot_fraction_mean']:.2f}%.")
    for c in summary["paired"]:
        lo, hi = c["ci95_pp"]
        lines.append(f"- {c['contrast']}: {c['difference_pp']:+.1f} pp deadline failure "
                     f"(95% world bootstrap {lo:+.1f} to {hi:+.1f}).")
    if "interaction" in summary:
        i = summary["interaction"]
        lines.append(f"- {i['contrast']}: {i['difference_pp']:+.1f} pp "
                     f"(95% {i['ci95_pp'][0]:+.1f} to {i['ci95_pp'][1]:+.1f}).")
    return "\n".join(lines) + "\n"
