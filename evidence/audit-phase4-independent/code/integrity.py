"""Stage `integrity`: checksums, counts, cross-cohort identity, seed and hash overlap, run order, saved-vs-recomputed labels."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

import audit_lib as L

P4 = Path("/in/phase4-20261213")
P3 = Path("/in/phase3-20261212")
P4I = Path("/in/integration-evidence-phase4")
RAW = Path("/in/raw-phase4/eval")
ART = Path("/in/artifacts")
D = Path("/audit/derived")
OUT = Path("/audit/integrity_container.csv")
rows: list[dict[str, Any]] = []


def add(cid: str, check: str, status: str, detail: str, inputs: str = "") -> None:
    rows.append({"id": cid, "check": check, "status": status, "detail": detail, "inputs": inputs})


def _sum_check() -> None:
    lines = [ln.split(None, 1) for ln in (P4 / "SHA256SUMS").read_text().splitlines() if ln.strip()]
    bad, missing, n = [], [], 0
    listed = set()
    for h, p in lines:
        p = p.strip().lstrip("*")
        listed.add(p)
        f = P4 / p
        if not f.exists():
            missing.append(p)
            continue
        n += 1
        if L.sha256_file(f) != h:
            bad.append(p)
    allf = sorted(str(f.relative_to(P4)) for f in P4.rglob("*") if f.is_file())
    outside = [f for f in allf if f not in listed]
    add("I01", "committed SHA256SUMS verify every listed file", "PASS" if not bad and not missing else "FAIL",
        f"{n} files hashed, {len(bad)} mismatches {bad[:5]}, {len(missing)} listed but absent {missing[:5]}", "phase4-20261213/SHA256SUMS")
    add("I02", "files in the evidence directory but outside the manifest", "INFO" if outside else "PASS",
        f"{len(outside)} files not listed: {outside[:20]}", "phase4-20261213/")


def _lock_check() -> dict[str, Any]:
    lock = json.loads((P4 / "eval/comparison_lock.json").read_text())
    body = {k: v for k, v in lock.items() if k != "sha256"}
    mine = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    rel = json.loads((P4 / "release_decision.json").read_text())
    add("I03", "comparison_lock.json self-hash recomputed", "PASS" if mine == lock["sha256"] else "FAIL",
        f"stored {lock['sha256'][:16]} recomputed {mine[:16]}; release_decision lock_sha256 {rel['lock_sha256'][:16]}"
        f" ({'equal' if rel['lock_sha256'] == lock['sha256'] else 'DIFFERENT'})", "eval/comparison_lock.json")
    cf = json.loads((P3 / "eval/calibration_freeze.json").read_text()) if (P3 / "eval/calibration_freeze.json").exists() else None
    if cf:
        same = cf["thresholds"] == lock["thresholds"]
        add("I04", "Phase 4 lock thresholds equal the Phase 3 calibration freeze", "PASS" if same else "FAIL",
            f"{len(lock['thresholds'])} groups; freeze sha256 {cf.get('sha256', '')[:16]}", "phase3 eval/calibration_freeze.json")
    return lock


def _final_checks(lock: dict[str, Any]) -> None:
    w = L.read_csv(D / "world_final.csv")
    ev = sum(int(r["eligible"]) for r in w)
    bear = sum(1 for r in w if int(r["eligible"]) > 0)
    ok = (len(w), ev, bear, len(w) - bear) == (700, 575, 426, 274)
    add("I05", "final cohort: 700 worlds, 575 eligible events, 426 event-bearing, 274 empty", "PASS" if ok else "FAIL",
        f"recounted {len(w)} / {ev} / {bear} / {len(w) - bear}", "raw final ledgers")
    pre = lock["final_event_count_outcome_blind"]
    add("I06", "outcome-blind final count recorded in the lock equals the realized count", "PASS" if pre["eligible_events"] == ev else "FAIL",
        f"lock preview {pre}; realized {ev}", "eval/comparison_lock.json")
    seeds = [int(r["seed"]) for r in w]
    add("I07", "final worlds are the declared block 62000-62699 with no reserve", "PASS" if seeds == list(range(62000, 62700)) and not lock["final_reserve_used"] else "FAIL",
        f"{seeds[0]}..{seeds[-1]} n={len(seeds)}; reserve_used={lock['final_reserve_used']}", "world_final.csv")
    th_ok = True
    for s in (62000, 62350, 62699):
        r = L.read_json_gz(RAW / "final" / f"seed_{s}.json.gz")
        th_ok &= r["thresholds"] == lock["thresholds"]
    add("I08", "thresholds stored in sampled final ledgers equal the locked thresholds", "PASS" if th_ok else "FAIL", "seeds 62000, 62350, 62699", "raw final")
    # arms in final raw vs lock list
    arms = sorted(L.read_json_gz(RAW / "final" / "seed_62000.json.gz")["arms"])
    add("I09", "arms present in the final ledgers", "INFO", f"{arms}", "raw final")


def _per_event_reconcile() -> None:
    # saved per-event CSVs vs independent derived tables, exact match on keys and labels
    for tag, saved, mine in (("final", P4 / "eval/final/per_event_final.csv", D / "event_final.csv"),
                             ("sec_zero", P4 / "eval/secondary/per_event_zero.csv", D / "event_sec_zero.csv"),
                             ("sec_const100", P4 / "eval/secondary/per_event_const100.csv", D / "event_sec_const100.csv"),
                             ("sec_two_state", P4 / "eval/secondary/per_event_two_state.csv", D / "event_sec_two_state.csv")):
        a, b = L.read_csv(saved), L.read_csv(mine)
        ka = {(r["seed"], r["event"]): r for r in a}
        kb = {(r["seed"], r["event"]): r for r in b}
        keys_ok = ka.keys() == kb.keys() and len(ka) == len(a) == len(b)
        arms = [c for c in a[0] if c not in ("seed", "event", "onset_ms")]
        mism = sum(1 for k in ka if k in kb for arm in arms if ka[k][arm] != kb[k].get(arm))
        onset = max((abs(float(ka[k]["onset_ms"]) - float(kb[k]["onset_ms"])) for k in ka if k in kb), default=0.0)
        dup = len(a) - len(ka)
        add(f"I10_{tag}", f"saved per-event labels equal independent recount ({tag})", "PASS" if keys_ok and mism == 0 and onset < 1e-6 and dup == 0 else "FAIL",
            f"{len(a)} saved rows, {len(b)} recomputed, duplicate keys {dup}, label mismatches {mism} over {len(arms)} arms, max onset diff {onset:.3g} ms", str(saved.name))
    # saved arm counts vs derived world-arm tables
    for tag, saved, mine in (("final", P4 / "eval/final/arms_final.csv", D / "world_arm_final.csv"),
                             ("sec_zero", P4 / "eval/secondary/arms_zero.csv", D / "world_arm_sec_zero.csv"),
                             ("sec_const100", P4 / "eval/secondary/arms_const100.csv", D / "world_arm_sec_const100.csv"),
                             ("sec_two_state", P4 / "eval/secondary/arms_two_state.csv", D / "world_arm_sec_two_state.csv")):
        sa = {r["arm"]: r for r in L.read_csv(saved)}
        tot: dict[str, dict[str, float]] = {}
        for r in L.read_csv(mine):
            t = tot.setdefault(r["arm"], {"timely": 0, "late": 0, "missed": 0, "events": 0, "fa": 0, "idle": 0.0, "cost": 0.0, "n": 0})
            for k, c in (("timely", "timely"), ("late", "late"), ("missed", "missed"), ("events", "eligible"), ("fa", "false_alarms")):
                t[k] += int(r[c])
            t["idle"] += float(r["idle_s"])
            t["cost"] += float(r["realized_fraction"])
            t["n"] += 1
        bad = []
        for arm, r in sa.items():
            t = tot.get(arm)
            if t is None:
                bad.append((arm, "absent"))
                continue
            if (int(r["timely"]), int(r["late"]), int(r["missed"]), int(r["events"])) != (t["timely"], t["late"], t["missed"], t["events"]):
                bad.append((arm, "counts"))
            if abs(100 * t["cost"] / t["n"] - float(r["cost_pct"])) > 1e-6:
                bad.append((arm, "cost"))
            if int(r["fa_alarms"]) != t["fa"] and "fa_alarms" in r:
                bad.append((arm, "fa"))
        add(f"I11_{tag}", f"saved arm table (timely/late/missed/cost/FA) equals independent recount ({tag})", "PASS" if not bad else "FAIL",
            f"{len(sa)} arms compared; discrepancies {bad[:6]}", saved.name)


def _secondary_checks() -> None:
    laws = ("zero", "const100", "two_state")
    ev = {l: L.read_csv(D / f"event_sec_{l}.csv") for l in laws}
    keys = {l: [(r["seed"], r["event"], r["onset_ms"]) for r in ev[l]] for l in laws}
    same_keys = keys["zero"] == keys["const100"] == keys["two_state"]
    n = len(keys["zero"])
    add("I12", "secondary: 400 worlds, 362 events, identical event keys and onsets across the three laws", "PASS" if same_keys and n == 362 else "FAIL",
        f"{n} events per law; keys identical: {same_keys}", "derived event_sec_*.csv")
    # sensing-only outcomes identical across laws
    sens = [a for a in ev["zero"][0] if a in ("A", "P0", "P60", "P100", "P140", "P250", "P360", "N5_G140")]
    diff = {a: sum(1 for x, y, z in zip(ev["zero"], ev["const100"], ev["two_state"]) if not (x[a] == y[a] == z[a])) for a in sens}
    add("I13", "secondary: sensing-only outcomes are identical across the three delay laws (they ignore forecasts)", "PASS" if not any(diff.values()) else "FAIL",
        f"event-level disagreements per sensing arm {diff}", "derived event_sec_*.csv")
    wz = {l: {r["seed"]: (r["exogenous_hash"], r["physical_hash"]) for r in L.read_csv(D / f"world_sec_{l}.csv")} for l in laws}
    add("I14", "secondary: exogenous and physical hashes identical across laws per world", "PASS" if wz["zero"] == wz["const100"] == wz["two_state"] else "FAIL",
        f"{len(wz['zero'])} worlds", "derived world_sec_*.csv")
    wf = {r["seed"] for r in L.read_csv(D / "world_final.csv")}
    ws = set(wz["zero"])
    add("I15", "secondary worlds are separate from the primary final worlds", "PASS" if not (wf & ws) else "FAIL", f"seed intersection {len(wf & ws)}", "")
    ef = {(r["exogenous_hash"]) for r in L.read_csv(D / "world_final.csv")}
    es = {v[0] for v in wz["zero"].values()}
    add("I16", "secondary and final worlds share no exogenous hash", "PASS" if not (ef & es) else "FAIL", f"hash intersection {len(ef & es)}", "")


def _scan_hash(path: str) -> tuple[str, int, str, str]:
    try:
        with gzip.open(path, "rt") as f:
            r = json.load(f)
        if isinstance(r, dict) and "seed" in r:
            return path, int(r["seed"]), str(r.get("exogenous_hash", "")), str(r.get("physical_hash", ""))
    except Exception:
        pass
    return path, -1, "", ""


def _overlap_checks() -> None:
    ranges = {k: tuple(v["range"]) for k, v in json.loads((P4 / "seed_manifest.json").read_text())["roles"].items()}
    ids: dict[int, str] = {}
    clash = []
    for name, (a, b) in ranges.items():
        for s in range(a, b + 1):
            if s in ids:
                clash.append((s, name, ids[s]))
            ids[s] = name
    add("I17", "Phase 4 declared roles are mutually disjoint", "PASS" if not clash else "FAIL", f"{len(ranges)} roles, {len(ids)} seeds, clashes {clash[:3]}", "seed_manifest.json")
    reserved = [(10000, 11499), (30000, 31599)]
    hit = [s for s in ids if any(a <= s <= b for a, b in reserved)]
    add("I18", "no Phase 4 seed lies in the reserved confirmatory blocks 10000-11499 and 30000-31599", "PASS" if not hit else "FAIL", f"{len(hit)} hits", "seed_manifest.json")
    m3 = json.loads((P3 / "seed_manifest.json").read_text())
    p3r = {k: tuple(v["range"]) for k, v in m3["roles"].items()}
    hit3 = sorted(s for s in ids if any(a <= s <= b for a, b in p3r.values()))
    add("I19", "Phase 4 seeds do not overlap any Phase 3 role range", "PASS" if not hit3 else "FAIL", f"{len(hit3)} hits; Phase 3 roles {sorted(p3r)}", "phase3 seed_manifest.json")
    # seeds on disk in every earlier raw directory
    files = []
    for root, _, fs in os.walk(ART):
        for f in fs:
            if f.endswith(".json.gz"):
                files.append(os.path.join(root, f))
    p4_files = [f for f in files if "/phase4-20261213/" in f]
    prior_files = [f for f in files if "/phase4-20261213/" not in f]
    pat = re.compile(r"seed_(\d+)\.json\.gz$")
    prior_seeds: dict[int, str] = {}
    for f in prior_files:
        m = pat.search(f)
        if m:
            prior_seeds.setdefault(int(m.group(1)), f.split("/artifacts/")[1].split("/")[0])
    inter = sorted(set(ids) & set(prior_seeds))
    add("I20", "Phase 4 seeds are absent from every earlier raw ledger directory on disk", "PASS" if not inter else "FAIL",
        f"{len(prior_files)} earlier ledger files over {len(prior_seeds)} distinct seeds; intersection {len(inter)} {inter[:5]}", "artifacts/{phase2,phase3,integration,prior-session}")
    with Pool(40) as pool:
        scanned = pool.map(_scan_hash, prior_files + [f for f in p4_files], chunksize=16)
    p4set = set(p4_files)
    prior_hash: dict[str, list[str]] = {}
    for path, seed, exo, phy in scanned:
        if seed >= 0 and path not in p4set and exo:
            prior_hash.setdefault(exo, []).append(path)
    p4_exo: dict[str, set[int]] = {}
    for path, seed, exo, phy in scanned:
        if path in p4set and seed >= 0 and exo:
            p4_exo.setdefault(exo, set()).add(seed)
    inter_h = [h for h in p4_exo if h in prior_hash]
    add("I21", "Phase 4 exogenous hashes absent from every earlier raw ledger", "PASS" if not inter_h else "FAIL",
        f"{len(prior_hash)} distinct earlier exogenous hashes scanned from {sum(1 for p, s, e, _ in scanned if p not in p4set and s >= 0)} ledgers; shared with Phase 4: {len(inter_h)}", "raw ledgers")
    # within Phase 4: same exogenous hash for different seeds across roles (tune/final/secondary/pilot), ignoring same-seed duplicates
    role_of = lambda s: ids.get(s, "?")
    multi = {h: sorted(s) for h, s in p4_exo.items() if len({role_of(x) for x in s}) > 1}
    add("I22", "no exogenous hash is shared by worlds of different Phase 4 roles (tune, final, secondary, pilot)", "PASS" if not multi else "FAIL",
        f"{len(p4_exo)} distinct hashes over {sum(len(v) for v in p4_exo.values())} (hash, seed) pairs; cross-role collisions {len(multi)} {list(multi.items())[:2]}", "raw Phase 4 ledgers")
    # parents inside the same role
    dup_in = {h: sorted(s) for h, s in p4_exo.items() if len(s) > 1 and len({role_of(x) for x in s}) == 1}
    add("I23", "exogenous hashes duplicated by different seeds inside one role", "INFO" if dup_in else "PASS", f"{len(dup_in)} duplicated hashes, e.g. {list(dup_in.items())[:3]}", "raw Phase 4 ledgers")


def _timing_checks() -> None:
    def span(d: Path) -> tuple[float, float, int]:
        ts = [f.stat().st_mtime for f in d.glob("seed_*.json.gz")]
        return (min(ts), max(ts), len(ts)) if ts else (0.0, 0.0, 0)
    import datetime as dt
    fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone(dt.timedelta(hours=-5))).strftime("%H:%M:%S")
    parts = {}
    for name in ("tune_sensing", "tune_jitter", "tune_zero", "tune_const100", "tune_two_state", "tune_age_jitter", "tune_age_shuffled", "final",
                 "secondary_zero", "secondary_const100", "secondary_two_state"):
        a, b, n = span(RAW / name)
        parts[name] = (a, b, n)
    lock_m = (P4I / "eval/comparison_lock.json").stat().st_mtime if (P4I / "eval/comparison_lock.json").exists() else None
    proto_m = (P4I / "protocol.md").stat().st_mtime if (P4I / "protocol.md").exists() else None
    summ_m = (P4I / "eval/final/summary_final.json").stat().st_mtime if (P4I / "eval/final/summary_final.json").exists() else None
    desc = {k: f"{fmt(v[0])}-{fmt(v[1])} ({v[2]} files)" for k, v in parts.items()}
    add("I24", "file modification times of raw ledgers (UTC-05, 2026-12-13); order of execution", "INFO",
        f"{desc}; lock file {fmt(lock_m) if lock_m else 'n/a'}; protocol.md {fmt(proto_m) if proto_m else 'n/a'}; summary_final.json {fmt(summ_m) if summ_m else 'n/a'}",
        "raw mtimes; integration worktree evidence mtimes")
    commit_lock = dt.datetime(2026, 12, 13, 1, 2, 11, tzinfo=dt.timezone(dt.timedelta(hours=-5))).timestamp()
    fin = parts["final"]
    tune_end = max(parts[k][1] for k in parts if k.startswith("tune"))
    add("I25", "final ledgers written after the lock commit (5a1588e, 01:02:11) and after every tuning ledger", "PASS" if fin[0] > commit_lock and fin[0] > tune_end else "FAIL",
        f"first final ledger {fmt(fin[0])}, last tuning ledger {fmt(tune_end)}, lock commit 01:02:11", "raw mtimes, git log")
    if lock_m and proto_m:
        add("I26", "protocol.md written after the tuning outcomes and the lock file (tuning data only), before the final run", "INFO" if proto_m > lock_m else "PASS",
            f"lock file {fmt(lock_m)}; protocol.md {fmt(proto_m)}; first final ledger {fmt(fin[0])}. The protocol text was therefore authored after the tuning winner was known.", "mtimes")
    logs = {}
    for n in ("run_eval_final.log", "run_tune.log", "run_pilot.log", "run_eval_secondary.log"):
        p = P4 / "tests" / n
        if p.exists():
            logs[n] = p.read_text()[-900:]
    add("I27", "run logs kept in the evidence directory (tail)", "INFO", json.dumps(logs, indent=None)[:2600], "tests/run_*.log")


def _seed_range_of_raw() -> None:
    for name, (a, b) in {"final": (62000, 62699), "secondary_zero": (64000, 64399), "tune_sensing": (61000, 61599)}.items():
        got = sorted(int(re.search(r"seed_(\d+)", f.name).group(1)) for f in (RAW / name).glob("seed_*.json.gz"))
        add(f"I28_{name}", f"raw ledger set for {name} is exactly the declared seed block", "PASS" if got == list(range(a, b + 1)) else "FAIL", f"{len(got)} files", name)


def _recompute_summary() -> None:
    s = json.loads((D / "extract_summary.json").read_text())
    tot = sum(v["world_arm_pairs"] for v in s.values())
    bad = {k: (v["world_arm_pairs"] - v["ok_alarms"], v["world_arm_pairs"] - v["ok_score"], v["world_arm_pairs"] - v["ok_classes"]) for k, v in s.items()
           if not (v["ok_alarms"] == v["ok_score"] == v["ok_classes"] == v["world_arm_pairs"])}
    add("I29", "independent rescoring of every raw (world, arm) ledger reproduces stored alarms, stored scores and stored classifications", "PASS" if not bad else "FAIL",
        f"{tot} (world, arm) pairs over {len(s)} cohorts; disagreements {bad}", "raw ledgers; extract.py")
    add("I30", "scope of the recount", "INFO",
        "The reducer re-derives alarms, timely/late/missed labels, false alarms and idle exposure from saved look scores (z), thresholds and event times. "
        "It does not re-derive the look scores, the forecast, the scheduler grants or event eligibility from the physical simulation; those are taken from the ledger as recorded.", "")


def main() -> None:
    _sum_check()
    lock = _lock_check()
    _final_checks(lock)
    _recompute_summary()
    _per_event_reconcile()
    _secondary_checks()
    _seed_range_of_raw()
    _timing_checks()
    _overlap_checks()
    L.write_csv(OUT, rows, ["id", "check", "status", "detail", "inputs"])
    for r in rows:
        print(f"[{r['status']}] {r['id']} {r['check']}\n      {r['detail'][:400]}")


if __name__ == "__main__":
    main()
