#!/usr/bin/env python3
"""Independent recount of the Phase 5 paired results from the saved raw records.

Deliberately imports nothing from `isaclab`: it reads the locked manifests and the per-world gz records, takes each
event's class from the engine's own stored scoring (`classifications`, computed at the locked threshold during the run;
the primary reducer instead re-scores the stored looks), and recomputes the one-event and all-event paired counts, the
exact McNemar tests, the Newcombe intervals, the paired world bootstrap, the trigger counts used for the balance gate and
the cost means. Every number is compared with `results/summary.json`; any disagreement makes the exit status non-zero.

usage: p5_independent_verify.py --raw DIR --evidence DIR --out FILE
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

Z = 1.959963984540054


def comb_cdf_half(k: int, n: int) -> float:
    """P(Bin(n, 1/2) <= k) by exact integer arithmetic."""
    return sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n


def mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * comb_cdf_half(min(b, c), n))


def wilson(k: int, n: int):
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return mid - half, mid + half


def newcombe(n11: int, n10: int, n01: int, n00: int):
    n = n11 + n10 + n01 + n00
    f1, f2 = (n11 + n10), (n11 + n01)                    # comparator and candidate failures
    p1, p2 = f1 / n, f2 / n
    l1, u1 = wilson(f1, n)
    l2, u2 = wilson(f2, n)
    prod = f1 * (n - f1) * f2 * (n - f2)
    if prod == 0:
        phi = 0.0
    else:
        b = n11 * n00 - n10 * n01
        c = b - n / 2 if b > n / 2 else (0.0 if b >= 0 else b)
        phi = c / math.sqrt(prod)
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))
    return lo, hi


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_gz(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def classes_from_stored(arm_rec: dict, n_events: int) -> list[str]:
    first: dict[int, str] = {}
    for c in arm_rec["classifications"]:
        if c["class"] in ("timely", "late") and c["event"] not in first:
            first[c["event"]] = c["class"]
    return [first.get(i, "missed") for i in range(n_events)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="directory with seed_<recipient>.json.gz records")
    ap.add_argument("--evidence", required=True, help="evidence/phase5-... directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev, raw = Path(a.evidence), Path(a.raw)
    lock = json.loads((ev / "lock.json").read_text())
    summ = json.loads((ev / "results" / "summary.json").read_text())
    an = lock["analysis"]
    checks: list[dict] = []

    def check(name: str, ok: bool, detail=None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    rec = list(csv.DictReader(open(ev / "manifests" / "recipient_manifest.csv", newline="")))
    don = list(csv.DictReader(open(ev / "manifests" / "donor_pairing_manifest.csv", newline="")))
    rs = [int(r["recipient_seed"]) for r in rec]
    ds = [int(d["donor_seed"]) for d in don]
    check("manifest hashes equal the lock", sha_file(ev / "manifests" / "recipient_manifest.csv") == lock["files"]["recipient_manifest"]
          and sha_file(ev / "manifests" / "donor_pairing_manifest.csv") == lock["files"]["donor_pairing_manifest"])
    check("pairing is one-to-one, donors unique, disjoint from recipients", len(set(ds)) == len(ds) == len(rs) == len(set(rs)) and not (set(ds) & set(rs)))
    check("pairing rows align", all(int(r["recipient_seed"]) == int(d["recipient_seed"]) and int(r["index"]) == int(d["index"]) for r, d in zip(rec, don)))
    rawman = json.loads((raw.parent / "raw_manifest.json").read_text())
    bad = [n for n, v in rawman.items() if sha_file(raw / n) != v["sha256"]]
    check("raw record checksums", not bad and len(rawman) == len(rec), {"bad": bad[:3], "files": len(rawman)})

    W = len(rec)
    cls = {x: [] for x in "ABC"}
    wid, evi, onset = [], [], []
    trig = {x: np.zeros(W) for x in "BC"}
    real = {x: np.zeros(W) for x in "ABC"}
    gran = {x: np.zeros(W) for x in "ABC"}
    vmin = np.zeros(W)
    ok_counts = True
    for k, r in enumerate(rec):
        row = read_gz(raw / f"seed_{int(r['recipient_seed'])}.json.gz")
        if row["unit"]["donor_seed"] != int(don[k]["donor_seed"]) or row["exogenous_hash"] != r["exogenous_hash"]:
            check("record pairing/hash", False, {"seed": r["recipient_seed"]})
            return 2
        n_ev = len(row["events"])
        if n_ev != int(r["eligible_events"]):
            ok_counts = False
        for x in "ABC":
            c = classes_from_stored(row["arms"][x], n_ev)
            sc = row["arms"][x]["score"]
            if (c.count("timely"), c.count("late"), c.count("missed")) != (sc["timely"], sc["late"], sc["missed"]) or sc["n_eligible"] != n_ev:
                ok_counts = False
            cls[x] += c
            real[x][k] = row["arms"][x]["scheduler"]["realized_fraction"]
            gran[x][k] = row["arms"][x]["scheduler"]["granted_fraction"]
        for i, e in enumerate(row["events"]):
            wid.append(k)
            evi.append(i)
            onset.append(e["onset_ns"])
        for x in "BC":
            trig[x][k] = sum(1 for p in row["arms"][x]["placements"] if p.get("trigger"))
        vmin[k] = (row["duration_ns"] - row["warmup_ns"]) / 6e10
    check("stored classifications agree with stored score counts, manifest event counts", ok_counts)
    wid, evi = np.asarray(wid), np.asarray(evi)
    fail = {x: np.asarray([c != "timely" for c in cls[x]]) for x in "ABC"}

    best: dict[int, tuple[str, int]] = {}
    for j, (w, e) in enumerate(zip(wid, evi)):
        h = hashlib.sha256(f"{an['select_salt']}:{rs[w]}:{int(e)}".encode()).hexdigest()
        if w not in best or h < best[w][0]:
            best[w] = (h, j)
    sel = np.zeros(len(wid), bool)
    for _, j in best.values():
        sel[j] = True
    check("event counts", int(len(wid)) == summ["eligible_events"] and int(sel.sum()) == summ["one_event_sample"] == summ["event_bearing_worlds"],
          {"events": int(len(wid)), "selected": int(sel.sum())})

    pairs = {"B_over_A": ("A", "B"), "B_over_C": ("C", "B"), "C_over_A": ("A", "C")}
    rep = {}
    for name, (x, b) in pairs.items():
        fx, fb = fail[x][sel], fail[b][sel]
        n11, n10 = int((fx & fb).sum()), int((fx & ~fb).sum())
        n01, n00 = int((~fx & fb).sum()), int((~fx & ~fb).sum())
        n = n11 + n10 + n01 + n00
        lo, hi = newcombe(n11, n10, n01, n00)
        mine = {"both_fail": n11, "comparator_fail_candidate_timely": n10, "comparator_timely_candidate_fail": n01, "both_timely": n00, "n": n,
                "V_pp": 100.0 * (n10 - n01) / n, "ci95_low_pp": 100 * lo, "ci95_high_pp": 100 * hi, "p_mcnemar_exact": mcnemar_two_sided(n10, n01)}
        theirs = summ["primary_one_event"][name]
        ok = all(mine[k] == theirs[k] for k in ("both_fail", "comparator_fail_candidate_timely", "comparator_timely_candidate_fail", "both_timely", "n")) \
            and all(abs(mine[k] - theirs[k]) <= 1e-9 * max(1.0, abs(mine[k])) for k in ("V_pp", "ci95_low_pp", "ci95_high_pp", "p_mcnemar_exact"))
        check(f"primary one-event recount {name}", ok, {"recount": mine, "reported": {k: theirs[k] for k in mine}})
        rep[name] = mine
    idv = rep["B_over_A"]["comparator_fail_candidate_timely"] - rep["B_over_A"]["comparator_timely_candidate_fail"] - (
        rep["B_over_C"]["comparator_fail_candidate_timely"] - rep["B_over_C"]["comparator_timely_candidate_fail"]
        + rep["C_over_A"]["comparator_fail_candidate_timely"] - rep["C_over_A"]["comparator_timely_candidate_fail"])
    check("identity V(A,B) = V(C,B) + V(A,C) (net wins)", idv == 0)

    # all-event pooled estimates and the paired world bootstrap (same procedure: default_rng(seed), blocks of 500 draws)
    den = np.bincount(wid, minlength=W).astype(float)
    num = {n: np.bincount(wid, weights=fail[x].astype(float) - fail[b].astype(float), minlength=W) for n, (x, b) in pairs.items()}
    rng = np.random.default_rng(an["bootstrap_seed"])
    boots = {n: [] for n in num}
    drawn = 0
    while drawn < an["bootstrap_b"]:
        m = min(500, an["bootstrap_b"] - drawn)
        idx = rng.integers(0, W, size=(m, W))
        for n in num:
            boots[n].append(100.0 * num[n][idx].sum(1) / np.maximum(den[idx].sum(1), 1.0))
        drawn += m
    for n in num:
        est = 100.0 * num[n].sum() / den.sum()
        bt = np.concatenate(boots[n])
        lo, hi = float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))
        r = summ["pooled_all_event_sensitivity"][n]
        check(f"all-event pooled recount {n}", abs(est - r["event_weighted_V_pp"]) <= 1e-9 and abs(lo - r["ci95_low"]) <= 1e-9 and abs(hi - r["ci95_high"]) <= 1e-9,
              {"recount": [est, lo, hi], "reported": [r["event_weighted_V_pp"], r["ci95_low"], r["ci95_high"]]})

    tb, tc = float(trig["B"].sum()), float(trig["C"].sum())
    gate = [t for t in summ["balance"]["table"] if t["metric"] == "triggers_before_scheduler_per_min"][0]
    check("trigger counts (balance gate)", tb == gate["B_total"] and tc == gate["C_total"], {"B": tb, "C": tc})
    check("balance gate relative difference", tc > 0 and abs((tb - tc) / tc - gate["rel_diff"]) <= 1e-12)
    for x in "ABC":
        arm = [t for t in summ["arms"] if t["arm"] == x][0]
        check(f"realized cost mean {x}", abs(100 * real[x].mean() - arm["realized_cost_pct"]) <= 1e-9 and abs(100 * gran[x].mean() - arm["granted_cost_pct"]) <= 1e-9)
    ok = all(c["ok"] for c in checks)
    json.dump({"all_ok": ok, "checks": checks, "records": W, "note": "no isaclab import; classes from stored engine scoring"}, open(a.out, "w"), indent=2)
    print(json.dumps({"all_ok": ok, "failed": [c["check"] for c in checks if not c["ok"]]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
