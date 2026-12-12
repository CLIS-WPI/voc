"""Reproduce negative communication value and reconstruct per-event timelines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from isaclab import studies
from isaclab.config import load_config
from isaclab.events import generate_world
from isaclab.experiment import run_episode
from isaclab.metrics import score_episode

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts" / "study-0ba4f0ea665f4eb300d1"
OUT = ROOT / "evidence" / "recovery-20261212"


def score_event(score, index):
    for c in score.classifications:
        if c.get("event") == index:
            return c
    return None


def timeline(ledger, updates, e, deadline_ms):
    onset = int(e["onset_ns"])
    deadline = onset + int(deadline_ms * 1e6)
    looks = []
    if len(ledger):
        for req, g in ledger.groupby("request_ns"):
            g = g.sort_values("apply_ns")
            if g.apply_ns.max() < onset - 100_000_000 or g.apply_ns.min() > deadline + 200_000_000:
                continue
            granted = g[g.granted]
            looks.append({"request_ns": int(req), "first_sample_ns": int(g.apply_ns.min()),
                          "last_sample_ns": int(g.apply_ns.max()),
                          "granted_samples": int(len(granted)),
                          "covers_onset": bool(g.apply_ns.min() <= onset <= g.apply_ns.max())})
    near = [u for u in updates if onset - 100_000_000 <= u["time_ns"] <= deadline + 100_000_000]
    return {"looks": looks, "updates": near}


def main():
    cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
    cfg["scheduler"]["decusum_A"] = 8.0
    model, dens = studies._load_assets(STUDY)
    rows, tl = [], []
    for seed in range(20000, 20150):
        w = generate_world(seed, cfg, "useful")
        ws = studies._stress_world(w, "sham_cue", seed, cfg)
        data = {}
        for name, world, pol, comm in (
            ("fused", w, "fused_s2", True),
            ("nocomms", w, "fused_s2", False),
            ("sham", ws, "fused_s2", True),
        ):
            r = run_episode(world, cfg, pol, densities=dens, model=model,
                            budget_fraction=0.05, seed=seed, comms_enabled=comm)
            sc = score_episode(world, r.alarms_ns, cfg["scheduler"]["deadline_ms"],
                               cfg["study"]["warmup_s"])
            data[name] = (r, sc)
        for i, e in enumerate(w.events):
            if e["onset_ns"] < cfg["study"]["warmup_s"] * 1e9:
                continue
            rec = {"seed": seed, "event_index": i, "onset_ns": int(e["onset_ns"])}
            for name in ("fused", "nocomms", "sham"):
                sc = data[name][1]
                c = score_event(sc, i)
                rec[name + "_class"] = c["class"] if c else "missed"
                rec[name + "_alarm_ns"] = c.get("alarm_ns") if c else None
            rec["negative"] = (rec["nocomms_class"] == "timely" and
                               rec["fused_class"] != "timely")
            for name in ("fused", "nocomms"):
                r, sc = data[name]
                t = timeline(r.ledger, r.detector_updates, e,
                             cfg["scheduler"]["deadline_ms"])
                onset = int(e["onset_ns"]); deadline = onset + int(cfg["scheduler"]["deadline_ms"] * 1e6)
                rec[name + "_covering"] = sum(l["covers_onset"] for l in t["looks"])
                rec[name + "_post_samples"] = sum(
                    l["granted_samples"] for l in t["looks"]
                    if l["first_sample_ns"] <= deadline and l["last_sample_ns"] >= onset)
                rec[name + "_max_W"] = max((u["W_after"] for u in t["updates"]), default=None)
                rec[name + "_near_denied"] = sum(max(0, l["granted_samples"] - l["granted_samples"])
                                                 for l in t["looks"])
                rec[name + "_first_request"] = min((l["request_ns"] for l in t["looks"]), default=None)
                if rec["negative"]:
                    tl.append({"seed": seed, "event_index": i, "policy": name,
                               "class": rec[name + "_class"], **t})
            if rec["negative"]:
                A = cfg["scheduler"]["decusum_A"]
                if rec["fused_covering"] == 0:
                    cause = "no_covering_look"
                elif rec["fused_post_samples"] == 0:
                    cause = "no_post_onset_sample"
                elif rec["fused_class"] == "late":
                    cause = "late_detector"
                elif (rec["fused_max_W"] is not None and rec["fused_max_W"] < A and
                      rec["nocomms_max_W"] is not None and rec["nocomms_max_W"] >= A):
                    cause = "insufficient_evidence"
                else:
                    cause = "scheduling_displacement"
                rec["cause"] = cause
                rec["sensing_delta_ns"] = (rec["fused_first_request"] - rec["nocomms_first_request"]
                                           if rec["fused_first_request"] and rec["nocomms_first_request"] else None)
            rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "negative_value_events.csv", index=False)
    pd.DataFrame(tl).to_csv(OUT / "negative_value_timelines.csv", index=False)
    # paired cluster bootstrap, resampling worlds and recomputing pooled totals
    rng = np.random.default_rng(12345)
    seeds = sorted(d.seed.unique())
    def boot(a, b):
        vals = []
        for _ in range(10000):
            pick = rng.choice(seeds, size=len(seeds), replace=True)
            x = pd.concat([d[d.seed == s] for s in pick])
            ea = x[a + "_class"].eq("timely").sum(); eb = x[b + "_class"].eq("timely").sum()
            n = len(x)
            vals.append((n - ea) / n - (n - eb) / n)
        return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    out = {"events": len(d), "negative_pairs": int(d.negative.sum()),
           "fused_vs_nocomms": boot("fused", "nocomms"),
           "fused_vs_sham": boot("fused", "sham")}
    (OUT / "negative_value_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(d[d.negative][["seed", "event_index", "fused_class", "nocomms_class", "sham_class"]].to_string(index=False))


if __name__ == "__main__":
    main()
