"""Phase 4 reporting: independent reconstruction of the primary contrast, three vector figures, file hashes."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import phase4 as P4

EV = "eval"


def _read(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def stage_recon(root: Path, workers: int = 0) -> dict[str, Any]:
    """Rebuild the primary contrast from the raw per-event rows with code that shares nothing with phase3_eval."""
    ev = root / P4.EVID
    ev_rows = _read(ev / EV / "final" / "per_event_final.csv")
    world_rows = _read(ev / EV / "final" / "per_world_final.csv")
    worlds = sorted({int(r["seed"]) for r in world_rows})
    pos = {s: i for i, s in enumerate(worlds)}
    lock = json.loads((ev / EV / "comparison_lock.json").read_text())
    cand = lock["age_arm"]
    out: dict[str, Any] = {"n_worlds": len(worlds), "n_events": len(ev_rows)}
    contrasts = {"age_vs_tuned_fixed": lock["best_fixed_by_law"]["jitter"], "age_vs_sensing_only": lock["sensing_only"]}
    rng = np.random.default_rng(777)
    idx = rng.integers(0, len(worlds), size=(10_000, len(worlds)))
    for name, comp in contrasts.items():
        num = np.zeros(len(worlds))
        den = np.zeros(len(worlds))
        wins = losses = 0
        for r in ev_rows:
            fc, fd = r[comp] != "timely", r[cand] != "timely"
            w = pos[int(r["seed"])]
            num[w] += float(fc) - float(fd)
            den[w] += 1.0
            wins += int(fc and not fd)
            losses += int(fd and not fc)
        est = 100 * num.sum() / den.sum()
        boot = 100 * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1.0)
        out[name] = {"comparator": comp, "candidate": cand, "V_pp": float(est), "wins": wins, "losses": losses,
                     "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                     "p_two_sided": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))}
    ref = {c["contrast"]: c for c in _read(ev / EV / "final" / "contrasts_final.csv") if c["estimate"] == "event-weighted"}
    chk = {}
    for name, key in (("age_vs_tuned_fixed", "PRIMARY: age correction vs distribution-tuned fixed (jitter)"),
                      ("age_vs_sensing_only", "PRIMARY: age correction vs best sensing-only")):
        pv = float(ref[key]["V_pp"])
        chk[name] = {"pipeline_V_pp": pv, "reconstructed_V_pp": out[name]["V_pp"], "match": bool(abs(pv - out[name]["V_pp"]) < 1e-9),
                     "pipeline_wins_losses": [int(ref[key]["wins"]), int(ref[key]["losses"])],
                     "reconstructed_wins_losses": [out[name]["wins"], out[name]["losses"]]}
    out["check"] = chk
    out["all_match"] = all(c["match"] and c["pipeline_wins_losses"] == c["reconstructed_wins_losses"] for c in chk.values())
    (ev / EV / "reconstruction_check.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    return out


def stage_report(root: Path, workers: int = 0) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.grid": True, "grid.alpha": 0.25})
    ev = root / P4.EVID
    fig_dir = ev / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    prev = root / P4.RAW / "preview"
    prev.mkdir(parents=True, exist_ok=True)

    def save(fig, name, rows):
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(prev / f"{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        P4.csv_out(fig_dir / f"{name}.csv", rows)

    # 1. generator timing: onset histogram by mode
    h = _read(ev / "generator" / "onset_histogram.csv")
    rows = [{"mode": r["mode"], "bin_start_ms": float(r["bin_start_ms"]), "events_per_world": float(r["per_world"])} for r in h]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for m in ("legacy", "no_forced_start", "continuous_time"):
        s = [r for r in rows if r["mode"] == m]
        ax.step([r["bin_start_ms"] / 1000 for r in s], [r["events_per_world"] for r in s], where="post", label=m)
    ax.set_xlabel("event onset in the episode (s)")
    ax.set_ylabel("eligible events per world per bin")
    ax.legend()
    save(fig, "fig1_generator_timing", rows)

    # 2. failure versus queue delay (constant delays, pilot worlds)
    c = _read(ev / "pilot" / "constant_delay_arms.csv")
    dly = {"zero": 0, "const50": 50, "const100": 100}
    keep = ("A", "H316", "H266", "H216", "AGE316")
    rows = [{"delay_ms": dly[r["law"]], "arm": r["arm"], "failure_pct": 100 * float(r["p_fail"]), "events": int(r["events"])}
            for r in c if r["arm"] in keep]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for a in keep:
        s = [r for r in rows if r["arm"] == a]
        ax.plot([r["delay_ms"] for r in s], [r["failure_pct"] for r in s], marker="o", ls="--" if a == "AGE316" else "-", label=a)
    ax.set_xlabel("constant forecast queue delay (ms)")
    ax.set_ylabel("event failure (%)")
    ax.legend(ncol=2)
    save(fig, "fig2_failure_vs_queue_delay", rows)

    # 3. paired gains under jitter
    k = [r for r in _read(ev / EV / "final" / "contrasts_final.csv") if r["estimate"] == "event-weighted"]
    rows = [{"contrast": r["contrast"], "V_pp": float(r["V_pp"]), "ci95_low": float(r["ci95_low"]), "ci95_high": float(r["ci95_high"]),
             "wins": int(r["wins"]), "losses": int(r["losses"])} for r in k]
    fig, ax = plt.subplots(figsize=(6.4, 0.35 * len(rows) + 1.0))
    for i, r in enumerate(rows):
        ax.errorbar(r["V_pp"], i, xerr=[[r["V_pp"] - r["ci95_low"]], [r["ci95_high"] - r["V_pp"]]], fmt="o", color="k")
    ax.axvline(0, color="r", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["contrast"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("V_pp (comparator failure - candidate failure), 95% world-cluster bootstrap CI")
    save(fig, "fig3_paired_gains_jitter", rows)
    return {"figures": 3}


def stage_hashes(root: Path, workers: int = 0) -> dict[str, Any]:
    ev = root / P4.EVID
    lines = []
    for p in sorted(ev.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ev)}")
    (ev / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return {"files": len(lines)}
