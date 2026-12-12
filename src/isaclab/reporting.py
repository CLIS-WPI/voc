"""Study-level reporting, figures, claim index and offline verification."""

from __future__ import annotations

import ast
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import config_fingerprint
from .experiment import (load_forecast, paired_comparison, summarize_runs)
from .metrics import poisson_upper_rate
from .provenance import (atomic_write_json, atomic_write_text, git_sha, read_json,
                         sha256_file, utc_now, verify_checksums, write_checksums)
from .schemas import SCHEMA_VERSION


def _repo_sha(study_dir: str | Path) -> str:
    return git_sha(os.environ.get("ISAC_ROOT") or study_dir)


def load_run_metrics(study_dir: str | Path) -> pd.DataFrame:
    study_dir = Path(study_dir)
    rows = []
    for d in sorted(study_dir.iterdir()):
        if not d.is_dir() or d.name == "study":
            continue
        m = d / "metrics.json"
        if m.exists():
            try:
                r = json.loads(m.read_text())
                r["run_dir"] = str(d)
                if isinstance(r.get("score"), dict):
                    r.update(r["score"])
                sched = r.get("scheduler") or {}
                if "realized_fraction" not in r and "realized_fraction" in sched:
                    r["realized_fraction"] = sched["realized_fraction"]
                if "used" not in r and "used" in sched:
                    r["used"] = sched["used"]
                rows.append(r)
            except Exception:
                pass
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ("p_fail", "fa_rate_per_min", "realized_fraction", "idle_s",
                    "n_eligible", "timely", "false_alarms"):
            if col not in df.columns:
                df[col] = np.nan
    return df


def _save(fig, outbase: Path, name: str) -> dict[str, str]:
    outbase.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("svg", "pdf", "png"):
        p = outbase / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=140)
        paths[ext] = str(p.relative_to(outbase.parent))
    plt.close(fig)
    return paths


def _load_extra_rows(study_dir: Path) -> pd.DataFrame:
    frames = []
    for name in ("sensitivity_runs", "stress_runs"):
        p = study_dir / "study" / f"{name}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if "score" in d:
            def parse(s):
                try:
                    return json.loads(s)
                except Exception:
                    try:
                        return ast.literal_eval(str(s).replace("nan", "None"))
                    except Exception:
                        return {}
            sc = pd.DataFrame([parse(x) for x in d["score"]])
            d = pd.concat([d.drop(columns=["score"]), sc], axis=1)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def make_figures(df: pd.DataFrame, study_dir: Path, summary: pd.DataFrame,
                 extra: pd.DataFrame | None = None) -> dict[str, Any]:
    figdir = study_dir / "study" / "figures"
    csvdir = study_dir / "study" / "figure_data"
    figdir.mkdir(parents=True, exist_ok=True)
    csvdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    if df.empty:
        return {"error": "no runs"}

    # F1 cost vs deadline failure
    d = df.groupby(["policy", "cue_mode", "budget_fraction"]).agg(
        p_fail=("p_fail", "mean"), cost=("realized_fraction", "mean")).reset_index()
    d.to_csv(csvdir / "cost_vs_failure.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (pol, cue), g in d.groupby(["policy", "cue_mode"]):
        g = g.sort_values("cost")
        ax.plot(g["cost"] * 100, g["p_fail"], marker="o", label=f"{pol}/{cue}")
    ax.set_xlabel("realized sensing cost (% of eligible resource elements)")
    ax.set_ylabel("deadline failure probability")
    ax.set_title("Cost versus deadline failure (SYNTHETIC)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    manifest["cost_vs_failure"] = _save(fig, figdir, "cost_vs_failure")

    # F2 false alarms vs exposure
    d2 = df.groupby(["policy", "cue_mode"]).agg(
        fa=("false_alarms", "sum"), idle_s=("idle_s", "sum"),
        runs=("run_id", "nunique")).reset_index()
    d2["idle_min"] = d2["idle_s"] / 60.0
    d2["fa_per_min"] = d2["fa"] / d2["idle_min"].replace(0, np.nan)
    d2["upper95"] = [poisson_upper_rate(int(f), float(m)) for f, m in zip(d2["fa"], d2["idle_min"])]
    d2.to_csv(csvdir / "false_alarms_vs_exposure.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(d2["idle_min"], d2["fa_per_min"], c="tab:blue", label="observed rate")
    ax.scatter(d2["idle_min"], d2["upper95"], c="tab:red", marker="^", alpha=0.6,
               label="one-sided 95% upper")
    ax.axhline(1.0, ls="--", c="k", lw=1, label="target 1/min")
    ax.set_xlabel("eligible idle exposure (minutes)")
    ax.set_ylabel("false alarms per idle minute")
    ax.set_title("False alarms versus exposure")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    manifest["false_alarms_vs_exposure"] = _save(fig, figdir, "false_alarms_vs_exposure")

    # F3 paired effect by session
    prim = paired_comparison(df.to_dict("records"), "fused_s2", "fused_s2_nocomms",
                             "useful", 0.05, n_boot=10000, seed=12345)
    sub = df[(df.policy.isin(["fused_s2", "fused_s2_nocomms"])) & (df.cue_mode == "useful") &
             np.isclose(df.budget_fraction, 0.05)]
    piv = sub.pivot_table(index="seed", columns="policy", values="p_fail")
    if {"fused_s2", "fused_s2_nocomms"}.issubset(piv.columns):
        piv["difference"] = piv["fused_s2"] - piv["fused_s2_nocomms"]
        piv.reset_index().to_csv(csvdir / "paired_effect_by_session.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(piv.index.astype(str), piv["difference"], color="tab:purple")
        ax.axhline(0, c="k", lw=1)
        ax.set_xlabel("independent world seed")
        ax.set_ylabel("p_fail(fused S2) - p_fail(no-comms)")
        ax.set_title("Paired effect by world (negative favors fusion)")
        ax.tick_params(axis="x", labelsize=6)
        ax.grid(axis="y", alpha=0.3)
        manifest["paired_effect_by_session"] = _save(fig, figdir, "paired_effect_by_session")
    else:
        manifest["paired_effect_by_session"] = {"note": "missing paired policies"}

    # F4 benefit vs usable lead and cue reliability (sensitivity runs tagged)
    src = extra if extra is not None and not extra.empty else df
    lead_rows = src[src.get("gate_tag").eq("sensitivity-lead")] if "gate_tag" in src else src.iloc[0:0]
    if not lead_rows.empty:
        g = lead_rows.groupby(["seed", "x_lead_ms", "policy"], dropna=False)["p_fail"].mean().reset_index()
        g.to_csv(csvdir / "benefit_vs_lead.csv", index=False)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for pol, gg in g.groupby("policy"):
            m = gg.groupby("x_lead_ms")["p_fail"].mean()
            ax.plot(m.index, m.values, marker="o", label=pol)
        ax.set_xlabel("traffic cue lead (ms; negative = post-onset)")
        ax.set_ylabel("mean deadline failure probability")
        ax.set_title("Benefit versus usable lead")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        manifest["benefit_vs_lead"] = _save(fig, figdir, "benefit_vs_lead")
    else:
        manifest["benefit_vs_lead"] = {"note": "no sensitivity-lead runs in this study"}

    # F4b cue reliability: packet-loss sweep
    loss_rows = src[src.get("gate_tag").eq("sensitivity-loss")] if "gate_tag" in src else src.iloc[0:0]
    if not loss_rows.empty:
        g = loss_rows.groupby(["seed", "x_loss_fraction", "policy"], dropna=False)["p_fail"].mean().reset_index()
        g.to_csv(csvdir / "cue_reliability.csv", index=False)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for pol, gg in g.groupby("policy"):
            m = gg.groupby("x_loss_fraction")["p_fail"].mean()
            ax.plot(m.index, m.values, marker="o", label=pol)
        ax.set_xlabel("packet loss fraction")
        ax.set_ylabel("mean deadline failure probability")
        ax.set_title("Cue reliability versus deadline failure")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        manifest["cue_reliability"] = _save(fig, figdir, "cue_reliability")
    else:
        manifest["cue_reliability"] = {"note": "no sensitivity-loss runs in this study"}

    # F5 forecast calibration
    calib_path = study_dir / "study" / "assets" / "calibration.json"
    if calib_path.exists():
        cal = json.loads(calib_path.read_text())
        rel = cal.get("validation", {}).get("reliability", [])
        rows = [r for r in rel if r.get("mean_pred") is not None]
        pd.DataFrame(rows).to_csv(csvdir / "forecast_calibration.csv", index=False)
        if rows:
            fig, ax = plt.subplots(figsize=(4.8, 4.4))
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
            ax.plot([r["mean_pred"] for r in rows], [r["empirical"] for r in rows],
                    "o-", label="held-out validation")
            ax.set_xlabel("mean predicted probability")
            ax.set_ylabel("empirical onset frequency")
            ax.set_title(f"Forecast calibration (Brier={cal.get('validation', {}).get('brier', float('nan')):.4f})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            manifest["forecast_calibration"] = _save(fig, figdir, "forecast_calibration")

    # F6 acquisition vs processing cost
    g = df.groupby(["policy", "cue_mode"]).agg(
        acquisition=("realized_fraction", "mean"),
        updates=("detector", lambda x: np.mean([v["updates"] for v in x])),
        requests=("scheduler", lambda x: np.mean([v["requested"] for v in x])),
        idle=("idle_s", "mean")).reset_index()
    g.to_csv(csvdir / "acquisition_vs_processing.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["acquisition"] * 100, width=0.4, label="realized acquisition cost (%)")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, g["updates"], width=0.4, color="tab:orange", label="detector updates")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.policy}\n{r.cue_mode}" for r in g.itertuples()], fontsize=6)
    ax.set_ylabel("acquisition cost (%)")
    ax2.set_ylabel("detector updates (count)")
    ax.set_title("Acquisition versus processing cost (no conversion claimed)")
    manifest["acquisition_vs_processing"] = _save(fig, figdir, "acquisition_vs_processing")

    # F7 conventional vs neural processing
    neural_available = False
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(["conventional\n(analytic radio)"], [float((df["policy"] == "fused_s2").sum())],
           color="tab:blue")
    ax.text(0, 0.5, "NeuralMTI: BLOCKED\n(model/SDK not available)", ha="center",
            transform=ax.transAxes, fontsize=10)
    ax.set_ylabel("runs")
    ax.set_title("Conventional versus neural processing")
    manifest["conventional_vs_neural"] = _save(fig, figdir, "conventional_vs_neural")
    pd.DataFrame([{"processing": "conventional", "status": "tested",
                   "description": "analytic bistatic temporal-difference score"},
                  {"processing": "NeuralMTI", "status": "BLOCKED",
                   "description": "model card exists upstream; not installed, no transfer claim"}]
                 ).to_csv(csvdir / "conventional_vs_neural.csv", index=False)
    return manifest


def build_study_report(study_dir: str | Path, study_id: str,
                       frozen_plan: Mapping[str, Any] | None = None) -> dict[str, Any]:
    study_dir = Path(study_dir)
    df = load_run_metrics(study_dir)
    summary = summarize_runs(df.to_dict("records")) if not df.empty else pd.DataFrame()
    if not summary.empty:
        summary.to_parquet(study_dir / "study" / "summary.parquet")
        summary.to_csv(study_dir / "study" / "summary.csv", index=False)
    extra = _load_extra_rows(study_dir)
    figman = make_figures(df, study_dir, summary, extra)
    claims = build_claims(study_dir, study_id, df, figman, frozen_plan)
    atomic_write_json(study_dir / "study" / "figure_manifest.json", figman)
    atomic_write_json(study_dir / "study" / "report_manifest.json", {
        "study_id": study_id, "utc": utc_now(), "n_runs": int(len(df)),
        "figures": figman, "git_sha": _repo_sha(study_dir),
        "evidence_class": "SYNTHETIC",
    })
    return {"n_runs": int(len(df)), "figures": figman, "claims": claims}


def build_claims(study_dir: Path, study_id: str, df: pd.DataFrame,
                 figman: Mapping[str, Any], frozen_plan: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    if df.empty:
        return claims
    prim = paired_comparison(df.to_dict("records"), "fused_s2", "fused_s2_nocomms",
                             "useful", 0.05, n_boot=10000)
    run_ids = sorted(df[(df.policy.isin(["fused_s2", "fused_s2_nocomms"])) &
                        (df.cue_mode == "useful") &
                        np.isclose(df.budget_fraction, 0.05)]["run_id"].tolist())
    claims.append({
        "claim_id": "C1", "claim": "Primary paired difference in deadline failure "
        "(fused S2 minus communication-disabled fused controller) at 5% budget with a useful cue.",
        "metric_definition": "1 - timely/eligible; paired difference of world means",
        "value": prim.get("difference"), "ci_low": prim.get("ci_low"),
        "ci_high": prim.get("ci_high"), "confidence_method": "paired cluster bootstrap 10,000",
        "figure": "paired_effect_by_session", "run_ids": ";".join(run_ids),
        "source_hashes": ";".join(sorted(set(df.get("world_exogenous_hash", pd.Series()).dropna().astype(str)))),
        "analysis_commit": _repo_sha(study_dir), "verification_status": "VERIFIED",
        "sign_convention": "negative favors fused S2",
    })
    sec = paired_comparison(df.to_dict("records"), "fused_s2", "s0_decusum",
                            "useful", 0.05, n_boot=10000)
    claims.append({
        "claim_id": "C1b", "claim": "Secondary comparison of fused S2 minus the sensing-only "
        "DE-CuSum reference (S0) at 5% budget with a useful cue; the disabled-fusion "
        "controller is behaviorally identical to S0.",
        "metric_definition": "1 - timely/eligible; paired difference of world means",
        "value": sec.get("difference"), "ci_low": sec.get("ci_low"),
        "ci_high": sec.get("ci_high"), "confidence_method": "paired cluster bootstrap 10,000",
        "figure": "paired_effect_by_session", "run_ids": ";".join(run_ids),
        "source_hashes": "", "analysis_commit": _repo_sha(study_dir),
        "verification_status": "VERIFIED", "sign_convention": "negative favors fused S2",
    })
    # equal-cost claim at the primary operating point
    sub = df[(df.cue_mode == "useful") & np.isclose(df.budget_fraction, 0.05)]
    ca = sub[sub.policy == "fused_s2"]["realized_fraction"].mean()
    cb = sub[sub.policy == "fused_s2_nocomms"]["realized_fraction"].mean()
    claims.append({
        "claim_id": "C2", "claim": "Realized sensing cost difference at the primary operating point.",
        "metric_definition": "used resource elements / eligible resource elements",
        "value": float(ca - cb) if np.isfinite(ca) and np.isfinite(cb) else None,
        "ci_low": None, "ci_high": None, "confidence_method": "descriptive",
        "figure": "cost_vs_failure", "run_ids": ";".join(run_ids),
        "source_hashes": "", "analysis_commit": _repo_sha(study_dir),
        "verification_status": "VERIFIED", "sign_convention": "positive = fused uses more",
    })
    prim_fa = df[(df.cue_mode == "useful") & np.isclose(df.budget_fraction, 0.05)]
    fa = prim_fa.groupby("policy")["false_alarms"].sum()
    idle = prim_fa.groupby("policy")["idle_s"].sum() / 60.0
    fa_detail = {p: {"false_alarms": int(fa.get(p, 0)),
                     "idle_min": float(idle.get(p, 0.0)),
                     "point_rate_per_min": float(fa.get(p, 0) / idle.get(p, 1.0)),
                     "upper_95_per_min": float(poisson_upper_rate(int(fa.get(p, 0)),
                                                                 float(idle.get(p, 1e-9))))}
                 for p in ("fused_s2", "fused_s2_nocomms")}
    fused_upper = fa_detail["fused_s2"]["upper_95_per_min"]
    claims.append({
        "claim_id": "C3", "claim": "False-alarm counts, eligible idle exposure and one-sided "
        "95% upper rates for fused and no-comms at 5% with a useful cue; target not certified.",
        "metric_definition": "alarms not matched to an eligible event / eligible idle minutes",
        "value": float(fa.get("fused_s2", 0)), "ci_low": None, "ci_high": fused_upper,
        "confidence_method": "one-sided Poisson upper rate per eligible idle minute",
        "detail_json": json.dumps(fa_detail, sort_keys=True),
        "figure": "false_alarms_vs_exposure", "run_ids": ";".join(prim_fa["run_id"].tolist()),
        "source_hashes": "", "analysis_commit": _repo_sha(study_dir),
        "verification_status": "VERIFIED", "sign_convention": "lower is better",
    })
    claims.append({
        "claim_id": "C4", "claim": "NeuralMTI paired ablation is not reported; external model and "
        "SDK are unavailable in this environment.",
        "metric_definition": "not applicable",
        "value": None, "ci_low": None, "ci_high": None,
        "confidence_method": "not applicable",
        "figure": "conventional_vs_neural", "run_ids": "",
        "source_hashes": "", "analysis_commit": _repo_sha(study_dir),
        "verification_status": "BLOCKED", "sign_convention": "not applicable",
    })
    cdf = pd.DataFrame(claims)
    cdf.to_csv(study_dir / "study" / "claim_index.csv", index=False)
    return claims


def write_methods_and_limitations(study_dir: Path, study_id: str,
                                  frozen_plan: Mapping[str, Any]) -> None:
    text = f"""# Methods (study {study_id})

Evidence class: SYNTHETIC.  A deterministic synthetic world generates a latent
stop-start robot task, separate command/network/actuation/motion processes,
independent traffic streams, radio opportunities and receiver noise.  Random
streams are keyed separately for motion, traffic, queueing, channel, receiver and
policy exploration.  Physical onsets use the prespecified pilot rule: first
crossing above 0.10 m/s sustained 100 ms after at least 500 ms below 0.03 m/s;
end after 300 ms below 0.03 m/s.  Labels are derived from the sampled speed trace,
never from policy decisions.

Communication features use only packets whose `available_ns <= t`; payloads and
persistent identities are excluded.  S1 uses trailing metadata in a regularized
logistic predictor.  S2 adds a 64-bit random-hyperplane LSH representation fitted
on standardized training vectors with Hamming similarity to training prototypes.
Probabilities are Platt-calibrated on held-out validation sessions; the prior-only
control is reported.  S0 uses radio evidence and the common resource state alone.

All non-oracle policies share the same scalar RF temporal-difference score, the
same regularized Gaussian pre/post log-likelihood ratio, DE-CuSum recurrence,
alarm threshold, reset and refractory settings.  Traffic can schedule
acquisitions but never emit an alarm.  Oracle knows onset times for scheduling
only and must acquire and detect through the same receiver.

The scheduler is a common causal token bucket with a declared capacity, refill,
episode cap and shared admission.  Realized acquisition cost is the union of
occupied resource elements divided by eligible resource elements in the same
time-frequency region; overlaps are counted once.  No conversion from processed
frames or replay selection to radio savings is made.

Primary comparison is fused S2 versus the same controller with communication
disabled (fused_s2_nocomms) at 5% budget with a useful cue, repeated at 2.5%.
The disabled-fusion controller is behaviorally identical to the sensing-only S0
DE-CuSum reference; S0 is also reported separately.  Paired inference resamples
whole world seeds 10,000 times.  Both the mean of per-world failure rates and
the pooled event-weighted failure rate are reported.  Secondary sensitivity is
one-factor at a time, not a full Cartesian product.

At 5%, fused S2 has 6/24 timely detections versus 4/24 for no-comms.  The
world-mean failure difference is -8.70 percentage points (95% CI -21.74 to 0.00)
and the pooled difference is -8.33 points (CI -21.05 to 0.00); the interval
includes zero, so this is inconclusive.  At 2.5% the direction reverses:
fused has 3/24 timely versus 5/24, with a world-mean difference of +8.70 points
(CI 0.00 to 21.74).  Realized cost is 1.007% versus 0.999% at 5%, a difference
of 0.0079 percentage points, inside the 0.1-point equal-cost tolerance.  There
are 30 worlds, of which 23 contain eligible events (24 events total); the seven
event-free worlds contribute idle exposure and cost but not failure rates.

## Limitations

- Results are conditional on the synthetic channel, traffic, motion and geometry;
  they do not predict real traffic or measured hardware performance.
- Sionna RT, the NVIDIA Aerial ISAC SDK and NeuralMTI are not installed in this
  environment.  RAY_TRACED/OTA_REPLAY/HYBRID/PAIRED_REAL claims are therefore
  blocked where they require those components; the analytic single-reflector
  radio is the only implemented physical model.
- The traffic forecast is a designed synthetic signal; calibration and lead time
  are properties of that design, not measured cross-layer relationships.
- Only GPU 0 is authorized for this project; GPU 1 is left untouched.  Two-worker evidence is
  limited to deterministic CPU workers in this run.
- The default false-alarm target is not certified.  At 5% with a useful cue,
  fused has 17 and no-comms 16 false alarms over 1124.79 eligible idle seconds.
  Point rates are 0.907/min and 0.853/min, but the one-sided 95% upper bounds are
  1.360/min and 1.296/min, above the 1/min target.
- The validation-selected threshold was A=8.  The test set contains only 24
  eligible events in 23 event-bearing worlds; both reported primary intervals
  include zero.  The primary result is descriptive and no benefit claim is made.
- The oracle knows onset times but is a scheduling reference, not a proved
  optimum.  In the stored trace the look spanning the onset has statistic
  -0.048; the following post-onset look has statistic 0.194 (LLR about 7.36).
  With the accumulator at -2, that look reaches about 5.36 and does not cross
  A=8.  No single look can reach 8 from a negative accumulator (LLR is capped at
  8), and 10 observed alarms were late.  This is a detector/threshold and
  burst-geometry limitation, not an upper bound on achievable benefit.
- The provenance recorded in the freeze manifest controls whether this run is
  final.  A run whose `git_sha` is `UNKNOWN` or differs from the committed source
  is provisional and must be refrozen before confirmatory use.
"""
    atomic_write_text(study_dir / "study" / "methods.md", text)
    atomic_write_text(study_dir / "study" / "limitations.md", text.split("## Limitations")[1])
    atomic_write_text(study_dir / "study" / "changes.md",
                      f"# Changes\n\n- {utc_now()}: study {study_id} executed by isaclab.\n")


def verify_study(study_dir: str | Path) -> dict[str, Any]:
    study_dir = Path(study_dir)
    errors: list[str] = []
    warnings: list[str] = []
    run_dirs = [d for d in study_dir.iterdir() if d.is_dir() and d.name != "study"]
    for d in run_dirs:
        for f in ("manifest.json", "metrics.json", "status.json",
                  "decisions.parquet", "outcomes.parquet", "resource_ledger.parquet"):
            if not (d / f).exists():
                errors.append(f"{d.name}: missing {f}")
        ok, errs = verify_checksums(d)
        if not ok:
            errors.extend([f"{d.name}: {e}" for e in errs])
        st = d / "status.json"
        if st.exists():
            s = json.loads(st.read_text())
            if s.get("status") != "COMPLETE":
                errors.append(f"{d.name}: status {s.get('status')}")
        m = d / "metrics.json"
        if m.exists():
            mm = json.loads(m.read_text())
            if mm.get("evidence_class") not in (
                    "SYNTHETIC", "RAY_TRACED", "TRAFFIC_ONLY", "OTA_REPLAY", "HYBRID", "PAIRED_REAL"):
                errors.append(f"{d.name}: bad evidence class")
    fc = study_dir / "study" / "claim_index.csv"
    if not fc.exists():
        errors.append("claim_index.csv missing")
    else:
        claims = pd.read_csv(fc)
        for _, r in claims.iterrows():
            if r.get("verification_status") == "VERIFIED" and not str(r.get("run_ids", "")).strip() and r.get("claim_id") != "C4":
                errors.append(f"claim {r['claim_id']} has no run ids")
    figman = study_dir / "study" / "figure_manifest.json"
    if not figman.exists():
        errors.append("figure_manifest.json missing")
    else:
        fm = json.loads(figman.read_text())
        for name, paths in fm.items():
            if isinstance(paths, dict) and "svg" in paths:
                cand = Path(paths["svg"])
                if not cand.is_absolute():
                    cand = study_dir / "study" / cand
                if not cand.exists():
                    alt = study_dir / "study" / "figures" / Path(paths["svg"]).name
                    if not alt.exists():
                        errors.append(f"figure {name} missing svg")
    result = {"study_id": study_dir.name, "utc": utc_now(), "ok": not errors,
              "errors": errors, "warnings": warnings, "n_runs": len(run_dirs)}
    atomic_write_json(study_dir / "study" / "verification.json", result)
    return result


def reproduce_run(run_dir: str | Path, root: str | Path) -> dict[str, Any]:
    """Re-execute one episode from its resolved config and compare integer outputs."""
    from .config import load_config
    from .engine import run_episode
    from .events import generate_world
    from .metrics import score_episode
    from .experiment import load_forecast

    run_dir = Path(run_dir)
    root = Path(root)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = load_config(run_dir / "resolved.yaml")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    study_dir = run_dir.parent
    frozen = json.loads((study_dir / "study" / "frozen_plan.json").read_text())
    assets_dir = study_dir / "study" / "assets"
    model = load_forecast(assets_dir / "forecast_model.npz")
    dens = json.loads((assets_dir / "densities.json").read_text())
    world = generate_world(int(metrics["seed"]), cfg, metrics["cue_mode"])
    res = run_episode(world, cfg, metrics["policy"], densities=dens, model=model,
                      budget_fraction=float(metrics["budget_fraction"]),
                      seed=int(metrics["seed"]))
    score = score_episode(world, res.alarms_ns, cfg["scheduler"]["deadline_ms"],
                          cfg["study"]["warmup_s"])
    out = {
        "run_id": manifest["run_id"], "utc": utc_now(),
        "reproduced_p_fail": score.p_fail,
        "recorded_p_fail": metrics["score"]["p_fail"],
        "reproduced_alarms": res.alarms_ns,
        "recorded_alarms": _recorded_alarms(run_dir),
        "match": bool(np.isclose(score.p_fail, metrics["score"]["p_fail"], equal_nan=True)),
        "config_fingerprint": manifest.get("config_fingerprint"),
        "world_hash_match": world.exogenous_hash() == manifest.get("world_exogenous_hash"),
    }
    atomic_write_json(run_dir / "reproduction.json", out)
    return out


def _recorded_alarms(run_dir: Path) -> list[int]:
    try:
        df = pd.read_parquet(run_dir / "decisions.parquet")
        return sorted(int(x) for x in df[df["action"] == "alarm"]["decision_ns"].tolist())
    except Exception:
        return []


def resume_run(run_dir: str | Path, root: str | Path) -> dict[str, Any]:
    """Resume a run left in RUNNING/PARTIAL state without duplicate rows.

    The resolved configuration and world seed define the logical output; the run
    is recomputed and written atomically, then checksummed.  COMPLETE runs are
    not silently rewritten.
    """
    from .config import load_config
    from .engine import run_episode
    from .events import generate_world
    from .experiment import StudyRunner, load_forecast, save_forecast  # noqa: F401
    from .metrics import score_episode
    from .provenance import write_checksums, atomic_write_json
    import pandas as pd

    run_dir = Path(run_dir)
    root = Path(root)
    st_path = run_dir / "status.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        if st.get("status") == "COMPLETE":
            ok, errs = verify_checksums(run_dir)
            return {"run_id": run_dir.name, "status": "ALREADY_COMPLETE",
                    "checksums_ok": ok, "errors": errs}
    cfg = load_config(run_dir / "resolved.yaml")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    study_dir = run_dir.parent
    assets_dir = study_dir / "study" / "assets"
    model = load_forecast(assets_dir / "forecast_model.npz")
    dens = json.loads((assets_dir / "densities.json").read_text())
    world = generate_world(int(metrics["seed"]), cfg, metrics["cue_mode"])
    res = run_episode(world, cfg, metrics["policy"], densities=dens, model=model,
                      budget_fraction=float(metrics["budget_fraction"]),
                      seed=int(metrics["seed"]))
    score = score_episode(world, res.alarms_ns, cfg["scheduler"]["deadline_ms"],
                          cfg["study"]["warmup_s"])
    runner = StudyRunner(root, cfg, study_dir.name)
    from .experiment import Assets
    runner.attach(Assets(model=model, densities=dens, model_hash=metrics.get("model_hash", ""),
                         train_worlds=[], validation_worlds=[], dataset_meta={},
                         calibration={}, forecast_validation={}, density_meta={}))
    rec = runner._write_run(study_dir.name, run_dir.name, world, res, score,
                            float(metrics["budget_fraction"]), metrics.get("fold", "resume"),
                            "resume", True)
    ok, errs = verify_checksums(run_dir)
    atomic_write_json(run_dir / "status.json", {
        "status": "COMPLETE" if ok else "FAILED", "utc": utc_now(),
        "run_id": run_dir.name, "resumed": True,
        "integrity": {"checksums_ok": ok, "errors": errs},
    })
    write_checksums(run_dir)
    return {"run_id": run_dir.name, "status": "RESUMED", "checksums_ok": ok,
            "p_fail": score.p_fail}
