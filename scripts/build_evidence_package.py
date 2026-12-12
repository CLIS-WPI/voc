"""Assemble a portable evidence package from an existing frozen study.

Read-only with respect to the study.  No simulations are run here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY_ID = "study-0ba4f0ea665f4eb300d1"
COMMIT = "761403c9bb841082c561c38d84f72b5aa9ae78c1"
REPORT_COMMIT = "f6dc89d"
IMAGE = "sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _latex_escape(s: str) -> str:
    return (str(s).replace("%", "\\%").replace("_", "\\_")
            .replace("&", "\\&").replace("#", "\\#"))


def _table_tex(df: pd.DataFrame, caption: str, label: str,
               align: str | None = None) -> str:
    if align is None:
        align = "l" + "r" * (len(df.columns) - 1)
    head = " & ".join(_latex_escape(c) for c in df.columns) + r" \\"
    body = []
    for row in df.itertuples(index=False):
        body.append(" & ".join(_latex_escape(v) for v in row) + r" \\")
    return (
        "\\begin{table}[t]\n\\centering\n\\small\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{head}\n\\midrule\n"
        + "\n".join(body) +
        "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def _pct(x: float) -> str:
    return f"{100.0 * float(x):.2f}"


def _fmt(x: float, n: int = 6) -> str:
    if x is None or not np.isfinite(float(x)):
        return "NA"
    return f"{float(x):.{n}f}"


def main() -> int:
    study = ROOT / "artifacts" / STUDY_ID
    audit = ROOT / "artifacts" / "audit" / STUDY_ID
    pkg = ROOT / "deliverables" / STUDY_ID
    if not study.exists() or not audit.exists():
        raise SystemExit("study or audit package missing")
    if pkg.exists():
        shutil.rmtree(pkg)
    for d in ("config", "environment", "data", "manifests", "tables", "figures",
              "frozen_study", "manuscript", "tests", "provenance", "checksums"):
        (pkg / d).mkdir(parents=True, exist_ok=True)

    for f in ("AUDIT_REPORT.md", "SHA256SUMS", "audit_summary.json",
              "policy_comparisons.csv", "world_reconciliation.csv",
              "false_alarm_bounds.csv", "oracle_diagnosis.json",
              "oracle_trace_s5000.csv"):
        shutil.copy2(audit / f, pkg / "data" / f)
    shutil.copy2(audit / "AUDIT_REPORT.md", pkg / "AUDIT_REPORT.md")
    for name in ("ORACLE_ROOT_CAUSE_REPORT.md", "ALGORITHM_DESIGN.md",
                 "SIONNA_VALIDATION_REPORT.md", "STATISTICAL_POWER_ANALYSIS.md",
                 "MATHEMATICAL_ANALYSIS.tex", "EXPERIMENTAL_RESULTS.tex",
                 "LIMITATIONS.tex", "NEXT_STUDY_DESIGN.md", "PHASE_STATUS.md"):
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, pkg / name)
    for name in ("oracle_root_cause", "algorithms"):
        src = audit / name
        if src.exists():
            shutil.copytree(src, pkg / "supplement" / name, dirs_exist_ok=True)
    src = audit / "primary_event_table"
    if src.exists():
        shutil.copytree(src, pkg / "data" / "primary_event_table", dirs_exist_ok=True)

    shutil.copytree(study / "study", pkg / "frozen_study", dirs_exist_ok=True)
    for f in ("configs/confirmatory.yaml", "compose.yaml", "docker/Dockerfile",
              "locks/image.json", "locks/python.lock.json", "locks/sources.lock",
              "locks/requirements.txt", "ISAC_Acceptance_Tracker.csv"):
        dst = pkg / "config" / Path(f).name
        shutil.copy2(ROOT / f, dst)
    shutil.copy2(ROOT / "ISAC_Acceptance_Tracker.csv",
                 pkg / "tests" / "ISAC_Acceptance_Tracker.csv")
    for f, dst in (("/tmp/voc-pytest.txt", "tests/pytest_host.txt"),
                   ("/tmp/voc-test-cpu.txt", "tests/pytest_container.txt")):
        if Path(f).exists():
            shutil.copy2(f, pkg / dst)

    records, manifests, checks = [], [], []
    for d in sorted(study.iterdir()):
        if not d.is_dir() or d.name == "study":
            continue
        m = json.loads((d / "metrics.json").read_text())
        man = json.loads((d / "manifest.json").read_text())
        st = json.loads((d / "status.json").read_text())
        q = json.loads((d / "quality.json").read_text()) if (d / "quality.json").exists() else {}
        sc, sch = m["score"], m["scheduler"]
        records.append({
            "run_id": m["run_id"], "policy": m["policy"], "seed": int(m["seed"]),
            "cue_mode": m["cue_mode"], "budget_fraction": float(m["budget_fraction"]),
            "fold": m["fold"], "gate_tag": m["gate_tag"],
            "n_eligible": int(sc["n_eligible"]), "timely": int(sc["timely"]),
            "late": int(sc["late"]), "missed": int(sc["missed"]),
            "early": int(sc["early"]), "duplicate": int(sc["duplicate"]),
            "idle_s": float(sc["idle_s"]), "false_alarms": int(sc["false_alarms"]),
            "p_fail": float(sc["p_fail"]) if sc["n_eligible"] else float("nan"),
            "used": int(sch["used"]), "n_slots": int(sch["n_slots"]),
            "granted": int(sch["granted"]), "requested": int(sch["requested"]),
            "realized_fraction": float(sch["realized_fraction"]),
            "world_hash": man.get("world_exogenous_hash"),
            "status": st.get("status"), "git_sha": man.get("git_sha"),
            "image_digest": man.get("image_digest"),
            "command": man.get("command"), "path": str(d.relative_to(ROOT)),
        })
        manifests.append({"run_id": m["run_id"], "manifest": man, "metrics": m,
                          "status": st, "quality": q})
        sh = d / "SHA256SUMS"
        if sh.exists():
            for line in sh.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    checks.append({"run_id": m["run_id"], "file": parts[1],
                                   "sha256": parts[0]})
    rec = pd.DataFrame(records).sort_values(["seed", "budget_fraction", "policy"])
    rec.to_csv(pkg / "data" / "run_record.csv", index=False)
    (pkg / "data" / "run_manifests.jsonl").write_text(
        "\n".join(json.dumps(x, sort_keys=True) for x in manifests) + "\n")
    pd.DataFrame(checks).to_csv(pkg / "data" / "run_file_checksums.csv", index=False)

    for name, sel in {
        "primary_5pct": (rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.05) &
                        rec.policy.isin(["fused_s2", "fused_s2_nocomms"]),
        "secondary_2p5pct": (rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.025) &
                            rec.policy.isin(["fused_s2", "fused_s2_nocomms"]),
        "s0_5pct": (rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.05) &
                   rec.policy.isin(["fused_s2", "s0_decusum"]),
        "false_alarms_5pct": (rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.05),
        "oracle_5pct": (rec.cue_mode == "useful") & np.isclose(rec.budget_fraction, 0.05) &
                       (rec.policy == "oracle"),
    }.items():
        _write(pkg / "data" / f"run_ids_{name}.txt",
               "\n".join(sorted(rec.loc[sel, "run_id"])) + "\n")

    comp = pd.read_csv(pkg / "data" / "policy_comparisons.csv")
    world = pd.read_csv(pkg / "data" / "world_reconciliation.csv")
    fa = pd.read_csv(pkg / "data" / "false_alarm_bounds.csv")

    p = comp[(comp.comparison == "fused_vs_nocomms") & np.isclose(comp.budget_fraction, 0.05)].iloc[0]
    primary = pd.DataFrame([
        {"estimand": "World-mean failure", "fused_timely": 6, "no_comms_timely": 4,
         "events": 24, "fused_failure": p.p_fail_a_world_mean,
         "no_comms_failure": p.p_fail_b_world_mean,
         "difference": p.difference_world_mean, "ci_low": p.ci_low_world_mean,
         "ci_high": p.ci_high_world_mean, "n_paired_worlds": 23},
        {"estimand": "Pooled event-weighted failure", "fused_timely": 6,
         "no_comms_timely": 4, "events": 24,
         "fused_failure": p.p_fail_a_event_weighted,
         "no_comms_failure": p.p_fail_b_event_weighted,
         "difference": p.difference_event_weighted,
         "ci_low": p.ci_low_event_weighted, "ci_high": p.ci_high_event_weighted,
         "n_paired_worlds": 23},
    ])
    primary.to_csv(pkg / "tables" / "table_primary.csv", index=False)
    ptab = pd.DataFrame({
        "Estimand": primary.estimand,
        "Fused timely": primary.fused_timely.astype(str) + "/" + primary.events.astype(str),
        "No-comms timely": primary.no_comms_timely.astype(str) + "/" + primary.events.astype(str),
        "Fused failure": primary.fused_failure.map(lambda x: f"{x:.4f}"),
        "No-comms failure": primary.no_comms_failure.map(lambda x: f"{x:.4f}"),
        "Difference (pp)": [f"{100*x:+.2f}" for x in primary.difference],
        "95% CI (pp)": [f"[{100*lo:+.2f}, {100*hi:+.2f}]"
                        for lo, hi in zip(primary.ci_low, primary.ci_high)],
    })
    _write(pkg / "tables" / "table_primary.tex",
           _table_tex(ptab, "Primary comparison at 5\\% budget with a useful cue. "
                      "Negative differences favor fused S2; intervals resample whole worlds.",
                      "tab:primary", "lrrrrrr"))

    rows = []
    for comp_name, budget in (("fused_vs_nocomms", 0.025), ("fused_vs_s0", 0.05),
                              ("fused_vs_s0", 0.025)):
        r = comp[(comp.comparison == comp_name) & np.isclose(comp.budget_fraction, budget)].iloc[0]
        rows.append({"comparison": comp_name, "budget_fraction": budget,
                     "estimand": "World-mean failure",
                     "fused_failure": r.p_fail_a_world_mean,
                     "comparison_failure": r.p_fail_b_world_mean,
                     "difference": r.difference_world_mean,
                     "ci_low": r.ci_low_world_mean, "ci_high": r.ci_high_world_mean,
                     "events": int(r.events_total), "n_paired_worlds": int(r.n_paired_worlds)})
        rows.append({"comparison": comp_name, "budget_fraction": budget,
                     "estimand": "Pooled event-weighted failure",
                     "fused_failure": r.p_fail_a_event_weighted,
                     "comparison_failure": r.p_fail_b_event_weighted,
                     "difference": r.difference_event_weighted,
                     "ci_low": r.ci_low_event_weighted, "ci_high": r.ci_high_event_weighted,
                     "events": int(r.events_total), "n_paired_worlds": int(r.n_paired_worlds)})
    secondary = pd.DataFrame(rows)
    secondary.to_csv(pkg / "tables" / "table_secondary.csv", index=False)
    stab = pd.DataFrame({
        "Comparison": secondary.comparison,
        "Budget": [f"{100*b:.1f}%" for b in secondary.budget_fraction],
        "Estimand": secondary.estimand,
        "Fused failure": secondary.fused_failure.map(lambda x: f"{x:.4f}"),
        "Reference failure": secondary.comparison_failure.map(lambda x: f"{x:.4f}"),
        "Difference (pp)": [f"{100*x:+.2f}" for x in secondary.difference],
        "95% CI (pp)": [f"[{100*lo:+.2f}, {100*hi:+.2f}]"
                        for lo, hi in zip(secondary.ci_low, secondary.ci_high)],
    })
    _write(pkg / "tables" / "table_secondary.tex",
           _table_tex(stab, "Secondary comparisons. The no-comms ablation is repeated at "
                      "2.5\\%; DE-CuSum S0 is reported separately.", "tab:secondary",
                      "lllrrrr"))

    w = world[(world.comparison == "fused_vs_nocomms") &
              np.isclose(world.budget_fraction, 0.05)]
    rows = []
    for name, mask in (("Event-bearing", w.inclusion_status == "included"),
                       ("Event-free", w.inclusion_status == "no_eligible_events"),
                       ("All planned", w.inclusion_status.notna())):
        d = w[mask]
        rows.append({"world_class": name, "worlds": int(len(d)),
                     "eligible_events": int(d.n_eligible.sum()),
                     "fused_used": int(d.used_a.sum()), "no_comms_used": int(d.used_b.sum()),
                     "slots": int(d.n_slots_a.sum()),
                     "fused_cost": float(d.used_a.sum() / d.n_slots_a.sum()),
                     "no_comms_cost": float(d.used_b.sum() / d.n_slots_b.sum()),
                     "fused_idle_s": float(d.idle_s_a.sum()),
                     "no_comms_idle_s": float(d.idle_s_b.sum()),
                     "contributes_failure": name != "Event-free"})
    wt = pd.DataFrame(rows)
    wt.to_csv(pkg / "tables" / "table_world_reconciliation.csv", index=False)
    wtex = pd.DataFrame({
        "World class": wt.world_class,
        "Worlds": wt.worlds,
        "Eligible events": wt.eligible_events,
        "Fused cost": [f"{100*x:.3f}%" for x in wt.fused_cost],
        "No-comms cost": [f"{100*x:.3f}%" for x in wt.no_comms_cost],
        "Fused idle (s)": [f"{x:.2f}" for x in wt.fused_idle_s],
        "No-comms idle (s)": [f"{x:.2f}" for x in wt.no_comms_idle_s],
        "Failure analysis": ["yes" if x else "no" for x in wt.contributes_failure],
    })
    _write(pkg / "tables" / "table_world_reconciliation.tex",
           _table_tex(wtex, "World reconciliation at 5\\% with a useful cue. "
                      "Event-free worlds contribute cost and idle exposure but no failure rate.",
                      "tab:worlds", "lrrrrrrr"))

    cost_fa = []
    for pol in ("fused_s2", "fused_s2_nocomms"):
        for b in (0.05, 0.025):
            d = rec[(rec.policy == pol) & (rec.cue_mode == "useful") &
                    np.isclose(rec.budget_fraction, b)]
            f = fa[(fa.policy == pol) & np.isclose(fa.budget_fraction, b)].iloc[0]
            cost_fa.append({"budget_fraction": b, "policy": pol,
                            "failure_world_mean": float(d.loc[d.n_eligible > 0, "p_fail"].mean()),
                            "realized_cost": float(d.used.sum() / d.n_slots.sum()),
                            "used": int(d.used.sum()), "n_slots": int(d.n_slots.sum()),
                            "false_alarms": int(f.false_alarms),
                            "idle_min": float(f.idle_min),
                            "point_rate_per_min": float(f.point_rate_per_min),
                            "upper_95_per_min": float(f.upper_95_per_min)})
    cfa = pd.DataFrame(cost_fa)
    cfa.to_csv(pkg / "tables" / "table_cost_false_alarms.csv", index=False)
    ctex = pd.DataFrame({
        "Budget": [f"{100*b:.1f}%" for b in cfa.budget_fraction],
        "Policy": cfa.policy,
        "Failure": cfa.failure_world_mean.map(lambda x: f"{x:.4f}"),
        "Cost": [f"{100*x:.3f}%" for x in cfa.realized_cost],
        "Used/slots": cfa.used.astype(str) + "/" + cfa.n_slots.astype(str),
        "False alarms": cfa.false_alarms,
        "Idle (min)": [f"{x:.2f}" for x in cfa.idle_min],
        "Rate (/min)": [f"{x:.3f}" for x in cfa.point_rate_per_min],
        "Upper 95% (/min)": [f"{x:.3f}" for x in cfa.upper_95_per_min],
    })
    _write(pkg / "tables" / "table_cost_false_alarms.tex",
           _table_tex(ctex, "Realized sensing cost and false alarms. Cost is used eligible "
                      "resource elements divided by eligible slots; the false-alarm target "
                      "is not certified.", "tab:cost-fa", "llrrrrrrr"))

    od = json.loads((pkg / "data" / "oracle_diagnosis.json").read_text())
    per = pd.DataFrame(od["per_seed"])
    per.to_csv(pkg / "tables" / "table_oracle_by_seed.csv", index=False)
    event_rows = per[per.n_events > 0]
    reps = pd.concat([event_rows.head(3), event_rows[event_rows.seed.isin([5014, 5022])],
                      pd.DataFrame([{
                          "seed": "all event worlds", "n_events": int(event_rows.n_events.sum()),
                          "covered_events": int(event_rows.covered_events.sum()),
                          "timely": int(event_rows.timely.sum()),
                          "late": int(event_rows.late.sum()),
                          "missed": int(event_rows.missed.sum()),
                          "false_alarms": int(event_rows.false_alarms.sum()),
                          "max_near_event_statistic": float(event_rows.max_near_event_statistic.max()),
                      }])], ignore_index=True)
    reps.to_csv(pkg / "tables" / "table_oracle_representative.csv", index=False)
    otex = pd.DataFrame({
        "Seed/window": reps.seed,
        "Events": reps.n_events,
        "Covered": reps.covered_events,
        "Timely": reps.timely,
        "Late": reps.late,
        "Missed": reps.missed,
        "False alarms": reps.false_alarms,
        "Max near stat.": [f"{x:.3f}" if pd.notna(x) else "NA"
                           for x in reps.max_near_event_statistic],
    })
    _write(pkg / "tables" / "table_oracle.tex",
           _table_tex(otex, "Oracle diagnostic. Every onset is covered by a look, but the "
                      "covering look is weak and the post-onset look cannot cross A=8 from W<0.",
                      "tab:oracle", "lrrrrrrr"))

    for pdf in (study / "study" / "figures").glob("*.pdf"):
        shutil.copy2(pdf, pkg / "figures" / pdf.name)
    for csv in (study / "study" / "figure_data").glob("*.csv"):
        shutil.copy2(csv, pkg / "figures" / csv.name)
    fig_map = []
    for pdf in sorted((pkg / "figures").glob("*.pdf")):
        stem = pdf.stem
        src = pkg / "figures" / f"{stem}.csv"
        fig_map.append({"figure": stem, "pdf": f"figures/{pdf.name}",
                        "source_csv": f"figures/{src.name}" if src.exists() else "",
                        "caption": {
                            "cost_vs_failure": "Deadline failure versus realized sensing cost.",
                            "false_alarms_vs_exposure": "False-alarm rate versus eligible idle exposure.",
                            "paired_effect_by_session": "Paired fused-minus-no-comms effect by world.",
                            "benefit_vs_lead": "Failure versus cue lead.",
                            "cue_reliability": "Failure versus cue loss.",
                            "forecast_calibration": "Forecast reliability.",
                            "acquisition_vs_processing": "Acquisition cost versus detector updates.",
                            "conventional_vs_neural": "Conventional processing; NeuralMTI BLOCKED.",
                        }.get(stem, "")})
    pd.DataFrame(fig_map).to_csv(pkg / "figures" / "FIGURE_MAP.csv", index=False)
    _write(pkg / "figures" / "FIGURE_CAPTIONS.md",
           "\n".join(f"- **{r['figure']}**: {r['caption']}" for r in fig_map) + "\n")

    result_map = pd.DataFrame([
        {"result_id": "R1", "paper_item": "Primary comparison",
         "tables": "tables/table_primary.csv;tables/table_primary.tex",
         "source_data": "data/policy_comparisons.csv;data/run_manifests.jsonl",
         "run_ids_file": "data/run_ids_primary_5pct.txt", "figure": "figures/paired_effect_by_session.pdf"},
        {"result_id": "R2", "paper_item": "Secondary comparisons",
         "tables": "tables/table_secondary.csv;tables/table_secondary.tex",
         "source_data": "data/policy_comparisons.csv;data/run_manifests.jsonl",
         "run_ids_file": "data/run_ids_secondary_2p5pct.txt;data/run_ids_s0_5pct.txt",
         "figure": "figures/cost_vs_failure.pdf"},
        {"result_id": "R3", "paper_item": "World reconciliation",
         "tables": "tables/table_world_reconciliation.csv;tables/table_world_reconciliation.tex",
         "source_data": "data/world_reconciliation.csv;data/run_manifests.jsonl",
         "run_ids_file": "data/run_ids_primary_5pct.txt", "figure": ""},
        {"result_id": "R4", "paper_item": "Cost and false alarms",
         "tables": "tables/table_cost_false_alarms.csv;tables/table_cost_false_alarms.tex",
         "source_data": "data/false_alarm_bounds.csv;data/run_record.csv",
         "run_ids_file": "data/run_ids_false_alarms_5pct.txt",
         "figure": "figures/false_alarms_vs_exposure.pdf;figures/cost_vs_failure.pdf"},
        {"result_id": "R5", "paper_item": "Oracle diagnosis",
         "tables": "tables/table_oracle_by_seed.csv;tables/table_oracle.tex",
         "source_data": "data/oracle_diagnosis.json;data/oracle_trace_s5000.csv",
         "run_ids_file": "data/run_ids_oracle_5pct.txt", "figure": ""},
    ])
    result_map.to_csv(pkg / "RESULT_MAP.csv", index=False)
    _write(pkg / "RESULT_MAP.md",
           "# Result-to-source map\n\n```\n" +
           result_map.to_string(index=False) +
           "\n```\n\nEvery run ID is listed in `data/run_record.csv` and "
           "`data/run_ids_*.txt`. Complete per-run manifests, metrics and status "
           "are in `data/run_manifests.jsonl`.\n")

    prov = f"""# Provenance

- Frozen execution commit: `{COMMIT}`
- Reporting revision: `{REPORT_COMMIT}`
- Final package revision: current `HEAD` at packaging time
- Docker image: `{IMAGE}`
- Study: `{STUDY_ID}`
- Evidence class: SYNTHETIC

## Artifact revisions

| Artifact | Produced by |
|---|---|
| `frozen_study/frozen_plan.json`, `freeze_manifest.json`, `split_manifest.json` | `{COMMIT}` |
| 1,080 run manifests, metrics, status and parquet records | `{COMMIT}` |
| `frozen_study/claim_index.csv`, `report_manifest.json`, figures | `{COMMIT}` |
| Acceptance tracker and acceptance JSON | `{COMMIT}` regenerated; committed at `95d5e61` |
| `AUDIT_REPORT.md`, tables, result map, this package | `{REPORT_COMMIT}` reporting revision |

## Build and verify commands

```bash
cd /home/tanglab/Desktop/TheVOC
make build
docker compose run --rm -T isac freeze --plan /workspace/configs/confirmatory.yaml
docker compose run --rm -T isac evaluate --plan /workspace/configs/confirmatory.yaml --gpus 0
docker compose run --rm -T isac verify --study-id {STUDY_ID}
docker compose run --rm -T isac report --study-id {STUDY_ID}
```

## Replay commands

```bash
docker compose run --rm -T isac reproduce --run-id synthetic-useful-fused_s2-s5000-r500-943b14eed784
docker compose run --rm -T isac resume --run-id synthetic-useful-fused_s2-s5000-r500-943b14eed784
```

## Provisional metadata overwrite

`study-d7cb97256544f7018e43` is the provisional original study. An attempted
refreeze before the container could see `.git` reused its study ID and rewrote
its study metadata and assets. Its run artifacts were not changed. Use
`{STUDY_ID}` for final evidence; retain `study-d7...` only as provisional history.
"""
    _write(pkg / "PROVENANCE.md", prov)

    readme = f"""# Frozen evidence package: {STUDY_ID}

Portable audit package for the synthetic ISAC confirmatory study. It is
read-only with respect to the frozen outputs and starts no new simulations.

## First deliverable

The paper Results section should use this package and the verified tables in
`tables/`. Do not start a new study until this package has been reviewed.

- Primary finding: **inconclusive in synthetic simulation**.
- 5% useful cue: 6/24 vs 4/24 timely; world-mean difference -8.70 pp
  (95% CI -21.74 to 0.00); pooled difference -8.33 pp (CI -21.05 to 0.00).
- 2.5% reverses: +8.70 pp world-mean (CI 0.00 to 21.74).
- Cost is effectively equal (+0.0079 pp); false-alarm target is not certified.

## Contents

- `AUDIT_REPORT.md`, `PROVENANCE.md`, `RESULT_MAP.csv`
- `config/`: frozen configuration, Dockerfile, compose, locks, tracker
- `data/`: run records, complete manifests, reconciliation, comparisons, oracle
- `tables/`: CSV and LaTeX tables
- `figures/`: PDFs, source CSVs, figure map
- `frozen_study/`: original study-level metadata, claims and figures
- `manuscript/results_limitations.md` and `.tex`
- `tests/`: host and container test reports, acceptance tracker
- `verify_package.py`: independent check from packaged records
- `LARGE_ARTIFACTS.md`: where parquet records live

## Verify

```bash
python3 deliverables/{STUDY_ID}/verify_package.py
```
"""
    _write(pkg / "README.md", readme)

    large = f"""# Large artifacts

The package contains every per-run manifest, metric, status and checksum, but
not the 95 MB of decision, outcome, ledger and IQ-like parquet records.

Full frozen study directory:

`/home/tanglab/Desktop/TheVOC/artifacts/{STUDY_ID}`

Each run directory contains `decisions.parquet`, `outcomes.parquet`,
`resource_ledger.parquet`, `quality.json`, `SHA256SUMS` and `SHA256SUMS`-covered
files. The package's `data/run_file_checksums.csv` records the file hashes so a
copy of the full directory can be checked without trusting the copy.

To verify a full copy from a clean checkout:

```bash
docker compose run --rm -T isac verify --study-id {STUDY_ID}
```
"""
    _write(pkg / "LARGE_ARTIFACTS.md", large)

    _write(pkg / "manuscript" / "results_limitations.md", RESULTS_MD)
    _write(pkg / "manuscript" / "results_limitations.tex", RESULTS_TEX)
    shutil.copy2(ROOT / "scripts" / "verify_evidence_package.py", pkg / "verify_package.py")
    shutil.copy2(ROOT / "scripts" / "build_evidence_package.py",
                 pkg / "provenance" / "build_evidence_package.py")

    (pkg / "checksums").mkdir(exist_ok=True)
    lines = []
    for pth in sorted(pkg.rglob("*")):
        if pth.is_file() and pth.name != "SHA256SUMS":
            lines.append(f"{_sha(pth)}  {pth.relative_to(pkg)}")
    (pkg / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps({"package": str(pkg), "files": len(lines)}, indent=2))
    return 0


RESULTS_MD = """## Results

The confirmatory comparison is inconclusive in synthetic simulation. At the 5% operating point with a useful cue, fused S2 produced 6 timely detections out of 24 eligible events, compared with 4 out of 24 for the communication-disabled controller. The mean per-world deadline-failure difference was -8.70 percentage points (95% CI -21.74 to 0.00), and the pooled event-weighted difference was -8.33 percentage points (95% CI -21.05 to 0.00). Both intervals include zero, so the study does not establish a benefit. At 2.5%, the descriptive direction reversed: fused S2 produced 3 timely detections versus 5 for the no-comms controller, with a world-mean difference of +8.70 percentage points (95% CI 0.00 to 21.74).

Realized sensing cost was effectively equal. At 5%, fused S2 used 1.007% of eligible resource elements and the no-comms controller used 0.999%, a difference of 0.0079 percentage points, inside the prespecified 0.1-point tolerance. No cost saving is claimed because the policies were not matched at a common reliability and no false-alarm-compliant operating point was established. At 5%, fused S2 recorded 17 false alarms and no-comms 16 over 1,124.79 eligible idle seconds. The point rates were 0.907/min and 0.853/min, but the one-sided 95% upper bounds were 1.360/min and 1.296/min, above the 1/min target. The false-alarm constraint is therefore not certified, and the 2.5% point rates were above the target.

Seven of 30 worlds contained no eligible events. These seven worlds did not enter either deadline-failure estimate, but they did contribute idle exposure and realized cost. The 23 event-bearing worlds contained 24 eligible events and supplied the paired failure analysis. Oracle traces show that every onset was covered by a look, but the covering look straddled the onset and was weak; the following post-onset look had a log-likelihood ratio of about 7.36 and, from an accumulator of -2, could not reach the threshold of 8. Across event-bearing worlds, the oracle produced 0 timely, 10 late and 14 missed detections. It is a diagnostic reference, not an upper bound.

## Limitations

All reported results are synthetic and conditional on the analytic channel, synthetic traffic and motion model. The primary comparison contains only 24 eligible events, and both primary intervals include zero; the study is underpowered for a small effect. The reversal at 2.5% cautions against presenting the 5% point estimate as a monotone benefit of communication side information. The false-alarm target is not certified, so no claim of a compliant operating point or a fixed-reliability cost saving is supported. The oracle uses the shared detector and burst geometry and is not evidence of achievable performance.

Ray-traced, measured-IQ replay, NeuralMTI and paired-lab branches remain blocked or unevaluated. No claim about hardware, over-the-air resources or real deployments is made. The provisional `study-d7...` metadata was overwritten during a failed refreeze; its run artifacts are retained, but final evidence comes from `study-0ba...`. A fresh-seed follow-up sized for the observed variance has not yet been run.
"""

RESULTS_TEX = r"""\section{Results}

The confirmatory comparison is inconclusive in synthetic simulation. At the 5\% operating point with a useful cue, fused S2 produced 6 timely detections out of 24 eligible events, compared with 4 out of 24 for the communication-disabled controller. The mean per-world deadline-failure difference was $-8.70$ percentage points (95\% CI $-21.74$ to $0.00$), and the pooled event-weighted difference was $-8.33$ percentage points (95\% CI $-21.05$ to $0.00$). Both intervals include zero, so the study does not establish a benefit. At 2.5\%, the descriptive direction reversed: fused S2 produced 3 timely detections versus 5 for the no-comms controller, with a world-mean difference of $+8.70$ percentage points (95\% CI $0.00$ to $21.74$).

Realized sensing cost was effectively equal. At 5\%, fused S2 used 1.007\% of eligible resource elements and the no-comms controller used 0.999\%, a difference of 0.0079 percentage points, inside the prespecified 0.1-point tolerance. No cost saving is claimed because the policies were not matched at a common reliability and no false-alarm-compliant operating point was established. At 5\%, fused S2 recorded 17 false alarms and no-comms 16 over 1,124.79 eligible idle seconds. The point rates were 0.907/min and 0.853/min, but the one-sided 95\% upper bounds were 1.360/min and 1.296/min, above the 1/min target. The false-alarm constraint is therefore not certified, and the 2.5\% point rates were above the target.

Seven of 30 worlds contained no eligible events. These seven worlds did not enter either deadline-failure estimate, but they did contribute idle exposure and realized cost. The 23 event-bearing worlds contained 24 eligible events and supplied the paired failure analysis. Oracle traces show that every onset was covered by a look, but the covering look straddled the onset and was weak; the following post-onset look had a log-likelihood ratio of about 7.36 and, from an accumulator of $-2$, could not reach the threshold of 8. Across event-bearing worlds, the oracle produced 0 timely, 10 late and 14 missed detections. It is a diagnostic reference, not an upper bound.

\section{Limitations}

All reported results are synthetic and conditional on the analytic channel, synthetic traffic and motion model. The primary comparison contains only 24 eligible events, and both primary intervals include zero; the study is underpowered for a small effect. The reversal at 2.5\% cautions against presenting the 5\% point estimate as a monotone benefit of communication side information. The false-alarm target is not certified, so no claim of a compliant operating point or a fixed-reliability cost saving is supported. The oracle uses the shared detector and burst geometry and is not evidence of achievable performance.

Ray-traced, measured-IQ replay, NeuralMTI and paired-lab branches remain blocked or unevaluated. No claim about hardware, over-the-air resources or real deployments is made. The provisional \texttt{study-d7...} metadata was overwritten during a failed refreeze; its run artifacts are retained, but final evidence comes from \texttt{study-0ba...}. A fresh-seed follow-up sized for the observed variance has not yet been run.
"""


if __name__ == "__main__":
    raise SystemExit(main())
