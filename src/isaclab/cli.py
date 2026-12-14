"""Project CLI.  One entrypoint for local and container jobs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import load_config


def _project_root() -> Path:
    env = os.environ.get("ISAC_ROOT")
    if env:
        return Path(env).resolve()
    pkg = Path(__file__).resolve()
    for cand in (pkg.parents[2], Path.cwd(), Path("/workspace")):
        if (cand / "configs").is_dir():
            return cand.resolve()
    return pkg.parents[2]


ROOT = _project_root()


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="isaclab")
    p.add_argument("--root", default=str(ROOT))
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("preflight", "lock", "doctor"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None)

    sp = sub.add_parser("audit-sources")
    sp.add_argument("--offline", action="store_true")
    sp = sub.add_parser("fetch")
    sp.add_argument("--source", default="nvidia")
    sp.add_argument("--runs", default="002,008")
    sp.add_argument("--include-trace-bytes", type=int, default=0)
    sub.add_parser("verify-data")

    sp = sub.add_parser("replay")
    sp.add_argument("--runs", default="002,008")
    sp.add_argument("--gpu", type=int, default=0)
    sp.add_argument("--config", default=None)

    sp = sub.add_parser("smoke")
    sp.add_argument("--gpu", type=int, default=0)
    sp.add_argument("--config", default=str(ROOT / "configs" / "smoke.yaml"))

    sp = sub.add_parser("pilot")
    sp.add_argument("--plan", default=str(ROOT / "configs" / "pilot.yaml"))
    sp.add_argument("--gpu", type=int, default=0)

    sp = sub.add_parser("freeze")
    sp.add_argument("--plan", default=str(ROOT / "configs" / "confirmatory.yaml"))

    sp = sub.add_parser("evaluate")
    sp.add_argument("--plan", default=str(ROOT / "configs" / "confirmatory.yaml"))
    sp.add_argument("--gpus", default="0")

    for name in ("report", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--study-id", default=None)

    sp = sub.add_parser("reproduce")
    sp.add_argument("--run-id", required=True)
    sp = sub.add_parser("resume")
    sp.add_argument("--run-id", required=True)
    sp = sub.add_parser("paired")
    sp.add_argument("--study-id", default=None)

    sp = sub.add_parser("test")
    sp.add_argument("--kind", default="cpu", choices=["cpu", "gpu", "failure", "all"])
    sp.add_argument("--gpu", type=int, default=0)

    sp = sub.add_parser("accept")
    sp.add_argument("--ids", default=None)
    sp.add_argument("--write-tracker", action="store_true")

    sp = sub.add_parser("run")
    sp.add_argument("--policy", default="fused_s2")
    sp.add_argument("--seed", type=int, default=3000)
    sp.add_argument("--cue", default="useful", choices=["none", "delayed", "useful"])
    sp.add_argument("--budget", type=float, default=0.05)
    sp.add_argument("--config", default=str(ROOT / "configs" / "smoke.yaml"))

    sub.add_parser("status")
    sub.add_parser("detector-check")
    sub.add_parser("detector-parity")
    sub.add_parser("dev-pilot")
    dc = sub.add_parser("dev-compare")
    dc.add_argument("--mode", default="CONTROLLED_CUE", choices=["CONTROLLED_CUE", "TASK_DRIVEN"])
    dc.add_argument("--budget", type=float, default=0.05)
    dc.add_argument("--core-only", action="store_true")
    dc.add_argument("--workers", type=int, default=32)
    dc.add_argument("--label", default=None)
    for name in ("verify-dev", "report-dev"):
        vp = sub.add_parser(name)
        vp.add_argument("--tags", nargs="*", default=None)
    al = sub.add_parser("dev-aliasing")
    al.add_argument("--raw", required=True, help="a stage2_validation directory of per-world gz files")
    al.add_argument("--out", required=True)
    sub.add_parser("phy-check")
    sub.add_parser("p2-smoke")
    g4 = sub.add_parser("p3")
    g4.add_argument("stage")
    g4.add_argument("--workers", type=int, default=56)
    g5 = sub.add_parser("p4")
    g5.add_argument("stage")
    g5.add_argument("--workers", type=int, default=56)
    g6 = sub.add_parser("p5")
    g6.add_argument("stage")
    g6.add_argument("--workers", type=int, default=56)
    g3 = sub.add_parser("p2-grid")
    g3.add_argument("stage")
    g3.add_argument("--workers", type=int, default=56)
    g2 = sub.add_parser("p2-gate-a")
    g2.add_argument("stage", choices=["dev", "freeze", "validate"])
    g2.add_argument("--workers", type=int, default=48)
    pp = sub.add_parser("p2-prior")
    pp.add_argument("--out", default="evidence/phase2-20261212/prior_recompute")

    a = p.parse_args(argv)
    root = Path(a.root).resolve()
    from . import studies, reporting

    if a.cmd == "preflight":
        _print(studies.preflight(root, load_config(a.config)))
    elif a.cmd == "lock":
        _print(studies.lock(root, load_config(a.config) if getattr(a, "config", None) else None))
    elif a.cmd == "doctor":
        _print(studies.doctor(root, load_config(a.config)))
    elif a.cmd == "audit-sources":
        from .ingest import audit_sources
        _print(audit_sources(root, network=not a.offline))
    elif a.cmd == "fetch":
        from .ingest import fetch_nvidia
        if a.source != "nvidia":
            raise SystemExit("only nvidia source is fetchable here")
        _print(fetch_nvidia(root, tuple(a.runs.split(",")), a.include_trace_bytes))
    elif a.cmd == "verify-data":
        from .ingest import verify_data
        _print(verify_data(root))
    elif a.cmd == "replay":
        from .replay import run_replay_checks
        _print(run_replay_checks(root, a.runs.split(","), a.gpu, load_config(a.config)))
    elif a.cmd == "smoke":
        cfg = load_config(a.config)
        _print(studies.smoke(root, cfg, a.gpu))
    elif a.cmd == "pilot":
        cfg = load_config(a.plan)
        if int(a.gpu) != int(cfg["devices"]["gpu_index"]):
            raise SystemExit("this pilot is pinned to the authorized GPU 0")
        _print(studies.pilot(root, cfg, Path(a.plan).stem))
    elif a.cmd == "freeze":
        _print(studies.freeze(root, load_config(a.plan), Path(a.plan).stem))
    elif a.cmd == "evaluate":
        _print(studies.evaluate(root, load_config(a.plan), Path(a.plan).stem, a.gpus))
    elif a.cmd == "report":
        sid = a.study_id or _latest_study(root)
        sd = root / "artifacts" / sid
        _print(reporting.build_study_report(sd, sid))
    elif a.cmd == "verify":
        sid = a.study_id or _latest_study(root)
        _print(reporting.verify_study(root / "artifacts" / sid))
    elif a.cmd == "reproduce":
        rd = _find_run(root, a.run_id)
        _print(reporting.reproduce_run(rd, root))
    elif a.cmd == "resume":
        rd = _find_run(root, a.run_id)
        _print(reporting.resume_run(rd, root))
    elif a.cmd == "paired":
        sid = a.study_id or _latest_study(root)
        sd = root / "artifacts" / sid
        from .reporting import load_run_metrics
        from .experiment import paired_comparison
        df = load_run_metrics(sd)
        _print(paired_comparison(df.to_dict("records"), "fused_s2", "s0_decusum",
                                 "useful", 0.05, n_boot=10000))
    elif a.cmd == "test":
        import subprocess
        args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp=/tmp/pytest"]
        if a.kind == "gpu":
            args += ["tests/gpu", "-m", "gpu"]
        elif a.kind == "failure":
            args += ["tests/failure"]
        elif a.kind == "all":
            args += ["tests"]
        else:
            args += ["tests", "-m", "not gpu"]
        raise SystemExit(subprocess.call(args, cwd=str(root)))
    elif a.cmd == "accept":
        from .acceptance import run_acceptance
        ids = a.ids.split(",") if a.ids else None
        _print(run_acceptance(root, ids, write_tracker=a.write_tracker))
    elif a.cmd == "run":
        cfg = load_config(a.config)
        from .events import generate_world
        from .experiment import fit_assets
        from .engine import run_episode
        from .metrics import score_episode
        assets = fit_assets(cfg, [1000], [2000], a.cue)
        w = generate_world(a.seed, cfg, a.cue)
        res = run_episode(w, cfg, a.policy, densities=assets.densities,
                          model=assets.model, budget_fraction=a.budget, seed=a.seed)
        sc = score_episode(w, res.alarms_ns, cfg["scheduler"]["deadline_ms"],
                           cfg["study"]["warmup_s"])
        _print({"policy": res.policy, "alarms": res.alarms_ns, "score": sc.to_dict(),
                "scheduler": res.scheduler})
    elif a.cmd == "status":
        _print(_status(root))
    elif a.cmd == "detector-check":
        from .studies import doctor
        report = doctor(root, load_config())
        if not report.get("source_tree_match"):
            raise SystemExit("source tree hash mismatch")
        import subprocess
        code = subprocess.call([
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--basetemp=/tmp/pytest", "tests/test_glrt_kernel.py",
        ], cwd=str(root))
        raise SystemExit(code)
    elif a.cmd == "detector-parity":
        from .parity import run_parity
        _print(run_parity(root))
    elif a.cmd == "dev-pilot":
        from .integration_study import run_branch
        s = run_branch(root, workers=32, pilot=True, full=True, label="pilot")
        _print({"tag": s["tag"], "thresholds": s["thresholds"], "placement": s["placement"],
                "arms": [{k: x[k] for k in ("arm", "eligible", "timely", "false_alarms")}
                         for x in s["arms"]]})
    elif a.cmd == "dev-compare":
        from .integration_study import run_branch
        s = run_branch(root, mode=a.mode, budget=a.budget, full=not a.core_only,
                       workers=a.workers, label=a.label)
        _print({"tag": s["tag"], "elapsed_s": s["elapsed_s"], "placement": s["placement"],
                "thresholds": s["thresholds"], "paired": s["paired"],
                "interaction": s.get("interaction")})
    elif a.cmd == "dev-aliasing":
        from .integration_study import _read_gz, _write, aliasing_diagnostic, sensing_candidates
        rows = [r for r in (_read_gz(f) for f in sorted((root / a.raw).glob("seed_*.json.gz"))) if r]
        res = {"raw": a.raw, "worlds": len(rows),
               "arms": aliasing_diagnostic(rows, [x.id for x in sensing_candidates()])}
        _write(root / a.out, res)
        _print(res)
    elif a.cmd == "verify-dev":
        from .integration_study import reconcile_negative_value
        from .verify_dev import verify_run
        base = root / "evidence/integration-20261212"
        tags = a.tags or sorted(p.parent.name for p in base.glob("*/summary.json")
                                if p.parent.name != "pilot")
        res = {"negative_value": reconcile_negative_value(root),
               "runs": {t: verify_run(root, t) for t in tags}}
        _print({"negative_value_gap": res["negative_value"]["absolute_gap"],
                "runs": {t: {"ok": v["ok"], "problems": v["problem_count"]}
                         for t, v in res["runs"].items()}})
        if not all(v["ok"] for v in res["runs"].values()):
            raise SystemExit(1)
    elif a.cmd == "report-dev":
        from .verify_dev import render_results
        base = root / "evidence/integration-20261212"
        tags = a.tags or sorted(p.parent.name for p in base.glob("*/summary.json")
                                if p.parent.name != "pilot")
        for t in tags:
            s = json.loads((base / t / "summary.json").read_text())
            text = render_results(s)
            (base / t / "results_snippet.md").write_text(text, encoding="utf-8")
            print(text)
    elif a.cmd == "phy-check":
        from .phy_check import run_phy_check
        run_phy_check(root)
    elif a.cmd == "p3":
        from . import phase3
        _print(phase3.dispatch(root, a.stage, workers=a.workers))
    elif a.cmd == "p4":
        from . import phase4
        _print(phase4.dispatch(root, a.stage, workers=a.workers))
    elif a.cmd == "p5":
        from . import phase5
        _print(phase5.dispatch(root, a.stage, workers=a.workers))
    elif a.cmd == "p2-grid":
        from . import phase2_grid as G
        if a.stage == "freeze":
            res = G.freeze(root, workers=a.workers)
            _print({"thresholds": res["thresholds"]})
        elif a.stage in ("reduce", "heldout", "heldout_run", "td_horizon_eval", "tables", "facts", "lock", "report", "recompute", "pilot_report"):
            _print(getattr(G, "stage_" + a.stage)(root, workers=a.workers))
        else:
            _print(G.run_stage(root, a.stage, workers=a.workers))
    elif a.cmd == "p2-gate-a":
        from . import phase2 as p2
        fn = {"dev": p2.gate_a_dev, "freeze": p2.gate_a_freeze, "validate": p2.gate_a_validate}[a.stage]
        _print(fn(root, workers=a.workers))
    elif a.cmd == "p2-smoke":
        from .phase2 import smoke as p2_smoke
        _print(p2_smoke(root))
    elif a.cmd == "p2-prior":
        from .phase2_audit import run as p2_prior
        res = p2_prior(root, a.out)
        _print({t: {"contrasts": v["contrasts"], "stored_cue_effect": v["stored_cue_effect"]}
                for t, v in res["table_checks"].items()})
        _print({t: {"hash_matches": v["exogenous_hash_matches"], "worlds": v["worlds"],
                    "historical_join": v["historical_join"]}
                for t, v in res["simulation_replay"].items()})
    return 0


def _latest_study(root: Path) -> str:
    base = root / "artifacts"
    cands = [d for d in base.glob("study-*") if (d / "study").is_dir()]
    if not cands:
        raise SystemExit("no study found")
    return max(cands, key=lambda d: (d / "study").stat().st_mtime).name


def _find_run(root: Path, run_id: str) -> Path:
    for p in (root / "artifacts").glob(f"study-*/{run_id}"):
        if p.is_dir():
            return p
    raise SystemExit(f"run {run_id} not found")


def _status(root: Path) -> dict:
    from .reporting import load_run_metrics
    out = {"gates": {}, "studies": {}}
    for name in ("host.json", "doctor.json", "smoke.json", "data_verification.json"):
        out["gates"][name] = (root / "artifacts" / name).exists()
    for sd in (root / "artifacts").glob("study-*"):
        try:
            out["studies"][sd.name] = {"runs": int(len(load_run_metrics(sd)))}
        except Exception:
            pass
    return out


if __name__ == "__main__":
    raise SystemExit(main())
