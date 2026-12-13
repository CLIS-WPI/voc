"""Phase 3, Gate P: does observable traffic predict WHEN movement begins?

The unit is the first valid online decision of every cue run (maximal run of consecutive usable
forecast vintages). Features use only packets visible at the decision tick. Labels (the next
eligible onset relative to the tick) and event association are offline and never reach a model
input. No scheduler is run: a decision is defined by the production forecast and the production
cue rule (`p >= fused_theta` and `age <= fused_ttl`).
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import integration_study as S
from . import lead_audit as LA
from . import phase2 as P2
from . import phase3 as P3
from .engine import forecast_series
from .events import generate_world
from .traffic import window_features

NS_MS = 1_000_000
STEP_NS = 10 * NS_MS
BIN_MS = 50
N_BINS = 9                       # 50 ms bins out to 450 ms
HORIZON_MS = BIN_MS * N_BINS
STARTED_MS = 150                 # an onset up to 150 ms before the tick still counts as "started"
CLASSES = ["started"] + [f"b{k}" for k in range(1, N_BINS + 1)] + ["none"]   # 11
K_ALL, K_T = len(CLASSES), len(CLASSES) - 1                                  # 11 classes, 10 timing classes
CHAIN_GAP_MS = 60                # packets closer than this (observed time) belong to one burst
PHASE_MS = 100                   # task-start lattice of the generator

GATE_DIR = "gate"
_ST: dict[str, Any] = {}


def _init(st: dict[str, Any]) -> None:
    _ST.update(st)


# --------------------------------------------------------------------------- feature provenance

def provenance_rows() -> list[dict[str, Any]]:
    w = "25/100/500 ms trailing windows of OBSERVED packet time"
    rows = [
        ("count_w .. burst_w, empty_w", f"packet count, bytes, uplink ratio, length std, interarrival mean/std, max 10 ms-bin burst, empty flag; {w}",
         "packet observed_ns (capture stamp)", "when observed<=t and available<=t and feature_ready<=t", "yes", "low: only visible packets", "traffic, forecast"),
        ("last_age_s", "time since the latest AVAILABLE packet", "packet available_ns", "at t", "yes", "low", "age, ctx, traffic"),
        ("p_fc", "production forecast probability at the vintage", "function of the window features above", "at t", "yes", "low (a function of visible packets); includes total_available, a cumulative count, see below", "age, ctx, traffic"),
        ("cue_age_s", f"t minus the observed time of the first packet of the trailing burst (gaps <= {CHAIN_GAP_MS} ms)", "packet observed_ns", "when available<=t", "yes", "low", "age, ctx, traffic"),
        ("chain_n, chain_bytes, chain_ul", "packets, bytes, uplink ratio of the trailing burst", "packet observed_ns, length, direction", "when available<=t", "yes", "low", "traffic"),
        ("log_gap_prev_s", "log time since the previous cue-run decision (sentinel for the first)", "past decisions", "at t", "yes", "HIGH: the sentinel marks the first run of a world, a proxy of the world clock because most events are the fixed first event", "excluded after the clock audit"),
        ("clock_k (one-hot of t0 in 100 ms bins)", "absolute time since world start", "world clock", "at t", "yes (a clock)", "HIGH: 78% of events fall at 3.0-3.5 s (clock_audit_generator.json); used only by the clock diagnostics", "clock diagnostics"),
        ("phase_k (one-hot)", f"t mod {PHASE_MS} ms on the 10 ms forecast grid", "world clock", "at t", "yes (a clock)", "HIGH: the generator places task starts on a 100 ms lattice; used only by the phase diagnostics, never by the candidate", "phase diagnostics"),
        ("total_available", "cumulative number of visible packets since t=0", "packets", "at t", "yes", "clock proxy: excluded from every Gate P model (still inside p_fc, disclosed)", "excluded"),
        ("device id, transaction id", "source identifier", "packet header", "yes", "not used: outside the Phase 2 feature interface; the cue run could otherwise be separated from background by source", "excluded"),
        ("command issue time, command id, command type", "hidden command provenance", "generator", "no", "label/leakage: never visible", "excluded (labels and association only)"),
        ("true lead, onset, event index, seed, generator state", "labels and provenance", "generator", "no", "leakage", "excluded (labels, association and splits only)"),
        ("future burst duration, burst end", "depends on packets after t", "generator", "no", "leakage", "excluded; the mask enforces observed<=t and available<=t"),
    ]
    return [dict(zip(("feature", "definition", "source_timestamp", "availability_rule", "online_visible", "leakage_risk", "used_in"), r)) for r in rows]


# --------------------------------------------------------------------------- per-world decisions

def _usable(p: np.ndarray, age: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    sch = cfg["scheduler"]
    theta, ttl = float(sch["fused_theta"]), float(sch["fused_ttl_ms"]) * 1e-3
    return (p >= theta) & (age <= ttl)


def _chain(pk_obs: np.ndarray, pk_len: np.ndarray, pk_ul: np.ndarray, idx: np.ndarray, t_ns: int) -> tuple[float, int, float, float, list[int]]:
    """Trailing burst: walk back from the latest OBSERVED visible packet while gaps <= CHAIN_GAP_MS."""
    if idx.size == 0:
        return 10.0, 0, 0.0, 0.0, []
    order = idx[np.argsort(pk_obs[idx], kind="stable")][::-1]
    chain = [int(order[0])]
    for i in order[1:]:
        if pk_obs[chain[-1]] - pk_obs[i] <= CHAIN_GAP_MS * NS_MS:
            chain.append(int(i))
        else:
            break
    start = float(pk_obs[chain[-1]])
    c = np.asarray(chain)
    return (t_ns - start) / 1e9, len(chain), float(pk_len[c].sum()), float(pk_ul[c].mean()), chain


def class_of(rel_ms: float | None) -> int:
    """Timing class of the next onset relative to the tick: 0 started, 1..9 are 50 ms bins, 10 none."""
    if rel_ms is None or rel_ms > HORIZON_MS:
        return K_ALL - 1
    if rel_ms <= 0:
        return 0
    return int(np.ceil(rel_ms / BIN_MS))


def world_decisions(task: dict[str, Any]) -> dict[str, Any]:
    """Decisions and offline labels for one world."""
    st = _ST
    cfg = S.arm_config(Path(st["root"]), S.Arm("B", "glrt_uniform", True), "TASK_DRIVEN", None, 0.05, task.get("extra"))
    world = generate_world(int(task["seed"]), cfg, "useful")
    p, age, step = forecast_series(world, st["model"], cfg)
    warm = int(cfg["study"]["warmup_s"] * 1e9)
    windows = cfg["traffic"]["windows_ms"]
    use = _usable(p, age, cfg)
    pk = world.packets
    obs = np.asarray([x["observed_ns"] for x in pk], dtype=np.int64)
    avail = np.asarray([x["available_ns"] for x in pk], dtype=np.int64)
    ready = np.asarray([x.get("feature_ready_ns", x["available_ns"]) for x in pk], dtype=np.int64)
    ln = np.asarray([x["length_bytes"] for x in pk], dtype=float)
    ul = np.asarray([1.0 if x.get("direction") == "ul" else 0.0 for x in pk], dtype=float)
    elig = LA.eligible_indices(world, warm)
    onsets = np.asarray([int(world.events[j]["onset_ns"]) for j in elig], dtype=np.int64)
    assoc = {j: set(LA._associated(world, j)) for j in elig}
    rows: list[dict[str, Any]] = []
    n_runs_before_warm = 0
    for i in range(len(p)):
        if not use[i]:
            continue
        if i > 0 and use[i - 1]:
            continue                        # not the first vintage of the run
        t0 = i * step
        if t0 < warm:
            n_runs_before_warm += 1
            continue
        feats, _ = window_features(pk, int(t0), windows)
        vis = np.where((ready <= t0) & (obs <= t0) & (avail <= t0))[0]
        cage, cn, cby, cul, chain = _chain(obs, ln, ul, vis, int(t0))
        # offline labels
        cand = onsets[onsets >= t0 - STARTED_MS * NS_MS]
        o_star, j_star = None, None
        if cand.size:
            k = int(np.argmin(cand))
            o_star = int(cand[k])
            j_star = elig[int(np.where(onsets == o_star)[0][0])]
        rel_ms = None if o_star is None else (o_star - t0) / NS_MS
        cls = class_of(rel_ms)
        chain_set = set(chain)
        linked = [j for j in elig if assoc[j] & chain_set]
        rows.append({
            "seed": int(task["seed"]), "t0_ms": t0 // NS_MS, "phase": int((t0 // NS_MS) % PHASE_MS) // 10,
            "x": [float(v) for v in feats[:-1]] + [float(p[i]), float(cage), float(cn), float(cby), float(cul)],
            "cls": cls, "rel_ms": rel_ms, "event_j": j_star,
            "associated": bool(j_star is not None and j_star in linked and cls != K_ALL - 1),
            "linked_events": linked,
        })
    ev_rows = []
    for j in elig:
        a = sorted(assoc[j])
        first_dec = next((r["t0_ms"] for r in rows if j in r["linked_events"]), None)
        ev_rows.append({"seed": int(task["seed"]), "event": j, "onset_ms": int(world.events[j]["onset_ns"]) // NS_MS,
                        "n_assoc_packets": len(a), "first_associated_decision_ms": first_dec,
                        "external": world.event_meta[j]["external"] if world.event_meta else None})
    return {"seed": int(task["seed"]), "rows": rows, "events": ev_rows, "duration_ns": int(world.duration_ns),
            "n_usable_ticks": int(use.sum()), "n_pre_warm_runs": n_runs_before_warm}


FEATURE_NAMES: list[str] = []


def feature_names(cfg_windows=(25, 100, 500)) -> list[str]:
    names = []
    for w in cfg_windows:
        names += [f"{k}_{w}" for k in ("count", "bytes", "ul_ratio", "bytes_std", "iat_mean", "iat_std", "burst", "empty")]
    names += ["last_age_s"]            # total_available is dropped
    names += ["p_fc", "cue_age_s", "chain_n", "chain_bytes", "chain_ul"]
    return names


def build(root: Path, cohort: str, extra: dict | None, workers: int, tag: str | None = None) -> dict[str, Any]:
    """Decisions for every world of a cohort; cached per cohort, resumable by whole file."""
    out = root / P3.RAW / GATE_DIR / f"{tag or cohort}.json.gz"
    if out.exists():
        with gzip.open(out, "rt") as f:
            return json.load(f)
    P3.assert_fresh(root)
    from .phase2_grid import states
    st = states(root)["TASK_DRIVEN"]
    seeds = P3.seeds(cohort)
    tasks = [{"seed": s, "extra": extra} for s in seeds]
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(st,)) as pool:
        for r in pool.map(world_decisions, tasks, chunksize=2):
            res.append(r)
    data = {"cohort": cohort, "tag": tag or cohort, "seeds": seeds, "extra": extra, "model_hash": st["model_hash"],
            "feature_names": feature_names(), "worlds": res}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f)
    tmp.replace(out)
    return data


# --------------------------------------------------------------------------- arrays

class Data:
    """Flat arrays over decisions: X (features), y (class), wid (world index), assoc, phase."""

    def __init__(self, data: dict[str, Any]):
        self.seeds = [w["seed"] for w in data["worlds"]]
        X, y, wid, assoc, phase, tms, rel = [], [], [], [], [], [], []
        for k, w in enumerate(data["worlds"]):
            for r in w["rows"]:
                X.append(r["x"]); y.append(r["cls"]); wid.append(k); assoc.append(r["associated"])
                phase.append(r["phase"]); tms.append(r["t0_ms"]); rel.append(np.nan if r["rel_ms"] is None else r["rel_ms"])
        self.X = np.asarray(X, float).reshape(-1, len(data["feature_names"]))
        self.y = np.asarray(y, int)
        self.wid = np.asarray(wid, int)
        self.assoc = np.asarray(assoc, bool)
        self.phase = np.asarray(phase, int)
        self.t_ms = np.asarray(tms, float)
        self.rel_ms = np.asarray(rel, float)
        self.names = data["feature_names"]
        self.n_worlds = len(data["worlds"])
        self.events = [e for w in data["worlds"] for e in w["events"]]

    @property
    def occ(self) -> np.ndarray:
        return (self.y != K_ALL - 1).astype(float)

    @property
    def cond(self) -> np.ndarray:
        """Conditional-timing set: decisions whose cue is provenance-associated with the next eligible event
        (late cues, class 'started', included)."""
        return self.assoc & (self.y != K_ALL - 1)

    def cols(self, names: list[str]) -> np.ndarray:
        return self.X[:, [self.names.index(n) for n in names]]


AGE = ["cue_age_s", "last_age_s", "p_fc"]
CTX = AGE + ["count_500", "count_100"]
DETAIL = [n for n in feature_names() if n not in AGE]
ALLF = feature_names()


def _design(d: Data, names: list[str], mu=None, sd=None, squares: bool = False):
    Z = d.cols(names)
    if squares:
        Z = np.hstack([Z, Z[:, :1] ** 2])        # cue-age squared
    if mu is None:
        mu, sd = Z.mean(0), Z.std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
    return (Z - mu) / sd, mu, sd


def _phase_design(d: Data) -> np.ndarray:
    return np.eye(PHASE_MS // 10)[d.phase]


N_CLOCK = 61


def _clock_design(d: Data) -> np.ndarray:
    """One-hot of the absolute decision time in 100 ms bins over the first 6 s (the generator's fixed event sits near 3 s)."""
    return np.eye(N_CLOCK)[np.minimum((d.t_ms // 100).astype(int), N_CLOCK - 1)]


class Model:
    """Occurrence (binary) and timing (10-class) heads over one feature set; `kind` selects the family."""

    def __init__(self, name: str, occ_feats: list[str] | None, time_feats: list[str] | None, C_occ=1.0, C_time=1.0,
                 squares=False, phase=False, clock=False):
        self.name, self.occ_f, self.time_f = name, occ_feats, time_feats
        self.C_occ, self.C_time, self.squares, self.phase, self.clock = C_occ, C_time, squares, phase, clock

    def _x(self, d: Data, feats, fit=None):
        Z, mu, sd = _design(d, feats, None if fit is None else fit[0], None if fit is None else fit[1], self.squares)
        if self.phase:
            Z = np.hstack([Z, _phase_design(d)])
        if self.clock:
            Z = np.hstack([Z, _clock_design(d)])
        return Z, mu, sd

    def fit(self, d: Data) -> "Model":
        from sklearn.linear_model import LogisticRegression
        a = 0.5
        occ_mask = np.ones(len(d.y), bool)
        # pooled occurrence and timing laws (training only)
        self.pi_occ = (d.occ.sum() + a) / (len(d.y) + 2 * a)
        tm = d.cond
        cnt = np.bincount(d.y[tm], minlength=K_T).astype(float) + a
        self.pi_time = cnt / cnt.sum()
        self.occ_clf = self.time_clf = None
        if self.occ_f is not None:
            Z, mu, sd = self._x(d, self.occ_f)
            self.occ_fit = (mu, sd)
            self.occ_clf = LogisticRegression(C=self.C_occ, max_iter=3000).fit(Z, d.occ)
        if self.time_f is not None:
            Z, mu, sd = self._x(d, self.time_f)
            self.time_fit = (mu, sd)
            clf = LogisticRegression(C=self.C_time, max_iter=3000).fit(Z[tm], d.y[tm])
            self.time_clf = clf
        return self

    def predict(self, d: Data, X_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(P(occurrence), conditional timing law over the 10 timing classes)."""
        n = len(d.y)
        if self.occ_clf is None:
            po = np.full(n, self.pi_occ)
        else:
            Z, _, _ = self._x(d, self.occ_f, self.occ_fit)
            po = self.occ_clf.predict_proba(Z)[:, 1]
        if self.time_clf is None:
            pt = np.tile(self.pi_time, (n, 1))
        else:
            Z, _, _ = self._x(d, self.time_f, self.time_fit)
            raw = self.time_clf.predict_proba(Z)
            pt = np.full((n, K_T), 1e-6)
            pt[:, self.time_clf.classes_] = raw
            pt = pt / pt.sum(1, keepdims=True)
        return po, pt


def timing_loss(pt: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multiclass Brier over the 10 timing classes, per decision."""
    Y = np.zeros_like(pt)
    ok = y < K_T
    Y[np.where(ok)[0], y[ok]] = 1.0
    return ((pt - Y) ** 2).sum(1)


def occ_loss(po: np.ndarray, occ: np.ndarray) -> np.ndarray:
    return (po - occ) ** 2


def full_loss(po: np.ndarray, pt: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Brier over all 11 classes of the composed law P(k) = P(occ) pi_k, P(none) = 1 - P(occ)."""
    P = np.hstack([po[:, None] * pt, (1 - po)[:, None]])
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return ((P - Y) ** 2).sum(1)


# --------------------------------------------------------------------------- bootstrap

def world_boot(d: Data, diff: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean per-decision difference over `mask`, with a world bootstrap that recomputes the ratio."""
    w = d.wid[mask]
    num = np.bincount(w, weights=diff[mask], minlength=d.n_worlds)
    den = np.bincount(w, minlength=d.n_worlds).astype(float)
    est = num.sum() / max(den.sum(), 1.0)
    dn = den[idx].sum(1)
    boot = np.where(dn > 0, num[idx].sum(1) / np.maximum(dn, 1.0), np.nan)
    return float(est), boot


def summarize(est: float, boot: np.ndarray) -> dict[str, float]:
    b = boot[np.isfinite(boot)]
    p_two = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return {"est": est, "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975)), "p_two_sided": p_two}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# --------------------------------------------------------------------------- stages

def stage_gate_smoke(root: Path, workers: int = 4) -> dict[str, Any]:
    import time
    t = time.time()
    data = build(root, "smoke", None, min(workers, 4))
    d = Data(data)
    return {"seconds": round(time.time() - t, 1), "decisions": int(len(d.y)), "associated": int(d.cond.sum()),
            "events": len(d.events), "class_counts": np.bincount(d.y, minlength=K_ALL).tolist(),
            "events_with_assoc_decision": sum(e["first_associated_decision_ms"] is not None for e in d.events),
            "n_features": d.X.shape[1]}


# --------------------------------------------------------------------------- model families

C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
FAMILIES: dict[str, dict[str, Any]] = {
    "pool": dict(occ=None, time=None),
    "age": dict(occ=AGE, time=AGE, squares=True),
    "ctx": dict(occ=CTX, time=CTX, squares=True),
    "occ_traffic": dict(occ=ALLF, time=None),
    "time_traffic": dict(occ=None, time=ALLF),
    "traffic": dict(occ=ALLF, time=ALLF),
    "phase": dict(occ=[], time=[], phase=True),
    "age_phase": dict(occ=AGE, time=AGE, squares=True, phase=True),
    "traffic_phase": dict(occ=ALLF, time=ALLF, phase=True),
    "clock": dict(occ=[], time=[], clock=True),
    "age_clock": dict(occ=AGE, time=AGE, squares=True, clock=True),
    "traffic_clock": dict(occ=ALLF, time=ALLF, clock=True),
}
BASELINES = ("pool", "age", "ctx")


def _mk(name: str, C_occ: float, C_time: float) -> Model:
    f = FAMILIES[name]
    return Model(name, f["occ"], f["time"], C_occ, C_time, f.get("squares", False), f.get("phase", False), f.get("clock", False))


def fit_families(train: Data, tune: Data) -> tuple[dict[str, Model], list[dict[str, Any]]]:
    """Fit every family on training worlds; regularisation chosen per head on tuning worlds."""
    models: dict[str, Model] = {}
    rows: list[dict[str, Any]] = []
    for name, f in FAMILIES.items():
        best = {}
        for head, feats in (("occ", f["occ"]), ("time", f["time"])):
            if feats is None:
                best[head] = (1.0, None)
                continue
            res = []
            for C in C_GRID:
                m = _mk(name, C if head == "occ" else 1.0, C if head == "time" else 1.0).fit(train)
                po, pt = m.predict(tune)
                loss = (occ_loss(po, tune.occ).mean() if head == "occ" else timing_loss(pt[tune.cond], tune.y[tune.cond]).mean())
                res.append((float(loss), C))
                rows.append({"family": name, "head": head, "C": C, "tune_loss": float(loss)})
            best[head] = (min(res)[1], min(res)[0])
        m = _mk(name, best["occ"][0], best["time"][0]).fit(train)
        models[name] = m
    return models, rows


def losses(m: Model, d: Data) -> dict[str, np.ndarray]:
    po, pt = m.predict(d)
    return {"timing": timing_loss(pt, d.y), "occ": occ_loss(po, d.occ),
            "full": full_loss(po, pt, d.y), "po": po, "pt": pt}


def shuffled(d: Data, seed: int = 20261214) -> Data:
    """World-shuffled traffic control: permute the detail block among decisions of equal (cue-age bin,
    500 ms-count bin, clock phase), keeping cue age, forecast confidence and phase intact."""
    import copy
    rng = np.random.default_rng(seed)
    out = copy.copy(d)
    X = d.X.copy()
    a = d.cols(["cue_age_s"])[:, 0]
    c = d.cols(["count_500"])[:, 0]
    qa = np.digitize(a, np.quantile(a, [0.2, 0.4, 0.6, 0.8]))
    qc = np.digitize(c, np.quantile(c, [0.25, 0.5, 0.75]))
    key = qa * 100 + qc * 10 + d.phase
    det = [d.names.index(n) for n in DETAIL]
    for k in np.unique(key):
        ids = np.where(key == k)[0]
        perm = rng.permutation(ids)
        X[np.ix_(ids, det)] = d.X[np.ix_(perm, det)]
    out.X = X
    return out


# --------------------------------------------------------------------------- lock, screening, diagnostics

B_BOOT = 10_000
BOOT_SEED = 20261213
PROTOCOL_RULE = {
    "unit": "first valid online decision of each cue run (maximal run of usable forecast vintages)",
    "timing_claim": "baseline - candidate multiclass Brier over the 10 timing classes, associated decisions (late included)",
    "occurrence_claim": "baseline - candidate binary Brier over all decisions",
    "interval": "paired world bootstrap, 10000 replicates, ratio recomputed, percentile 95%",
    "multiplicity": "Holm over {timing, occurrence}, two-sided bootstrap p, family alpha 0.05",
    "timing_pass": "interval lower bound > 0 AND Holm-adjusted p < 0.05 AND candidate beats the world-shuffled control (lower bound > 0) "
                   "AND no phase-only artefact AND the predicted placement choices change on tuning data",
    "occurrence_pass": "Holm-adjusted p < 0.05 AND estimate > 0 AND beats the world-shuffled control (lower bound > 0) AND no phase-only artefact",
    "phase_artefact": "phase-only or clock-only model beats the pooled law on screening (lower bound > 0, timing or occurrence) AND the candidate "
                      "gain over the baseline has lower bound <= 0 on the randomised clock-origin cohort",
    "placement_change": "evaluated only if the statistical parts pass: argmax over locked horizons of sum_k p(k|x) q(a,k) differs from the "
                        "locked fixed horizon on >= 10% of tuning decisions with mean predicted hit-probability gain >= 1 pp",
}


def _load(root: Path, cohort: str, extra=None, tag=None, workers=56) -> Data:
    return Data(build(root, cohort, extra, workers, tag))


def stage_gate_fit(root: Path, workers: int = 56) -> dict[str, Any]:
    """Training and tuning worlds only: fit, regularise, choose the strongest simple baselines, write the lock."""
    train, tune = _load(root, "train", workers=workers), _load(root, "tune", workers=workers)
    models, grid_rows = fit_families(train, tune)
    ev = root / P3.EVID / GATE_DIR
    P3.csv_out(ev / "tuning_grid.csv", grid_rows)
    sel = []
    scores: dict[str, dict[str, float]] = {}
    for name, m in models.items():
        L = losses(m, tune)
        scores[name] = {"timing_tune": float(L["timing"][tune.cond].mean()), "occ_tune": float(L["occ"].mean()),
                        "C_occ": m.C_occ, "C_time": m.C_time}
        sel.append({"family": name, **scores[name]})
    P3.csv_out(ev / "tuning_selection.csv", sel)
    base_t = min(BASELINES, key=lambda n: scores[n]["timing_tune"])
    base_o = min(BASELINES, key=lambda n: scores[n]["occ_tune"])
    lock = {"protocol": P3.PROTOCOL_VERSION, "rule": PROTOCOL_RULE, "baseline_timing": base_t, "baseline_occurrence": base_o,
            "candidate": "traffic", "C": {n: [m.C_occ, m.C_time] for n, m in models.items()}, "scores_tune": scores,
            "features": ALLF, "age_features": AGE, "detail_features": DETAIL,
            "n_train_worlds": train.n_worlds, "n_train_decisions": int(len(train.y)), "n_train_cond": int(train.cond.sum()),
            "n_tune_worlds": tune.n_worlds, "n_tune_decisions": int(len(tune.y)), "n_tune_cond": int(tune.cond.sum()),
            "bootstrap": {"B": B_BOOT, "seed": BOOT_SEED}, "classes": CLASSES}
    lock["lock_sha256"] = P3.sha_json({k: v for k, v in lock.items() if k != "lock_sha256"})
    S._write(ev / "gate_lock.json", lock)
    return lock


def _compare(d: Data, A: dict[str, np.ndarray], Bm: dict[str, np.ndarray], key: str, mask: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    est, boot = world_boot(d, A[key] - Bm[key], mask, idx)
    return summarize(est, boot)


def evaluate(d: Data, models: dict[str, Model], lock: dict[str, Any]) -> dict[str, Any]:
    idx = np.random.default_rng(BOOT_SEED).integers(0, d.n_worlds, size=(B_BOOT, d.n_worlds))
    L = {n: losses(m, d) for n, m in models.items()}
    sh = shuffled(d)
    Lsh = losses(models["traffic"], sh)
    allm = np.ones(len(d.y), bool)
    bt, bo = L[lock["baseline_timing"]], L[lock["baseline_occurrence"]]
    out: dict[str, Any] = {"n_decisions": int(len(d.y)), "n_cond": int(d.cond.sum()), "n_worlds": d.n_worlds, "contrasts": {}}
    cand = L["traffic"]
    c = out["contrasts"]
    c["timing: baseline - candidate"] = _compare(d, bt, cand, "timing", d.cond, idx)
    c["occurrence: baseline - candidate"] = _compare(d, bo, cand, "occ", allm, idx)
    c["timing: shuffled - candidate"] = _compare(d, Lsh, cand, "timing", d.cond, idx)
    c["occurrence: shuffled - candidate"] = _compare(d, Lsh, cand, "occ", allm, idx)
    c["timing: pool - age (diagnostic)"] = _compare(d, L["pool"], L["age"], "timing", d.cond, idx)
    c["occurrence: pool - age (diagnostic)"] = _compare(d, L["pool"], L["age"], "occ", allm, idx)
    c["timing: pool - candidate (diagnostic)"] = _compare(d, L["pool"], cand, "timing", d.cond, idx)
    c["timing: age - candidate (diagnostic)"] = _compare(d, L["age"], cand, "timing", d.cond, idx)
    c["timing: pool - phase-only (clock diagnostic)"] = _compare(d, L["pool"], L["phase"], "timing", d.cond, idx)
    c["occurrence: pool - phase-only (clock diagnostic)"] = _compare(d, L["pool"], L["phase"], "occ", allm, idx)
    c["timing: age - age+phase (clock diagnostic)"] = _compare(d, L["age"], L["age_phase"], "timing", d.cond, idx)
    c["timing: traffic - traffic+phase (clock diagnostic)"] = _compare(d, L["traffic"], L["traffic_phase"], "timing", d.cond, idx)
    c["timing: pool - clock-only (clock diagnostic)"] = _compare(d, L["pool"], L["clock"], "timing", d.cond, idx)
    c["occurrence: pool - clock-only (clock diagnostic)"] = _compare(d, L["pool"], L["clock"], "occ", allm, idx)
    c["timing: age - age+clock (clock diagnostic)"] = _compare(d, L["age"], L["age_clock"], "timing", d.cond, idx)
    c["occurrence: age - age+clock (clock diagnostic)"] = _compare(d, L["age"], L["age_clock"], "occ", allm, idx)
    c["timing: traffic - traffic+clock (clock diagnostic)"] = _compare(d, L["traffic"], L["traffic_clock"], "timing", d.cond, idx)
    c["timing: time_traffic vs pool (diagnostic, timing head only)"] = _compare(d, L["pool"], L["time_traffic"], "timing", d.cond, idx)
    c["occurrence: occ_traffic vs pool (diagnostic, occurrence head only)"] = _compare(d, L["pool"], L["occ_traffic"], "occ", allm, idx)
    out["mean_loss"] = {n: {"timing_cond": float(L[n]["timing"][d.cond].mean()), "occurrence": float(L[n]["occ"].mean()),
                            "full11": float(L[n]["full"].mean())} for n in L}
    out["mean_loss"]["shuffled_traffic"] = {"timing_cond": float(Lsh["timing"][d.cond].mean()),
                                            "occurrence": float(Lsh["occ"].mean()), "full11": float(Lsh["full"].mean())}
    out["L"] = L
    return out


def calibration_rows(d: Data, L: dict[str, dict[str, np.ndarray]], names=("pool", "age", "traffic")) -> list[dict[str, Any]]:
    """Conditional-timing calibration (mean predicted vs observed class frequency), median, coverage of the central 80% set."""
    rows = []
    m = d.cond
    y = d.y[m]
    centers = np.array([-25.0] + [BIN_MS * (k - 0.5) for k in range(1, N_BINS + 1)])
    for n in names:
        pt = L[n]["pt"][m]
        for k in range(K_T):
            rows.append({"model": n, "class": CLASSES[k], "mean_pred": float(pt[:, k].mean()), "observed": float((y == k).mean()),
                         "n": int(m.sum())})
        cdf = np.cumsum(pt, 1)
        lo = (cdf < 0.10).sum(1)
        hi = np.minimum((cdf < 0.90).sum(1), K_T - 1)
        cover = float(((y >= lo) & (y <= hi)).mean())
        med = np.array([centers[min(int((c < 0.5).sum()), K_T - 1)] for c in cdf])
        rows.append({"model": n, "class": "summary", "median_abs_err_ms": float(np.median(np.abs(med - centers[y]))),
                     "coverage_central80": cover, "mean_set_width_bins": float((hi - lo + 1).mean()), "n": int(m.sum())})
    return rows


def event_accounting(d: Data) -> dict[str, Any]:
    ev = d.events
    n = len(ev)
    none = sum(e["n_assoc_packets"] == 0 for e in ev)
    first = [(e["first_associated_decision_ms"], e["onset_ms"]) for e in ev if e["first_associated_decision_ms"] is not None]
    late = sum(a > o for a, o in first)
    return {"eligible_events": n, "external_motion_no_cue": sum(bool(e["external"]) for e in ev), "no_associated_packets": none,
            "cue_visible_decision_before_onset": len(first) - late, "late_decision_after_onset": late,
            "no_usable_decision_despite_packets": n - none - len(first)}


def stage_gate_screen(root: Path, workers: int = 56) -> dict[str, Any]:
    """One-use screening cohort. Refuses to run twice; applies the locked rule mechanically."""
    ev = root / P3.EVID / GATE_DIR
    lock = json.loads((ev / "gate_lock.json").read_text())
    if (ev / "gate_decision.json").exists():
        raise SystemExit("the screening cohort is one-use: gate_decision.json already exists")
    train = _load(root, "train", workers=workers)
    tune = _load(root, "tune", workers=workers)
    models, _ = fit_families(train, tune)
    assert {n: [m.C_occ, m.C_time] for n, m in models.items()} == lock["C"], "fit does not reproduce the lock"
    scr = _load(root, "screen", workers=workers)
    res = evaluate(scr, models, lock)
    c = res["contrasts"]
    hp = holm({"timing": c["timing: baseline - candidate"]["p_two_sided"],
               "occurrence": c["occurrence: baseline - candidate"]["p_two_sided"]})
    status = {"holm_p": hp}
    phase_signal = any(c[k]["lo"] > 0 for k in ("timing: pool - phase-only (clock diagnostic)", "occurrence: pool - phase-only (clock diagnostic)",
                                                "timing: pool - clock-only (clock diagnostic)", "occurrence: pool - clock-only (clock diagnostic)"))
    status["phase_only_signal_on_screen"] = bool(phase_signal)
    t, o = c["timing: baseline - candidate"], c["occurrence: baseline - candidate"]
    status["timing_stat_pass"] = bool(t["lo"] > 0 and hp["timing"] < 0.05 and c["timing: shuffled - candidate"]["lo"] > 0)
    status["occurrence_stat_pass"] = bool(hp["occurrence"] < 0.05 and o["est"] > 0 and c["occurrence: shuffled - candidate"]["lo"] > 0)
    status["pending_clock_diagnostic_if_phase_signal"] = bool(phase_signal)
    status["pending_placement_change_if_timing_stat_pass"] = bool(status["timing_stat_pass"])
    cal = calibration_rows(scr, res["L"])
    P3.csv_out(ev / "screen_calibration_timing.csv", cal)
    P3.csv_out(ev / "screen_contrasts.csv", [{"contrast": k, **v} for k, v in c.items()])
    P3.csv_out(ev / "screen_mean_loss.csv", [{"model": k, **v} for k, v in res["mean_loss"].items()])
    acc = event_accounting(scr)
    dec = {"protocol": P3.PROTOCOL_VERSION, "lock_sha256": lock["lock_sha256"], "cohort": "screen", "decision_status": status,
           "contrasts": c, "mean_loss": res["mean_loss"], "n_decisions": res["n_decisions"], "n_cond": res["n_cond"],
           "n_worlds": res["n_worlds"], "event_accounting": acc,
           "baseline_timing": lock["baseline_timing"], "baseline_occurrence": lock["baseline_occurrence"]}
    S._write(ev / "gate_decision.json", dec)
    return dec


def stage_gate_clock(root: Path, workers: int = 56) -> dict[str, Any]:
    """Randomised task-lattice cohort: models fixed on training worlds, evaluated once."""
    ev = root / P3.EVID / GATE_DIR
    lock = json.loads((ev / "gate_lock.json").read_text())
    train, tune = _load(root, "train", workers=workers), _load(root, "tune", workers=workers)
    models, _ = fit_families(train, tune)
    shift = {"robot": {"task_lattice_shift_ms": "random", "task_clock_origin_s": "random"}}
    d = _load(root, "clock_diagnostic", shift, "clock_diagnostic", workers)
    res = evaluate(d, models, lock)
    P3.csv_out(ev / "clock_contrasts.csv", [{"contrast": k, **v} for k, v in res["contrasts"].items()])
    out = {"cohort": "clock_diagnostic", "extra": shift, "contrasts": res["contrasts"], "mean_loss": res["mean_loss"],
           "n_decisions": res["n_decisions"], "n_cond": res["n_cond"], "n_worlds": res["n_worlds"],
           "phase_histogram_decisions": np.bincount(d.phase, minlength=10).tolist(),
           "phase_histogram_events_associated": np.bincount(d.phase[d.cond], minlength=10).tolist()}
    S._write(ev / "clock_diagnostic.json", out)
    return out


def stage_provenance(root: Path, workers: int = 0) -> dict[str, Any]:
    P3.csv_out(root / P3.EVID / "feature_provenance.csv", provenance_rows())
    return {"rows": len(provenance_rows()), "model_features": ALLF}
