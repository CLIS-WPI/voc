"""Physical-path check for the PHY service (Sionna RT 1.2.1, GPU 0).

Known-geometry fixture. Transmitter (-2, 0, 1) m and receiver (2, 0, 1) m face a 1 m x 1 m
reflector centred on the origin in the z = 0 plane, at fc = 3.5 GHz. The line of sight is
4 m and the single specular bounce is 2*sqrt(2^2 + 1^2) m, so the expected delays are
13.3426 ns and 14.9174 ns. Both are computed by the ray tracer on the GPU and compared with
the closed form; nothing here is a stored number.

Checks, each reported PASS/FAIL against a tolerance fixed in this file before the run:

1. delays   LOS and reflected delay agree with geometry to 1e-3 ns;
2. doppler  the solver's Doppler for a reflector moving at +1 m/s in z agrees with the finite
            difference -fc * d(tau)/dt of two ray traces, including the sign;
3. fixture  the same GLRT interface (`score_glrt` -> `nlp`) is run on channel snapshots built
            from ray-traced paths, h_n[k] = sum_p a_p exp(-j 2 pi (fc + f_k) tau_p(t_n)), for a
            stationary reflector (null) and a reflector moving at 1 m/s, with complex noise set
            to 10 dB below the reflected path. Sionna's path coefficient `a` carries no carrier
            phase (measured: a phase change of 7e-7 rad for a 0.13 rad physical change), so the
            carrier phase is applied here from the traced delay.

The null check reports the empirical false-alarm rate at a fixed `nlp` threshold of 4.0. The
GLRT bank has at most 33 bins, so the Bonferroni ceiling is 33 * 1e-4. The threshold was fixed
before any fixture was run and was not tuned on it. The check says the interface and sign
conventions work on ray-traced physics. It does not replace the calibrated study.

The Aerial reference replay and NeuralMTI are reported as BLOCKED with their reasons.
"""

from __future__ import annotations

import json
import os
import platform
import traceback
from pathlib import Path

import numpy as np

from .glrt import score_glrt

C = 299792458.0
FC = 3.5e9
TX = [-2.0, 0.0, 1.0]
RX = [2.0, 0.0, 1.0]
SUBCARRIER_SPACING_HZ = 360e3     # one resource block
N_SUBCARRIERS = 16
APERTURE_S = 0.066
SAMPLE_TIMES_S = np.array([0.0, 0.004, 0.010, 0.022, 0.040, 0.066])   # nonuniform look
NLP_THRESHOLD = 4.0
SNR_DB = 10.0
N_DRAWS = 2000
NOISE_SEED = 31337
TOL_DELAY_NS = 1e-3
TOL_DOPPLER_REL = 0.01
SPEED_MPS = 1.0


def _scene():
    import sionna
    from sionna.rt import PlanarArray, Receiver, Transmitter, load_scene
    scene = load_scene(sionna.rt.scene.simple_reflector, merge_shapes=False)
    scene.frequency = FC
    arr = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
                      pattern="iso", polarization="V")
    scene.tx_array = arr
    scene.rx_array = arr
    scene.add(Transmitter(name="tx", position=TX))
    scene.add(Receiver(name="rx", position=RX))
    return scene


def _trace(scene, z: float, vz: float) -> dict[str, np.ndarray]:
    from sionna.rt import PathSolver
    obj = scene.get("reflector")
    obj.position = [0.0, 0.0, float(z)]
    obj.velocity = [0.0, 0.0, float(vz)]
    p = PathSolver()(scene, max_depth=1, los=True, specular_reflection=True)
    re, im = (np.asarray(t, dtype=np.float64).ravel() for t in p.a)
    return {"tau_s": np.asarray(p.tau, dtype=np.float64).ravel(),
            "doppler_hz": np.asarray(p.doppler, dtype=np.float64).ravel(),
            "a": re + 1j * im,
            "valid": np.asarray(p.valid).ravel().astype(bool)}


def _channel(paths: dict[str, np.ndarray]) -> np.ndarray:
    """CSI over subcarriers for one snapshot, carrier phase applied from the traced delay."""
    fk = (np.arange(N_SUBCARRIERS) - (N_SUBCARRIERS - 1) / 2.0) * SUBCARRIER_SPACING_HZ
    ph = np.exp(-2j * np.pi * (FC + fk)[None, :] * paths["tau_s"][:, None])
    return (paths["a"][:, None] * ph).sum(axis=0)


def _look_scores(clean: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(N_DRAWS)
    for i in range(N_DRAWS):
        y = clean + noise_std * (rng.standard_normal(clean.shape)
                                 + 1j * rng.standard_normal(clean.shape)) / np.sqrt(2.0)
        s = score_glrt(y, SAMPLE_TIMES_S, min_samples=4, bank_span_s=APERTURE_S)
        out[i] = np.nan if s.nlp is None else s.nlp
    return out


def _gpu() -> dict:
    info: dict = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["device_count"] = torch.cuda.device_count()
        info["device_0"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - environment dependent
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _checks() -> dict:
    import drjit
    import mitsuba
    import sionna
    out: dict = {"sionna": sionna.__version__, "mitsuba": mitsuba.__version__,
                 "drjit": drjit.__version__,
                 "scope": "synthetic known-geometry fixture; not an Aerial or field-trace replay"}
    scene = _scene()
    out["variant"] = mitsuba.variant()

    ref = _trace(scene, 0.0, SPEED_MPS)
    order = np.argsort(ref["tau_s"])
    tau_ns = ref["tau_s"][order] * 1e9
    expected_los = 4.0 / C * 1e9
    expected_refl = 2.0 * np.sqrt(2.0 ** 2 + 1.0 ** 2) / C * 1e9
    out["delays"] = {
        "n_paths": int(ref["valid"].sum()),
        "measured_ns": [float(x) for x in tau_ns],
        "expected_ns": [expected_los, expected_refl],
        "abs_error_ns": [abs(float(tau_ns[0]) - expected_los), abs(float(tau_ns[1]) - expected_refl)]
                        if tau_ns.size >= 2 else None,
    }
    out["delays"]["status"] = "PASS" if (tau_ns.size == 2 and max(out["delays"]["abs_error_ns"])
                                         < TOL_DELAY_NS) else "FAIL"

    dz, dt = 0.002, 0.002 / SPEED_MPS
    t0 = _trace(scene, 0.0, 0.0)["tau_s"][order]
    t1 = _trace(scene, dz, 0.0)["tau_s"][order]
    fd_finite = -FC * (t1 - t0) / dt
    fd_solver = ref["doppler_hz"][order]
    rel = abs(fd_solver[1] - fd_finite[1]) / max(abs(fd_finite[1]), 1e-9)
    out["doppler"] = {"solver_hz": [float(x) for x in fd_solver],
                      "finite_difference_hz": [float(x) for x in fd_finite],
                      "relative_error_reflected": float(rel),
                      "sign_agrees": bool(np.sign(fd_solver[1]) == np.sign(fd_finite[1])),
                      "los_doppler_hz": float(fd_solver[0]),
                      "convention": "positive Doppler when the path shortens; GLRT model "
                                    "y_n = c + a exp(+j 2 pi f t)"}
    out["doppler"]["status"] = ("PASS" if (rel < TOL_DOPPLER_REL and out["doppler"]["sign_agrees"]
                                           and abs(fd_solver[0]) < 1e-9) else "FAIL")

    def snapshots(speed: float) -> np.ndarray:
        rows = []
        for t in SAMPLE_TIMES_S:
            p = _trace(scene, speed * t, speed)
            rows.append(_channel({k: v[np.argsort(p["tau_s"])] for k, v in p.items()}))
        return np.stack(rows)

    still, moving = snapshots(0.0), snapshots(SPEED_MPS)
    a_refl = float(np.abs(ref["a"][order][1]))
    noise_std = a_refl * 10 ** (-SNR_DB / 20.0)
    rng = np.random.default_rng(NOISE_SEED)
    nul = _look_scores(still, noise_std, rng)
    mov = _look_scores(moving, noise_std, rng)
    bins = 2 * 16 + 1
    fa = float(np.mean(nul >= NLP_THRESHOLD))
    det = float(np.mean(mov >= NLP_THRESHOLD))
    ceiling = bins * 10 ** (-NLP_THRESHOLD)
    sigma = np.sqrt(ceiling * (1 - ceiling) / N_DRAWS)
    out["fixture"] = {
        "samples_per_look": int(SAMPLE_TIMES_S.size), "sample_times_ms": (SAMPLE_TIMES_S * 1e3).tolist(),
        "subcarriers": N_SUBCARRIERS, "snr_db_on_reflected_path": SNR_DB, "draws": N_DRAWS,
        "nlp_threshold": NLP_THRESHOLD, "reflector_speed_mps": SPEED_MPS,
        "stationary": {"false_alarm_rate": fa, "bonferroni_ceiling": ceiling,
                       "median_nlp": float(np.nanmedian(nul)), "p99_nlp": float(np.nanpercentile(nul, 99))},
        "moving": {"detection_rate": det, "median_nlp": float(np.nanmedian(mov)),
                   "p01_nlp": float(np.nanpercentile(mov, 1))},
        "criteria": {"stationary_fa_le": ceiling + 3 * sigma, "moving_detection_ge": 0.90},
    }
    out["fixture"]["status"] = ("PASS" if fa <= ceiling + 3 * sigma and det >= 0.90 else "FAIL")
    return out


BLOCKED = {
    "aerial_reference_replay": {
        "status": "BLOCKED",
        "reason": ("The two fetched NVIDIA traces carry no motion-onset labels: 002 has camera "
                   "target tracks only and 008 has none, and only 32 MiB prefixes were "
                   "fetched (full traces are ~16 GB each). A detector replay without onset "
                   "labels cannot score timeliness or false alarms, so it is not run."),
        "exact_command": "make fetch SOURCE=nvidia RUNS=002,008 TRACE_BYTES=17179869184  # full traces, then a labelled replay",
    },
    "neuralmti": {
        "status": "BLOCKED",
        "reason": "NeuralMTI package and model weights are not in any image or vendor tree.",
        "exact_command": "python -c 'import neuralmti'",
    },
}


def run_phy_check(root: Path) -> dict:
    out: dict = {"host": platform.node(), "gpu": _gpu(), "gpu_index": "0",
                 "source_sha": os.environ.get("ISAC_SOURCE_SHA"),
                 "tree_hash": os.environ.get("ISAC_TREE_HASH")}
    try:
        out.update(_checks())
        statuses = [out[k]["status"] for k in ("delays", "doppler", "fixture")]
        out["decision"] = "READY_FOR_REVIEW" if all(s == "PASS" for s in statuses) else "HOLD"
    except Exception as exc:
        out["ray_trace_error"] = {"error": f"{type(exc).__name__}: {exc}",
                                  "traceback": traceback.format_exc(limit=10)}
        out["decision"] = "BLOCKED"
    out["blocked_branches"] = BLOCKED
    for name in ("aerial_isac.sensing", "aerial_isac.pipeline"):
        try:
            __import__(name)
            out[name] = "import_ok"
        except Exception as exc:
            out[name] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"
    dest = Path(root) / "evidence" / "integration-20261212" / "phy"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "phy_check.json").write_text(json.dumps(out, indent=2, sort_keys=True, default=str),
                                         encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return out
