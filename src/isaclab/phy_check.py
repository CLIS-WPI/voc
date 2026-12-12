"""Physical-path check inside the PHY container.

A successful import is not a ray-tracing result. The ray trace is attempted on
the upstream simple-reflector scene. If OptiX fails, the branch is BLOCKED and
the analytic GLRT adapter is still executed and labeled as analytic.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import numpy as np

from .glrt import score_glrt


def _analytic_adapter() -> dict:
    """Stationary and moving complex observations at the published geometry."""
    c = 299792458.0
    fc = 3.5e9
    distance_m = 4.0
    los_delay_s = distance_m / c
    n = 8
    k = 16
    times = np.linspace(0.0, 0.066, n)
    # Stationary: constant phase, no Doppler. The zero-frequency template is
    # removed with the clutter and must abstain.
    stationary = np.ones((n, k), dtype=np.complex128)
    still = score_glrt(stationary, times, frequency_hz=0.0)
    speed = 1.0
    doppler = fc * speed / c
    phase = np.exp(-1j * 2 * np.pi * doppler * times)
    moving = phase[:, None] * np.ones((n, k))
    moving = moving + 2.0
    motion = score_glrt(moving, times, frequency_hz=-doppler)
    return {
        "label": "analytic_not_ray_traced",
        "los_delay_ns_expected": los_delay_s * 1e9,
        "doppler_hz_expected": doppler,
        "stationary_reason": still.reason,
        "moving_reason": motion.reason,
        "moving_statistic": motion.value,
    }


def run_phy_check(root: Path) -> dict:
    out: dict = {"gpu": "0", "analytic": _analytic_adapter()}
    try:
        import sionna
        from sionna.rt import PlanarArray, Receiver, Transmitter, load_scene
        out["sionna_version"] = getattr(sionna, "__version__", "unknown")
        scene = load_scene(sionna.rt.scene.simple_reflector)
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                    horizontal_spacing=0.5, pattern="iso", polarization="V")
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                    horizontal_spacing=0.5, pattern="iso", polarization="V")
        scene.add(Transmitter(name="tx", position=[0, 0, 2]))
        scene.add(Receiver(name="rx", position=[4, 0, 2]))
        scene.frequency = 3.5e9
        paths = scene.compute_paths()
        # tau is delay in seconds. The first path of a 4 m link is LOS.
        tau = np.array(paths.tau)
        tau = np.squeeze(tau)
        flat = np.asarray(tau, dtype=float).reshape(-1)
        flat = flat[np.isfinite(flat)]
        out["ray_trace"] = {
            "status": "PASS",
            "n_delays": int(flat.size),
            "los_delay_ns": float(np.min(flat) * 1e9) if flat.size else None,
            "reflected_delay_ns": float(np.partition(flat, 1)[1] * 1e9) if flat.size > 1 else None,
        }
        out["decision"] = "READY_FOR_REVIEW" if out["analytic"]["moving_reason"] == "ok" else "HOLD"
    except Exception as exc:
        out["ray_trace"] = {
            "status": "BLOCKED",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }
        out["decision"] = "BLOCKED"
    for name in ("aerial_isac.sensing", "aerial_isac.pipeline"):
        try:
            __import__(name)
            out[name] = "import_ok"
        except Exception as exc:
            out[name] = f"UNAVAILABLE: {type(exc).__name__}: {exc}"
    dest = Path(root) / "evidence" / "integration-20261212"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "phy_check.json").write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "ray_trace"}, indent=2, default=str))
    print(json.dumps(out.get("ray_trace"), indent=2, default=str)[:4000])
    return out
