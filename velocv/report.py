"""Machine-readable metrics + plots. README numbers come from metrics.json,
never from hand-typing."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from velocv.core.ballistic import G, FlightFit, implied_fps
from velocv.core.smoothing import Kinematics

AXES = ("X (right)", "Y (down)", "Z (depth)")


def _plot_series(t, arr, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, label in enumerate(AXES):
        ax.plot(t, arr[:, i], label=label)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(outdir: str | Path, kinematics: Kinematics | None,
                 flight: FlightFit | None, meta: dict) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {"mode": meta["mode"], "tier": meta["tier"],
               "capture_fps": meta["capture_fps"], "warnings": meta["warnings"],
               "dim_type": meta.get("dim_type"), "size_m": meta.get("size_m"),
               "n_frames_used": 0}

    if kinematics is not None:
        metrics["n_frames_used"] = int(len(kinematics.t))
        metrics["speed_mean_ms"] = round(float(np.mean(kinematics.speed)), 4)
        metrics["speed_max_ms"] = round(float(np.max(kinematics.speed)), 4)
        metrics["speed_mean_kmh"] = round(metrics["speed_mean_ms"] * 3.6, 4)
        _plot_series(kinematics.t, kinematics.pos, "position (m)", outdir / "position.png")
        _plot_series(kinematics.t, kinematics.vel, "velocity (m/s)", outdir / "velocity.png")
        _plot_series(kinematics.t, kinematics.acc, "acceleration (m/s^2)", outdir / "acceleration.png")

    if flight is not None:
        metrics["launch_speed_ms"] = round(flight.launch_speed, 4)
        metrics["launch_angle_deg"] = round(flight.launch_angle_deg, 2)
        metrics["residual_rms_px"] = round(flight.residual_rms_px, 3)
        if flight.fitted_g is not None:
            metrics["fitted_g_ms2"] = round(flight.fitted_g, 4)
            metrics["fitted_g_error_pct"] = round(
                100.0 * abs(flight.fitted_g - G) / G, 2)
            metrics["implied_fps"] = round(
                implied_fps(flight.fitted_g, meta["capture_fps"]), 2)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axhline(flight.residual_rms_px, color="tab:red", ls="--",
                   label=f"RMS {flight.residual_rms_px:.2f} px")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("reprojection residual (px)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "residuals.png", dpi=120)
        plt.close(fig)

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                         encoding="utf-8")
    return metrics
