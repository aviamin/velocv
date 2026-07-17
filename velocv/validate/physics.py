"""Physics-validation harness: the README's headline numbers come from here.

Real clips: film drops/tosses, add a same-stem YAML sidecar (fps, box, frame,
dim, size_m, optional camera_yaml / known_speed_ms), run validate_dir().
Synthetic regression: run_regression() breaks loudly if the pipeline drifts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from velocv.core.ballistic import G
from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

ROW_KEYS = ("clip", "mode", "fitted_g_ms2", "fitted_g_error_pct",
            "launch_speed_ms", "speed_mean_ms", "known_speed_ms",
            "speed_error_pct", "warnings")


def validate_clip(video_path, config: dict, outdir, tracker=None) -> dict:
    cam = (CameraModel.from_yaml(config["camera_yaml"])
           if config.get("camera_yaml") else None)
    if cam is None:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        cam = CameraModel.estimated(w, h)
    res = run_pipeline(video_path, tuple(config["box"]), config.get("frame", 0),
                       config["fps"], cam, config.get("dim", "diameter"),
                       config.get("size_m"), "auto", outdir, tracker=tracker)
    m = res.metrics
    row = {"clip": Path(video_path).name, "mode": m["mode"],
           "fitted_g_ms2": m.get("fitted_g_ms2"),
           "fitted_g_error_pct": m.get("fitted_g_error_pct"),
           "launch_speed_ms": m.get("launch_speed_ms"),
           "speed_mean_ms": m.get("speed_mean_ms"),
           "known_speed_ms": config.get("known_speed_ms"),
           "speed_error_pct": None, "warnings": "; ".join(m["warnings"])}
    if config.get("known_speed_ms") and m.get("speed_mean_ms"):
        row["speed_error_pct"] = round(
            100.0 * abs(m["speed_mean_ms"] - config["known_speed_ms"])
            / config["known_speed_ms"], 2)
    return row


def validate_dir(clips_dir, outdir, tracker=None) -> Path:
    clips_dir, outdir = Path(clips_dir), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in sorted(clips_dir.glob("*.mp4")):
        sidecar = clip.with_suffix(".yaml")
        if not sidecar.exists():
            continue
        config = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
        rows.append(validate_clip(clip, config, outdir / clip.stem,
                                  tracker=tracker))

    lines = ["# VeloCV physics validation", "",
             "| " + " | ".join(ROW_KEYS) + " |",
             "|" + "---|" * len(ROW_KEYS)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in ROW_KEYS) + " |")
    report = outdir / "validation_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "validation.json").write_text(json.dumps(rows, indent=2),
                                            encoding="utf-8")
    return report


def run_regression(outdir) -> dict:
    """Synthetic end-to-end check with exact ground truth."""
    from velocv.tracking.base import FakeTracker
    from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    v0 = np.array([2.0, -3.5, 0.5])
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]), v0, times)
    clip = outdir / "regression_clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    res = run_pipeline(clip, (10, 10, 60, 60), 0, fps, cam, "diameter",
                       0.22, "auto", outdir, tracker=FakeTracker(masks))
    m = res.metrics
    speed_err = abs(m["launch_speed_ms"] - np.linalg.norm(v0)) / np.linalg.norm(v0)
    g_err = abs(m["fitted_g_ms2"] - G) / G
    assert m["mode"] == "flight", f"regression: expected flight, got {m['mode']}"
    assert speed_err < 0.05, f"regression: launch speed error {speed_err:.1%}"
    assert g_err < 0.10, f"regression: fitted-g error {g_err:.1%}"
    print(f"regression OK: speed err {speed_err:.2%}, g err {g_err:.2%}")
    return m
