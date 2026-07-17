import json

import numpy as np
import yaml
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.validate.physics import run_regression, validate_clip, validate_dir
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def _make_clip(tmp_path, name="drop.mp4"):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / name
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)
    cam_yaml = tmp_path / "camera.yaml"
    cam.to_yaml(cam_yaml)
    cfg = {"fps": 120.0, "box": [10, 10, 60, 60], "frame": 0,
           "dim": "diameter", "size_m": 0.22, "camera_yaml": str(cam_yaml)}
    return clip, cfg, masks


def test_validate_clip_reports_fitted_g(tmp_path):
    clip, cfg, masks = _make_clip(tmp_path)
    row = validate_clip(clip, cfg, tmp_path / "out", tracker=FakeTracker(masks))
    assert row["mode"] == "flight"
    assert abs(row["fitted_g_ms2"] - 9.81) / 9.81 < 0.1
    assert row["fitted_g_error_pct"] < 10.0


def test_validate_dir_writes_report(tmp_path):
    clip, cfg, masks = _make_clip(tmp_path)
    (tmp_path / "drop.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    # patch tracker creation by passing FakeTracker through
    report = validate_dir(tmp_path, tmp_path / "out", tracker=FakeTracker(masks))
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "fitted_g" in text and "drop.mp4" in text


def test_run_regression(tmp_path):
    metrics = run_regression(tmp_path / "reg")
    assert metrics["mode"] == "flight"


def test_validate_clip_falls_back_to_estimated_camera(tmp_path):
    # No camera_yaml key at all: validate_clip must derive a CameraModel
    # from the video's own width/height via CameraModel.estimated(),
    # rather than requiring a camera file or crashing.
    clip, cfg, masks = _make_clip(tmp_path)
    cfg = dict(cfg)
    del cfg["camera_yaml"]
    row = validate_clip(clip, cfg, tmp_path / "out", tracker=FakeTracker(masks))
    assert isinstance(row["mode"], str)
    assert row["mode"] in ("flight", "general", "none")


def test_validate_dir_skips_clips_without_sidecar(tmp_path):
    # Clip #1 has a matching sidecar and should be validated.
    clip, cfg, masks = _make_clip(tmp_path, name="drop.mp4")
    (tmp_path / "drop.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Clip #2 has no matching sidecar and must be silently skipped: not
    # validated, not an error.
    _make_clip(tmp_path, name="nosidecar.mp4")

    report = validate_dir(tmp_path, tmp_path / "out", tracker=FakeTracker(masks))
    assert report.exists()

    data = json.loads((tmp_path / "out" / "validation.json").read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["clip"] == "drop.mp4"

    report_text = report.read_text(encoding="utf-8")
    assert "nosidecar" not in report_text
    json_text = json.dumps(data)
    assert "nosidecar" not in json_text
