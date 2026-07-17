import cv2
import numpy as np
import pytest
import velocv.tracking.classify as classify_mod
import velocv.ui.cli as cli
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.tracking.classify import ObjectCategory
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def _make_plain_clip(path, n_frames=2, size=(64, 64)):
    """A tiny throwaway clip, just enough for cv2 to read a frame from."""
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    frame = np.full((h, w, 3), 40, np.uint8)
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()


def test_run_subcommand_end_to_end(tmp_path, monkeypatch):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)
    cam_yaml = tmp_path / "camera.yaml"
    cam.to_yaml(cam_yaml)

    monkeypatch.setattr(cli, "_make_tracker", lambda: FakeTracker(masks))
    rc = cli.main(["run", "--video", str(clip), "--box", "10,10,60,60",
                   "--frame", "0", "--fps", "120", "--camera", str(cam_yaml),
                   "--dim", "diameter", "--size", "0.22",
                   "--out", str(tmp_path / "out")])
    assert rc == 0
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "out" / "annotated.mp4").exists()


def test_size_ref_subcommand(capsys):
    rc = cli.main(["size-ref", "--object-px", "300", "--reference-px", "428",
                   "--reference", "card"])
    assert rc == 0
    assert "0.06" in capsys.readouterr().out


def test_run_without_box_or_select_errors(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run", "--video", "unused.mp4", "--fps", "30"])
    assert exc_info.value.code == 2
    assert "--box or --select" in capsys.readouterr().err


def test_run_unknown_category_no_size_errors(tmp_path, monkeypatch, capsys):
    clip = tmp_path / "clip.mp4"
    _make_plain_clip(clip)

    called = {}

    def fake_classify_box(frame, box, predict_fn=None):
        called["yes"] = True
        return ObjectCategory(name="unknown", dim_type="height",
                              default_size_m=None, confidence=0.0)

    monkeypatch.setattr(classify_mod, "classify_box", fake_classify_box)

    def fail_run_pipeline(*a, **k):
        raise AssertionError("run_pipeline must not be called")

    monkeypatch.setattr(cli, "run_pipeline", fail_run_pipeline)

    rc = cli.main(["run", "--video", str(clip), "--box", "0,0,10,10",
                   "--fps", "30"])
    assert rc == 2
    assert called["yes"]
    err = capsys.readouterr().err
    assert "unknown category and no --size given" in err


def test_run_dim_mismatch_no_size_errors(tmp_path, monkeypatch, capsys):
    clip = tmp_path / "clip.mp4"
    _make_plain_clip(clip)

    def fake_classify_box(frame, box, predict_fn=None):
        return ObjectCategory(name="car", dim_type="height",
                              default_size_m=1.5, confidence=0.9)

    monkeypatch.setattr(classify_mod, "classify_box", fake_classify_box)

    def fail_run_pipeline(*a, **k):
        raise AssertionError("run_pipeline must not be called")

    monkeypatch.setattr(cli, "run_pipeline", fail_run_pipeline)

    rc = cli.main(["run", "--video", str(clip), "--box", "0,0,10,10",
                   "--fps", "30", "--dim", "diameter"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--dim diameter does not match detected category" in err
    assert "1.5" in err


def test_size_ref_garbage_reference_errors(capsys):
    rc = cli.main(["size-ref", "--object-px", "300", "--reference-px", "428",
                   "--reference", "not-a-number"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--reference must be" in err
