import numpy as np
import pytest
import velocv.ui.cli as cli
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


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
