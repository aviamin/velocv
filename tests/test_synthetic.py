import cv2
import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.core.ballistic import G
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_trajectory_matches_kinematics():
    times = np.arange(50) / 100.0
    p0, v0 = np.array([0.0, 0.0, 5.0]), np.array([1.0, -2.0, 0.0])
    traj = ballistic_trajectory(p0, v0, times)
    assert np.allclose(traj[0], p0)
    assert traj[10, 1] == pytest.approx(-2.0 * 0.1 + 0.5 * G * 0.01, abs=1e-9)


def test_render_ball_clip(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(30) / 60.0
    traj = ballistic_trajectory(np.array([-0.5, 0.0, 3.0]),
                                np.array([1.5, -2.0, 0.0]), times)
    out = tmp_path / "clip.mp4"
    masks = render_ball_clip(out, cam, traj, ball_diam_m=0.22, fps=60.0)

    assert out.exists() and len(masks) == 30
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()
    # mask diameter matches pinhole prediction on frame 0
    cols = np.where(masks[0].any(axis=0))[0]
    measured = cols.max() - cols.min() + 1
    predicted = cam.f * 0.22 / traj[0, 2]
    assert measured == pytest.approx(predicted, rel=0.08)
