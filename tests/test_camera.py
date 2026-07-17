import numpy as np
import pytest
from velocv.core.camera import CameraModel, TIER_ESTIMATED


def make_cam():
    return CameraModel(fx=1500.0, fy=1500.0, cx=960.0, cy=540.0,
                       width=1920, height=1080)


def test_project_backproject_roundtrip():
    cam = make_cam()
    pts = np.array([[0.5, -0.2, 3.0], [-1.0, 0.8, 10.0]])
    uv = cam.project(pts)
    back = cam.backproject(uv, pts[:, 2])
    assert np.allclose(back, pts, atol=1e-9)


def test_project_center_ray():
    cam = make_cam()
    uv = cam.project(np.array([[0.0, 0.0, 5.0]]))
    assert np.allclose(uv, [[960.0, 540.0]])


def test_estimated_focal_from_hfov():
    cam = CameraModel.estimated(1920, 1080, hfov_deg=90.0)
    # tan(45°)=1 → fx = width/2
    assert cam.fx == pytest.approx(960.0)
    assert cam.tier == TIER_ESTIMATED
    assert cam.cx == pytest.approx(960.0) and cam.cy == pytest.approx(540.0)


def test_undistort_identity_when_no_distortion():
    cam = make_cam()
    uv = np.array([[100.0, 200.0], [1800.0, 900.0]])
    assert np.allclose(cam.undistort_points(uv), uv)


def test_yaml_roundtrip(tmp_path):
    cam = make_cam()
    p = tmp_path / "camera.yaml"
    cam.to_yaml(p)
    cam2 = CameraModel.from_yaml(p)
    assert cam2.fx == cam.fx and cam2.tier == cam.tier
    assert np.allclose(cam2.dist, cam.dist)
    assert (cam2.width, cam2.height) == (1920, 1080)


def test_equality_does_not_crash_on_array_field():
    a, b = make_cam(), make_cam()
    assert a == b
    c = CameraModel(fx=999.0, fy=1500.0, cx=960.0, cy=540.0, width=1920, height=1080)
    assert a != c
