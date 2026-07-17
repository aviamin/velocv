import cv2
import numpy as np
import pytest
from velocv.core.calibration import (CREDIT_CARD_WIDTH_M, QUARTER_DIAMETER_M,
                                     calibrate_from_corner_sets,
                                     size_from_reference)


def test_size_from_reference():
    # object 300 px wide next to a credit card 428 px wide
    size = size_from_reference(300.0, 428.0, CREDIT_CARD_WIDTH_M)
    assert size == pytest.approx(0.06, abs=0.001)
    assert QUARTER_DIAMETER_M == pytest.approx(0.02426)


def test_calibrate_recovers_known_intrinsics():
    pattern, square = (9, 6), 0.024
    K_true = np.array([[1200.0, 0, 640.0], [0, 1200.0, 360.0], [0, 0, 1]])
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square

    rng = np.random.default_rng(0)
    obj_pts, img_pts = [], []
    for _ in range(15):
        rvec = rng.normal(0, 0.25, 3)
        tvec = np.array([rng.normal(-0.08, 0.05), rng.normal(-0.05, 0.05),
                         rng.uniform(0.5, 0.9)])
        proj, _ = cv2.projectPoints(grid, rvec, tvec, K_true, np.zeros(5))
        obj_pts.append(grid)
        img_pts.append(proj.astype(np.float32))

    cam = calibrate_from_corner_sets(obj_pts, img_pts, (1280, 720))
    assert cam.fx == pytest.approx(1200.0, rel=0.01)
    assert cam.fy == pytest.approx(1200.0, rel=0.01)
    assert cam.tier == "calibrated"


def test_calibrate_raises_value_error_on_malformed_input():
    bad_obj_pts = [np.zeros((6, 3), np.float32)]   # too few points, wrong shape
    bad_img_pts = [np.zeros((3, 1, 2), np.float32)]  # mismatched count
    with pytest.raises(ValueError):
        calibrate_from_corner_sets(bad_obj_pts, bad_img_pts, (640, 480))
