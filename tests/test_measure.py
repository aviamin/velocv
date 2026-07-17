import cv2
import numpy as np
import pytest
from velocv.core.measure import Observation, measure_mask, MIN_SIZE_PX


def disk_mask(h, w, cx, cy, r):
    mask = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = True
    return mask


def test_disk_centroid_and_diameter():
    mask = disk_mask(480, 640, cx=300.0, cy=200.0, r=40)
    obs = measure_mask(mask, frame_idx=7, dim="diameter")
    assert obs.ok and obs.frame_idx == 7
    assert obs.centroid[0] == pytest.approx(300.0, abs=1.0)
    assert obs.centroid[1] == pytest.approx(200.0, abs=1.0)
    assert obs.size_px == pytest.approx(80.0, rel=0.05)
    assert obs.flags == []


def test_blur_elongated_disk_uses_minor_axis():
    # simulate motion smear: ellipse 120 wide x 80 tall; true diameter 80
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.ellipse(mask, (300, 200), (60, 40), 0, 0, 360, 1, -1)
    obs = measure_mask(mask.astype(bool), 0, dim="diameter")
    assert obs.size_px == pytest.approx(80.0, rel=0.05)


def test_height_dimension():
    mask = np.zeros((480, 640), dtype=bool)
    mask[100:300, 310:330] = True  # 200 px tall
    obs = measure_mask(mask, 0, dim="height")
    assert obs.size_px == pytest.approx(200.0, abs=2.0)


def test_lost_mask():
    obs = measure_mask(np.zeros((480, 640), dtype=bool), 3)
    assert not obs.ok and obs.flags == ["lost"]
    assert obs.centroid is None and obs.size_px is None


def test_small_flag():
    mask = disk_mask(480, 640, 300, 200, r=int(MIN_SIZE_PX / 2) - 4)
    obs = measure_mask(mask, 0, dim="diameter")
    assert obs.ok and "small" in obs.flags


def test_edge_flag():
    mask = disk_mask(480, 640, cx=5, cy=200, r=40)  # spills off left border
    obs = measure_mask(mask, 0, dim="diameter")
    assert "edge" in obs.flags
