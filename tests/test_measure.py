import cv2
import numpy as np
import pytest
from velocv.core.measure import (Observation, measure_mask,
                                 reject_size_outliers, MIN_SIZE_PX)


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


def _obs(sizes):
    return [Observation(i, (0.0, 0.0), s, True) for i, s in enumerate(sizes)]


def test_reject_size_outliers_catches_trailing_collapse():
    # Mirrors the real SAM2 artifact: steady size, then the mask undersizes
    # abruptly on the very last trackable frame.
    obs = _obs([180.0, 178.0, 181.0, 179.0, 180.0, 95.0])
    result = reject_size_outliers(obs)
    assert [o.ok for o in result] == [True, True, True, True, True, False]
    assert "size_glitch" in result[-1].flags


def test_reject_size_outliers_catches_mid_sequence_collapse():
    # Mirrors arc_toss: a 2-frame collapse mid-sequence, not just at the end.
    obs = _obs([194.0, 194.0, 194.0, 124.0, 48.0])
    result = reject_size_outliers(obs)
    assert [o.ok for o in result] == [True, True, True, False, False]


def test_reject_size_outliers_allows_gradual_change():
    # Object legitimately approaching the camera: ~5%/frame, well under the
    # 30% single-frame threshold -- must NOT be flagged.
    obs = _obs([100.0, 105.0, 110.0, 115.0, 120.0, 125.0])
    result = reject_size_outliers(obs)
    assert all(o.ok for o in result)


def test_reject_size_outliers_needs_baseline_before_judging():
    # Too little history (< 3 prior good frames) to judge -- never flag the
    # first few frames even if they look inconsistent with each other.
    obs = _obs([50.0, 200.0])
    result = reject_size_outliers(obs)
    assert all(o.ok for o in result)


def test_reject_size_outliers_skips_already_lost_frames():
    obs = _obs([180.0, 178.0, 181.0])
    obs.insert(2, Observation(99, None, None, False, ["lost"]))
    result = reject_size_outliers(obs)
    assert result[2].ok is False and result[2].flags == ["lost"]
    assert all(o.ok for i, o in enumerate(result) if i != 2)
