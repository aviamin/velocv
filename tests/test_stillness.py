import cv2
import numpy as np
from velocv.core.stillness import camera_moving


def _textured_frame(shift=0):
    rng = np.random.default_rng(0)  # same texture every call
    base = (rng.uniform(0, 255, (480, 640)).astype(np.uint8))
    base = cv2.GaussianBlur(base, (5, 5), 0)
    frame = np.roll(base, shift, axis=1)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_static_camera_not_moving():
    frames = [_textured_frame(0) for _ in range(20)]
    masks = [np.zeros((480, 640), bool) for _ in range(20)]
    assert camera_moving(frames, masks) is False


def test_panning_camera_detected():
    frames = [_textured_frame(shift=4 * i) for i in range(20)]
    masks = [np.zeros((480, 640), bool) for _ in range(20)]
    assert camera_moving(frames, masks) is True


def test_featureless_frames_cannot_tell_returns_false():
    # Flat, textureless frames yield no Shi-Tomasi corners at all: the
    # "cannot tell" branch must not be mistaken for "camera confirmed still".
    frames = [np.full((480, 640, 3), 40, np.uint8) for _ in range(20)]
    masks = [np.zeros((480, 640), bool) for _ in range(20)]
    assert camera_moving(frames, masks) is False


def test_mask_covering_whole_frame_yields_no_background_points():
    # Object mask covers the entire frame, so goodFeaturesToTrack's
    # background mask (~masks[i]) is all-zero and finds no candidate points.
    frames = [_textured_frame(shift=4 * i) for i in range(20)]
    masks = [np.ones((480, 640), bool) for _ in range(20)]
    assert camera_moving(frames, masks) is False


def test_too_few_frames_for_a_sampled_pair_returns_false():
    # len(frames) - sample_stride <= 0: the sampling loop never runs.
    frames = [_textured_frame(0) for _ in range(3)]
    masks = [np.zeros((480, 640), bool) for _ in range(3)]
    assert camera_moving(frames, masks, sample_stride=5) is False
