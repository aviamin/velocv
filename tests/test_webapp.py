import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.ui.webapp import (MAX_FRAMES, box_from_annotation, extract_frame,
                              process)
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_process_returns_video_and_metrics(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    video_path, metrics = process(str(clip), 10, 10, 60, 60, 0, 120.0,
                                  "diameter", 0.22, tracker=FakeTracker(masks))
    assert video_path.endswith(".mp4")
    assert metrics["tier"] == "estimated"
    assert "speed_mean_ms" in metrics


def test_process_rejects_long_clips(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    times = np.arange(MAX_FRAMES + 20) / 120.0
    traj = ballistic_trajectory(np.array([0.0, 0.0, 5.0]),
                                np.array([0.5, -1.0, 0.0]), times)
    clip = tmp_path / "long.mp4"
    render_ball_clip(clip, cam, traj, 0.22, 120.0)
    with pytest.raises(ValueError, match="too long"):
        process(str(clip), 0, 0, 10, 10, 0, 120.0, "diameter", 0.22,
                tracker=FakeTracker([]))


def test_extract_frame_returns_rgb_array_of_video_size(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 10
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    frame = extract_frame(str(clip), 0)
    assert frame.shape == (480, 640, 3)


def test_extract_frame_invalid_index_raises(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 5
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    with pytest.raises(ValueError, match="could not read frame"):
        extract_frame(str(clip), 999)


def test_box_from_annotation_converts_xyxy_to_xywh():
    annotation = {"boxes": [{"xmin": 10, "ymin": 20, "xmax": 70, "ymax": 90}]}
    assert box_from_annotation(annotation) == (10, 20, 60, 70)


def test_box_from_annotation_rejects_missing_box():
    with pytest.raises(ValueError, match="draw a box"):
        box_from_annotation({"boxes": []})
    with pytest.raises(ValueError, match="draw a box"):
        box_from_annotation(None)
