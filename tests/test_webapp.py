import cv2
import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.ui.webapp import (MAX_FRAMES, box_from_annotation, detect_category,
                              ensure_browser_playable, extract_frame,
                              format_summary, preview_mask, process)
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_process_returns_video_and_metrics(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 60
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


def test_process_uses_calibrated_camera_when_provided(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 60
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    camera_yaml = tmp_path / "camera.yaml"
    cam.to_yaml(camera_yaml)

    video_path, metrics = process(str(clip), 10, 10, 60, 60, 0, 120.0,
                                  "diameter", 0.22, tracker=FakeTracker(masks),
                                  camera_yaml=str(camera_yaml))
    assert metrics["tier"] == "calibrated"


def test_process_rejects_camera_resolution_mismatch(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 60
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    # camera.yaml calibrated at a different resolution than this clip.
    mismatched = CameraModel(fx=1200.0, fy=1200.0, cx=640.0, cy=360.0,
                             width=1280, height=720)
    camera_yaml = tmp_path / "camera.yaml"
    mismatched.to_yaml(camera_yaml)

    with pytest.raises(ValueError, match="960x540.*1280x720|1280x720.*960x540"):
        process(str(clip), 10, 10, 60, 60, 0, 120.0, "diameter", 0.22,
                tracker=FakeTracker(masks), camera_yaml=str(camera_yaml))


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


def test_ensure_browser_playable_produces_readable_h264(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 10
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    out_path = ensure_browser_playable(str(clip))

    cap_in, cap_out = cv2.VideoCapture(str(clip)), cv2.VideoCapture(out_path)
    assert cap_out.get(cv2.CAP_PROP_FRAME_COUNT) == cap_in.get(cv2.CAP_PROP_FRAME_COUNT)
    ok, out_frame = cap_out.read()
    assert ok and out_frame is not None
    cap_in.release(), cap_out.release()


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


def test_detect_category_known_object_returns_defaults(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 5
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    annotation = {"boxes": [{"xmin": 10, "ymin": 10, "xmax": 100, "ymax": 100}]}
    cat = detect_category(str(clip), annotation, 0,
                          predict_fn=lambda crop: ("sports ball", 0.9))
    assert cat.name == "sports ball"
    assert cat.dim_type == "diameter"
    assert cat.default_size_m == 0.22
    assert cat.confidence == 0.9


def test_detect_category_unknown_object_has_no_default(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 5
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    annotation = {"boxes": [{"xmin": 10, "ymin": 10, "xmax": 100, "ymax": 100}]}
    cat = detect_category(str(clip), annotation, 0,
                          predict_fn=lambda crop: ("frisbee", 0.7))
    assert cat.name == "frisbee" and cat.default_size_m is None


def test_preview_mask_draws_contour_over_the_frame(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 5
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    annotation = {"boxes": [{"xmin": 10, "ymin": 10, "xmax": 100, "ymax": 100}]}
    overlay = preview_mask(str(clip), annotation, 0,
                          tracker=FakeTracker([masks[0]]))

    frame = extract_frame(str(clip), 0)
    assert overlay.shape == frame.shape
    assert not np.array_equal(overlay, frame)  # contour was actually drawn


def test_preview_mask_rejects_empty_mask(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0,
                      width=640, height=480)
    fps, n = 30.0, 5
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([0.0, 0.0, 3.0]),
                                np.array([0.0, 0.0, 0.0]), times)
    clip = tmp_path / "clip.mp4"
    render_ball_clip(clip, cam, traj, 0.22, fps)

    annotation = {"boxes": [{"xmin": 10, "ymin": 10, "xmax": 100, "ymax": 100}]}
    empty_mask = np.zeros((480, 640), dtype=bool)
    with pytest.raises(ValueError, match="didn't find anything"):
        preview_mask(str(clip), annotation, 0, tracker=FakeTracker([empty_mask]))


def test_format_summary_general_mode():
    metrics = {"mode": "general", "tier": "estimated", "capture_fps": 30,
              "n_frames_used": 33, "speed_mean_ms": 3.7684,
              "speed_max_ms": 9.3561, "speed_mean_kmh": 13.5662,
              "warnings": ["estimated intrinsics: accuracy reduced"]}
    summary = format_summary(metrics)
    assert "general mode" in summary
    assert "3.77 m/s" in summary
    assert "9.36 m/s" in summary
    assert "estimated intrinsics: accuracy reduced" in summary


def test_format_summary_flight_mode_includes_gravity_fit():
    metrics = {"mode": "flight", "tier": "calibrated", "capture_fps": 240,
              "n_frames_used": 40, "launch_speed_ms": 5.2,
              "launch_angle_deg": 68.3, "fitted_g_ms2": 8.95,
              "fitted_g_error_pct": 8.72, "warnings": []}
    summary = format_summary(metrics)
    assert "flight mode" in summary
    assert "5.20 m/s" in summary
    assert "68.3" in summary
    assert "8.95 m/s" in summary
    assert "8.7%" in summary
    assert "Warnings" not in summary
