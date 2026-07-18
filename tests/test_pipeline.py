import cv2
import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline
from velocv.tracking.base import FakeTracker
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


@pytest.fixture
def synthetic_case(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    v0 = np.array([2.0, -3.5, 0.5])
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]), v0, times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)
    return cam, fps, clip, masks, v0, tmp_path


def test_auto_mode_picks_flight_and_recovers_speed(synthetic_case):
    cam, fps, clip, masks, v0, tmp = synthetic_case
    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="auto", outdir=tmp / "out",
                       tracker=FakeTracker(masks))
    assert res.metrics["mode"] == "flight"
    assert res.metrics["launch_speed_ms"] == pytest.approx(
        np.linalg.norm(v0), rel=0.05)
    assert res.metrics["fitted_g_ms2"] == pytest.approx(9.81, rel=0.1)
    assert res.annotated_video.exists()
    assert (res.outdir / "metrics.json").exists()


def test_pipeline_rejects_trailing_size_glitch(synthetic_case):
    # Reproduces the real bug found during validation: SAM2's mask abruptly
    # undersizes on the last trackable frame, which general mode's
    # back-projection turns into a physically-impossible speed spike (a
    # confirmed real clip hit 28.7 m/s for a fall that tops out ~5.4 m/s).
    # Simulated here by eroding the final mask far past any real single-frame
    # size change, without touching the (real) tracker/measurement code.
    cam, fps, clip, masks, v0, tmp = synthetic_case
    glitched = list(masks)
    last = glitched[-1].astype(np.uint8)
    eroded = cv2.erode(last, np.ones((19, 19), np.uint8), iterations=1)
    assert eroded.any(), "test setup: eroded mask must not vanish entirely"
    glitched[-1] = eroded.astype(bool)

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="general", outdir=tmp / "out_glitch",
                       tracker=FakeTracker(glitched))

    assert any("implausible abrupt size" in w for w in res.metrics["warnings"])
    # True speed here peaks ~5 m/s; without the fix this same glitched mask
    # measurably inflates it to ~19 m/s (verified by disabling the filter).
    assert res.metrics["speed_max_ms"] < 10.0


def test_general_mode_without_size_is_pixel_only(synthetic_case):
    cam, fps, clip, masks, v0, tmp = synthetic_case
    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=None, mode="general", outdir=tmp / "out2",
                       tracker=FakeTracker(masks))
    assert res.kinematics is None
    assert any("scale" in w for w in res.metrics["warnings"])
    assert res.annotated_video.exists()


def test_flight_mode_falls_back_to_general_when_no_segment_found(tmp_path):
    # Constant-velocity (non-accelerating) motion never matches the
    # gravity-fixed model find_flight_segments looks for, so mode="flight"
    # must fall back to general mode WITH a warning instead of crashing or
    # silently returning nothing.
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n = 60.0, 40
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.5, 0.1, 2.5]), np.array([1.2, 0.0, 0.0]),
                                times, g_vec=(0.0, 0.0, 0.0))
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.15, fps)

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.15, mode="flight", outdir=tmp_path / "out",
                       tracker=FakeTracker(masks))
    assert res.metrics["mode"] == "general"
    assert any("no ballistic segment found" in w for w in res.metrics["warnings"])
    assert res.kinematics is not None


@pytest.mark.parametrize("n_frames", [10, 11])
def test_flight_mode_warns_in_narrow_good_frame_gap(tmp_path, n_frames):
    # The sparse-tracking guard forces pixel-only output below 10 good
    # frames, and the flight-segment search only runs at >= 12 good frames.
    # That leaves a gap at exactly 10-11 good frames where mode="flight"
    # must still emit the "no ballistic segment found" fallback warning
    # instead of silently falling through to general mode.
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps = 120.0
    times = np.arange(n_frames) / fps
    v0 = np.array([2.0, -3.5, 0.5])
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]), v0, times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="flight", outdir=tmp_path / "out",
                       tracker=FakeTracker(masks))
    assert res.metrics["mode"] == "general"
    assert any("no ballistic segment found" in w for w in res.metrics["warnings"])
    assert res.kinematics is not None


def test_camera_motion_forces_pixel_only_output(tmp_path):
    # A panning background must refuse real-world units even though the
    # object itself is tracked fine every frame.
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n, w, h = 30.0, 20, 960, 540
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.uint8), (5, 5), 0)
    masks = []
    for i in range(n):
        frame = cv2.cvtColor(np.roll(base, 6 * i, axis=1), cv2.COLOR_GRAY2BGR)
        cv2.circle(frame, (480, 270), 20, (0, 0, 255), -1)
        writer.write(frame)
        m = np.zeros((h, w), bool)
        m[250:290, 460:500] = True
        masks.append(m)
    writer.release()

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.2, mode="auto", outdir=tmp_path / "out",
                       tracker=FakeTracker(masks))
    assert res.kinematics is None
    assert any("camera motion detected" in w for w in res.metrics["warnings"])
    assert res.annotated_video.exists()


def test_sparse_tracking_short_circuits_to_pixel_only(synthetic_case):
    # Fewer than 10 usable frames must not reach the segment-search /
    # general-kinematics code (which assumes plenty of frames) -- it should
    # short-circuit to a pixel-only render with a warning instead of raising.
    cam, fps, clip, masks, v0, tmp = synthetic_case
    sparse_masks = [m if i < 5 else np.zeros_like(m) for i, m in enumerate(masks)]
    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="auto", outdir=tmp / "out3",
                       tracker=FakeTracker(sparse_masks))
    assert res.kinematics is None
    assert res.metrics["mode"] == "none"
    assert any("tracking too sparse" in w for w in res.metrics["warnings"])
    assert res.annotated_video.exists()


def test_small_object_warning_when_far_from_camera(tmp_path):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n = 120.0, 40
    times = np.arange(n) / fps
    # far Z keeps the apparent diameter under MIN_SIZE_PX for the whole clip
    traj = ballistic_trajectory(np.array([-0.3, 0.1, 30.0]), np.array([1.0, -1.0, 0.2]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="general", outdir=tmp_path / "out",
                       tracker=FakeTracker(masks))
    assert any("object small in frame" in w for w in res.metrics["warnings"])
    assert res.kinematics is not None


def test_estimated_tier_warning(tmp_path):
    cam = CameraModel.estimated(width=960, height=540)
    fps, n = 120.0, 40
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.3, 0.1, 3.0]), np.array([1.0, -1.0, 0.2]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=0.22, mode="general", outdir=tmp_path / "out",
                       tracker=FakeTracker(masks))
    assert any("estimated intrinsics" in w for w in res.metrics["warnings"])
