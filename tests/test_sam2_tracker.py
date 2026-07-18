import numpy as np
import pytest

pytest.importorskip("transformers")


@pytest.mark.slow
def test_sam2_tracks_synthetic_ball(tmp_path):
    import cv2
    from velocv.core.camera import CameraModel
    from velocv.tracking.sam2_tracker import Sam2Tracker
    from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip

    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(12) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 2.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "ball.mp4"
    true_masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    ys, xs = np.where(true_masks[0])
    box = (int(xs.min()), int(ys.min()),
           int(xs.max() - xs.min()), int(ys.max() - ys.min()))
    masks = Sam2Tracker().track(frames, box, prompt_frame_idx=0)

    assert len(masks) == len(frames)
    ious = []
    for m, t in zip(masks, true_masks):
        inter, union = (m & t).sum(), (m | t).sum()
        ious.append(inter / union if union else 0.0)
    assert np.mean(ious) > 0.6


@pytest.mark.slow
def test_sam2_tracks_from_nonzero_prompt_frame(tmp_path):
    """prompt_frame_idx != 0 must still yield one mask per frame, including
    frames BEFORE the prompt (covered by the backward propagation pass)."""
    import cv2
    from velocv.core.camera import CameraModel
    from velocv.tracking.sam2_tracker import Sam2Tracker
    from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip

    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(12) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 2.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "ball.mp4"
    true_masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    prompt_idx = 6
    ys, xs = np.where(true_masks[prompt_idx])
    box = (int(xs.min()), int(ys.min()),
           int(xs.max() - xs.min()), int(ys.max() - ys.min()))
    masks = Sam2Tracker().track(frames, box, prompt_frame_idx=prompt_idx)

    assert len(masks) == len(frames)
    ious = []
    for m, t in zip(masks, true_masks):
        inter, union = (m & t).sum(), (m | t).sum()
        ious.append(inter / union if union else 0.0)
    # Frames before the prompt (covered only by the reverse pass) count too.
    before_ious = ious[:prompt_idx]
    assert len(before_ious) == prompt_idx
    assert np.mean(ious) > 0.6


@pytest.mark.slow
def test_sam2_on_frame_callback_reaches_completion(tmp_path):
    """on_frame must fire at least once per frame across the forward and
    backward propagation passes and finish at (n, n) -- this is the only
    signal a caller (e.g. the web demo) has for showing tracking progress
    instead of an indefinite spinner during SAM2's ~2s/frame CPU inference.

    Not asserting an exact call count: the reverse pass re-yields the
    conditioning (prompt) frame before continuing backward, so `on_frame`
    fires one extra time at an unchanged `done` value -- that's an internal
    detail of transformers' `propagate_in_video_iterator`, not a contract
    this wrapper should pin down."""
    import cv2
    from velocv.core.camera import CameraModel
    from velocv.tracking.sam2_tracker import Sam2Tracker
    from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip

    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(12) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 2.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "ball.mp4"
    true_masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    prompt_idx = 6
    ys, xs = np.where(true_masks[prompt_idx])
    box = (int(xs.min()), int(ys.min()),
           int(xs.max() - xs.min()), int(ys.max() - ys.min()))

    calls = []
    Sam2Tracker().track(frames, box, prompt_frame_idx=prompt_idx,
                        on_frame=lambda done, total: calls.append((done, total)))

    assert len(calls) >= len(frames)
    assert calls[-1] == (len(frames), len(frames))
    assert all(total == len(frames) for _, total in calls)
    assert all(0 <= done <= len(frames) for done, _ in calls)
    # Non-decreasing: progress never goes backward frame-to-frame.
    assert all(a <= b for a, b in zip((d for d, _ in calls), (d for d, _ in calls[1:])))
