import cv2
import numpy as np
from velocv.core.camera import CameraModel
from velocv.core.smoothing import Kinematics
from velocv.renderer import render_video
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_render_produces_annotated_video(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(20) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 3.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "in.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    n = len(masks)
    kin = Kinematics(t=times, pos=traj, vel=np.gradient(traj, times, axis=0),
                     acc=np.zeros((n, 3)), speed=np.full(n, 2.0),
                     frame_idx=np.arange(n), mode="flight")
    out = tmp_path / "out.mp4"
    render_video(clip, masks, kin, out, tier_label="calibrated",
                 warnings=["example warning"])

    assert out.exists()
    cap_in, cap_out = cv2.VideoCapture(str(clip)), cv2.VideoCapture(str(out))
    assert cap_out.get(cv2.CAP_PROP_FRAME_COUNT) == cap_in.get(cv2.CAP_PROP_FRAME_COUNT)
    ok_i, fi = cap_in.read()
    ok_o, fo = cap_out.read()
    assert ok_i and ok_o and np.abs(fi.astype(int) - fo.astype(int)).sum() > 0
    cap_in.release(), cap_out.release()


def test_render_with_kinematics_none_is_pixel_only(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(20) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 3.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "in.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    out = tmp_path / "out.mp4"
    render_video(clip, masks, None, out, tier_label="none", warnings=[])

    assert out.exists()
    cap_in, cap_out = cv2.VideoCapture(str(clip)), cv2.VideoCapture(str(out))
    assert cap_out.get(cv2.CAP_PROP_FRAME_COUNT) == cap_in.get(cv2.CAP_PROP_FRAME_COUNT)
    cap_in.release(), cap_out.release()


def test_render_shows_placeholder_for_frames_without_kinematics(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(20) / 60.0
    traj = ballistic_trajectory(np.array([-0.3, 0.0, 3.0]),
                                np.array([1.0, -1.5, 0.0]), times)
    clip = tmp_path / "in.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, 60.0)

    # Kinematics only covers frames 5..14 (inclusive) of the 20-frame clip.
    covered_idx = np.arange(5, 15)
    n = len(covered_idx)
    kin = Kinematics(t=times[covered_idx], pos=traj[covered_idx],
                     vel=np.gradient(traj[covered_idx], times[covered_idx], axis=0),
                     acc=np.zeros((n, 3)), speed=np.full(n, 2.0),
                     frame_idx=covered_idx, mode="flight")
    out = tmp_path / "out.mp4"
    render_video(clip, masks, kin, out, tier_label="calibrated", warnings=[])

    assert out.exists()
    cap_out = cv2.VideoCapture(str(out))
    assert cap_out.get(cv2.CAP_PROP_FRAME_COUNT) == len(masks)

    frames = {}
    idx = 0
    while True:
        ok, frame = cap_out.read()
        if not ok:
            break
        if idx in (2, 8):
            frames[idx] = frame
        idx += 1
    cap_out.release()

    assert 2 in frames and 8 in frames
    # Frame 2 (outside kinematics coverage, draws "--" placeholders) must
    # differ from frame 8 (inside coverage, draws real numbers) in the
    # top-left info-panel region where the text is rendered.
    panel_2 = frames[2][:80, :300]
    panel_8 = frames[8][:80, :300]
    assert not np.array_equal(panel_2, panel_8)
