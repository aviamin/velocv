import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.core.measure import Observation
from velocv.core.smoothing import Kinematics, general_kinematics, pick_window


def make_cam():
    return CameraModel(fx=1500.0, fy=1500.0, cx=960.0, cy=540.0,
                       width=1920, height=1080)


def synth_obs(cam, traj3d, real_size_m, fps, seed=0):
    """Project a 3D trajectory into noisy Observations."""
    rng = np.random.default_rng(seed)
    uv = cam.project(traj3d)
    obs = []
    for i, ((u, v), Z) in enumerate(zip(uv, traj3d[:, 2])):
        d = cam.f * real_size_m / Z + rng.normal(0, 0.5)
        obs.append(Observation(i, (u + rng.normal(0, 0.3), v + rng.normal(0, 0.3)),
                               d, True, []))
    return obs


def test_pick_window_odd_and_bounded():
    assert pick_window(1000, 240.0) % 2 == 1
    assert 7 <= pick_window(1000, 240.0) <= 31
    assert pick_window(12, 30.0) <= 11  # never exceeds sample count (odd)


def test_constant_velocity_recovered():
    cam, fps, n = make_cam(), 60.0, 120
    t = np.arange(n) / fps
    # lateral motion at 2 m/s, fixed depth 5 m
    traj = np.stack([-1.0 + 2.0 * t, 0.2 * np.ones(n), 5.0 * np.ones(n)], axis=1)
    kin = general_kinematics(synth_obs(cam, traj, 0.22, fps), cam, 0.22, fps)
    mid = slice(20, -20)  # judge away from window edges
    assert np.median(kin.speed[mid]) == pytest.approx(2.0, rel=0.05)
    assert np.median(np.abs(kin.acc[mid, 0])) < 0.5


def test_approach_depth_velocity_recovered():
    cam, fps, n = make_cam(), 60.0, 180
    t = np.arange(n) / fps
    # straight toward camera: Z from 8 m to 5 m at -1 m/s, big object (0.5 m)
    traj = np.stack([0.3 * np.ones(n), 0.1 * np.ones(n), 8.0 - 1.0 * t], axis=1)
    kin = general_kinematics(synth_obs(cam, traj, 0.5, fps), cam, 0.5, fps)
    mid = slice(30, -30)
    assert np.median(kin.vel[mid, 2]) == pytest.approx(-1.0, rel=0.15)


def test_constant_acceleration_recovered():
    cam, fps, n = make_cam(), 120.0, 240
    t = np.arange(n) / fps
    # falling: Y accelerates at 9.81, fixed depth 4 m
    traj = np.stack([np.zeros(n), -0.5 + 0.5 * 9.81 * t ** 2, 4.0 * np.ones(n)], axis=1)
    kin = general_kinematics(synth_obs(cam, traj, 0.22, fps), cam, 0.22, fps)
    mid = slice(40, -40)
    assert np.median(kin.acc[mid, 1]) == pytest.approx(9.81, rel=0.15)


def test_too_few_frames_raises():
    cam = make_cam()
    obs = [Observation(i, (960.0, 540.0), 40.0, True, []) for i in range(5)]
    with pytest.raises(ValueError):
        general_kinematics(obs, cam, 0.22, 30.0)
