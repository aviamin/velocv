import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.core.ballistic import G, FlightFit, fit_flight, implied_fps


def make_cam():
    return CameraModel(fx=1500.0, fy=1500.0, cx=960.0, cy=540.0,
                       width=1920, height=1080)


def make_flight(p0, v0, fps, n, g_vec=(0.0, G, 0.0)):
    t = np.arange(n) / fps
    g = np.asarray(g_vec)
    pos = p0 + v0 * t[:, None] + 0.5 * g * t[:, None] ** 2
    return t, pos


def sizes_for(cam, pos, real_size_m):
    return cam.f * real_size_m / pos[:, 2]


def test_exact_recovery_centroids_only():
    cam = make_cam()
    p0, v0 = np.array([-1.0, 0.5, 4.0]), np.array([3.0, -4.0, 1.0])
    t, pos = make_flight(p0, v0, fps=120.0, n=96)
    fit = fit_flight(t, cam.project(pos), cam)
    assert np.allclose(fit.p0, p0, atol=1e-3)
    assert np.allclose(fit.v0, v0, atol=1e-3)
    assert fit.launch_speed == pytest.approx(np.linalg.norm(v0), rel=1e-3)


def test_noisy_recovery_with_sizes():
    cam, rng = make_cam(), np.random.default_rng(1)
    p0, v0 = np.array([-1.0, 0.2, 3.5]), np.array([2.5, -3.5, 0.8])
    t, pos = make_flight(p0, v0, fps=120.0, n=110)
    uv = cam.project(pos) + rng.normal(0, 0.3, (110, 2))
    d = sizes_for(cam, pos, 0.22) + rng.normal(0, 0.5, 110)
    fit = fit_flight(t, uv, cam, sizes_px=d, real_size_m=0.22)
    assert fit.launch_speed == pytest.approx(np.linalg.norm(v0), rel=0.05)
    assert fit.residual_rms_px < 1.5


def test_g_free_requires_sizes():
    cam = make_cam()
    t, pos = make_flight(np.array([0.0, 0.0, 4.0]), np.array([2.0, -3.0, 0.0]),
                         fps=120.0, n=60)
    with pytest.raises(ValueError):
        fit_flight(t, cam.project(pos), cam, g_free=True)


def test_g_free_recovers_gravity():
    cam, rng = make_cam(), np.random.default_rng(2)
    t, pos = make_flight(np.array([-0.8, 0.3, 3.0]), np.array([2.0, -4.0, 0.5]),
                         fps=120.0, n=100)
    uv = cam.project(pos) + rng.normal(0, 0.3, (100, 2))
    d = sizes_for(cam, pos, 0.22) + rng.normal(0, 0.5, 100)
    fit = fit_flight(t, uv, cam, sizes_px=d, real_size_m=0.22, g_free=True)
    assert fit.fitted_g == pytest.approx(G, rel=0.05)


def test_fps_error_detected_via_fitted_g():
    # Truth captured at 240 fps, but we assume 30: assumed times are 8x too
    # long, so fitted g comes out ~ G/64 and implied_fps recovers 240.
    cam, rng = make_cam(), np.random.default_rng(3)
    true_fps, assumed_fps, n = 240.0, 30.0, 200
    t_true, pos = make_flight(np.array([-0.5, 0.2, 3.0]),
                              np.array([1.5, -3.0, 0.3]), true_fps, n)
    uv = cam.project(pos) + rng.normal(0, 0.3, (n, 2))
    d = sizes_for(cam, pos, 0.22) + rng.normal(0, 0.5, n)
    t_assumed = np.arange(n) / assumed_fps
    fit = fit_flight(t_assumed, uv, cam, sizes_px=d, real_size_m=0.22, g_free=True)
    assert fit.fitted_g == pytest.approx(G / 64.0, rel=0.25)
    assert implied_fps(fit.fitted_g, assumed_fps) == pytest.approx(240.0, rel=0.1)


def test_gravity_direction_fit_handles_tilted_camera():
    cam, rng = make_cam(), np.random.default_rng(4)
    tilt = np.radians(10.0)
    g_vec = G * np.array([np.sin(tilt), np.cos(tilt), 0.0])
    t, pos = make_flight(np.array([-0.8, 0.3, 3.0]), np.array([2.0, -4.0, 0.4]),
                         120.0, 100, g_vec=g_vec)
    uv = cam.project(pos) + rng.normal(0, 0.3, (100, 2))
    fit = fit_flight(t, uv, cam, fit_g_dir=True)
    cos_err = np.dot(fit.g_vec / np.linalg.norm(fit.g_vec), g_vec / G)
    assert cos_err > np.cos(np.radians(2.0))
    assert fit.launch_speed == pytest.approx(np.linalg.norm([2.0, -4.0, 0.4]), rel=0.05)


from velocv.core.ballistic import find_flight_segments


def _project_flight(cam, p0, v0, fps, n, t_start=0.0):
    t = t_start + np.arange(n) / fps
    tt = (t - t[0])[:, None]
    pos = p0 + v0 * tt + 0.5 * np.array([0.0, G, 0.0]) * tt ** 2
    return t, cam.project(pos)


def test_segments_found_between_hold_and_bounce():
    cam, fps = make_cam(), 120.0
    rng = np.random.default_rng(5)
    # phase 1: held still for 40 frames (static point is NOT ballistic-consistent)
    t_hold = np.arange(40) / fps
    uv_hold = np.tile([[700.0, 400.0]], (40, 1))
    # phase 2: flight for 80 frames
    t_fly, uv_fly = _project_flight(cam, np.array([-1.0, 0.5, 4.0]),
                                    np.array([3.0, -3.5, 0.5]), fps, 80,
                                    t_start=t_hold[-1] + 1 / fps)
    # phase 3: post-bounce arc, velocity discontinuity, 60 frames
    t_b, uv_b = _project_flight(cam, np.array([0.9, 1.2, 4.3]),
                                np.array([2.0, -5.0, 0.4]), fps, 60,
                                t_start=t_fly[-1] + 1 / fps)
    times = np.concatenate([t_hold, t_fly, t_b])
    uv = np.concatenate([uv_hold, uv_fly, uv_b]) + rng.normal(0, 0.3, (180, 2))

    segs = find_flight_segments(times, uv, cam)
    assert len(segs) == 2
    (s1, e1), (s2, e2) = segs
    assert abs(s1 - 40) <= 8 and abs(e1 - 120) <= 8
    assert abs(s2 - 120) <= 8 and abs(e2 - 180) <= 8


def test_no_segments_in_pure_noise():
    cam = make_cam()
    rng = np.random.default_rng(6)
    times = np.arange(60) / 30.0
    uv = rng.uniform(100, 1800, (60, 2))
    assert find_flight_segments(times, uv, cam) == []
