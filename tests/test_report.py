import json
import numpy as np
from velocv.core.ballistic import FlightFit
from velocv.core.smoothing import Kinematics
from velocv.report import write_report


def test_report_writes_json_and_plots(tmp_path):
    n = 50
    t = np.arange(n) / 60.0
    kin = Kinematics(t=t, pos=np.random.rand(n, 3), vel=np.random.rand(n, 3),
                     acc=np.random.rand(n, 3), speed=np.full(n, 3.0),
                     frame_idx=np.arange(n), mode="general")
    meta = {"mode": "general", "tier": "estimated", "capture_fps": 60.0,
            "warnings": ["w1"], "dim_type": "diameter", "size_m": 0.22}
    metrics = write_report(tmp_path, kin, None, meta)

    assert (tmp_path / "metrics.json").exists()
    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert loaded == metrics
    assert metrics["speed_mean_ms"] == 3.0
    assert metrics["speed_mean_kmh"] == 10.8
    assert metrics["n_frames_used"] == 50
    for name in ("position.png", "velocity.png", "acceleration.png"):
        assert (tmp_path / name).exists()


def _base_meta():
    return {"mode": "general", "tier": "estimated", "capture_fps": 60.0,
            "warnings": [], "dim_type": "diameter", "size_m": 0.22}


def _make_flight(fitted_g):
    n = 10
    times = np.arange(n) / 60.0
    return FlightFit(p0=np.array([0.0, 0.0, 3.0]),
                     v0=np.array([1.0, -2.0, 0.0]),
                     g_vec=np.array([0.0, 9.81, 0.0]),
                     times=times,
                     residual_rms_px=0.42,
                     fitted_g=fitted_g)


def test_report_with_no_kinematics_or_flight(tmp_path):
    meta = _base_meta()
    metrics = write_report(tmp_path, None, None, meta)

    assert metrics["n_frames_used"] == 0
    for name in ("position.png", "velocity.png", "acceleration.png", "residuals.png"):
        assert not (tmp_path / name).exists()

    assert (tmp_path / "metrics.json").exists()
    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert loaded == metrics


def test_report_flight_with_fitted_g_includes_g_keys(tmp_path):
    meta = _base_meta()
    flight = _make_flight(fitted_g=9.5)
    metrics = write_report(tmp_path, None, flight, meta)

    for key in ("fitted_g_ms2", "fitted_g_error_pct", "implied_fps"):
        assert key in metrics
        assert isinstance(metrics[key], float)

    loaded = json.loads((tmp_path / "metrics.json").read_text())
    for key in ("fitted_g_ms2", "fitted_g_error_pct", "implied_fps"):
        assert key in loaded


def test_report_flight_without_fitted_g_omits_g_keys(tmp_path):
    meta = _base_meta()
    flight = _make_flight(fitted_g=None)
    metrics = write_report(tmp_path, None, flight, meta)

    for key in ("fitted_g_ms2", "fitted_g_error_pct", "implied_fps"):
        assert key not in metrics

    loaded = json.loads((tmp_path / "metrics.json").read_text())
    for key in ("fitted_g_ms2", "fitted_g_error_pct", "implied_fps"):
        assert key not in loaded
