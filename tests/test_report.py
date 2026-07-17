import json
import numpy as np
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
