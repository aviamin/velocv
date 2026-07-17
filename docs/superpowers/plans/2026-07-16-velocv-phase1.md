# VeloCV Phase 1 (+ Web Demo) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Object-agnostic monocular 3D speed/acceleration tracker: select an object in a video, track it with SAM2, reconstruct its real-world 3D trajectory, overlay live speed/acceleration, and validate against physics (fitted g vs 9.81 m/s²).

**Architecture:** `velocv/core/` holds all math (camera model, mask measurement, ballistic fitting, smoothing) with no ML-model or UI dependencies; `velocv/tracking/` hides SAM2 and YOLO behind small interfaces; `velocv/ui/` holds thin CLI and Gradio callers of one shared `run_pipeline()`; `velocv/validate/` holds the synthetic generator and physics-validation harness. Two kinematics modes: flight (6–8-parameter ballistic least-squares fit against 2D observations) and general (per-frame back-projection + Savitzky-Golay), selected by `--mode auto` via residual-thresholded flight-segment search.

**Tech Stack:** Python 3.11+, NumPy/SciPy, OpenCV, PyTorch + `transformers` (SAM2 video), Ultralytics (YOLO classification), Matplotlib, Gradio, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-16-velocv-design.md` — read it before starting any task.
- **Git hygiene (non-negotiable):** no "Claude" or "Anthropic" anywhere in commit messages, trailers, or author fields. Plain `git commit -m "..."` only, exactly as written in each task.
- License: MIT. SAM2 weights are Apache-2.0 — compatible.
- `velocv/core/` must import only numpy, scipy, cv2 (geometry utilities), dataclasses, yaml — never torch/transformers/ultralytics/gradio, never any UI or network code.
- All reported numbers must come from actual runs (metrics JSON) — never hand-typed into docs.
- Camera/world coordinate convention everywhere: X right, Y **down** (image v-axis), Z forward from camera; level upright camera ⇒ gravity = (0, +9.81, 0). Time t = frame_index / capture_fps (user-supplied capture fps, never container fps).
- Depth error rule surfaced to users: σ_Z/Z ≈ σ_d/d; warn when apparent size < 25 px.
- No local GPU: everything must run CPU-only; anything heavier goes to Kaggle (not expected in this plan).
- Windows dev machine: paths via `pathlib`, no POSIX-only assumptions in code or tests.

## File Structure

```
VeloCV/
├── LICENSE                      MIT (Task 1)
├── .gitignore                   (Task 1)
├── requirements.txt             runtime deps (Task 1)
├── requirements-dev.txt         pytest etc. (Task 1)
├── velocv/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── camera.py            CameraModel: intrinsics, project/backproject, undistort, tiers, YAML I/O (Task 2)
│   │   ├── measure.py           mask → Observation (centroid, pose-stable size, quality flags) (Task 3)
│   │   ├── smoothing.py         Savitzky-Golay general-mode kinematics (Task 4)
│   │   ├── ballistic.py         flight fit, fitted-g/fps guard, segment search (Tasks 5–6)
│   │   ├── calibration.py       checkerboard calibration + reference-photo size (Task 7)
│   │   └── stillness.py         camera-motion guard via background optical flow (Task 13)
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── base.py              Tracker protocol + FakeTracker (Task 9)
│   │   ├── classify.py          YOLO category → dimension/size defaults (Task 9)
│   │   └── sam2_tracker.py      SAM2 video implementation (Task 10)
│   ├── renderer.py              annotated output video (Task 11)
│   ├── report.py                plots + metrics JSON (Task 12)
│   ├── pipeline.py              run_pipeline() orchestration (Task 13)
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── cli.py               argparse subcommands: run / calibrate / validate (Task 14)
│   │   └── webapp.py            Gradio app (Task 16)
│   └── validate/
│       ├── __init__.py
│       ├── synthetic.py         synthetic ballistic video/mask generator (Task 8)
│       └── physics.py           real-clip validation harness (Task 15)
├── tests/                       one test file per module, mirrors layout
└── docs/superpowers/…           spec + this plan
```

---

### Task 1: Project scaffold

**Files:**
- Create: `LICENSE`, `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `velocv/__init__.py`, `velocv/core/__init__.py`, `velocv/tracking/__init__.py`, `velocv/ui/__init__.py`, `velocv/validate/__init__.py`, `tests/__init__.py`, `pytest.ini`

**Interfaces:**
- Consumes: nothing.
- Produces: importable `velocv` package; `pytest` runs from repo root.

- [ ] **Step 1: Create package skeleton and configs**

`LICENSE`: standard MIT text, copyright line `Copyright (c) 2026 Avi Amin`.

`.gitignore`:
```
__pycache__/
*.py[cod]
.venv/
venv/
results/
*.pt
*.pth
models/
.cache/
*.mp4
!tests/data/*.mp4
.pytest_cache/
```

`requirements.txt`:
```
numpy
scipy
opencv-python
matplotlib
pyyaml
torch
transformers>=4.56
ultralytics
gradio
```

`requirements-dev.txt`:
```
-r requirements.txt
pytest
```

`pytest.ini`:
```ini
[pytest]
testpaths = tests
markers =
    slow: needs model weights / long runtime, deselect with -m "not slow"
```

All five `__init__.py` files: empty except `velocv/__init__.py`:
```python
__version__ = "0.1.0"
```

- [ ] **Step 2: Verify package imports and pytest collects**

Run: `python -c "import velocv; print(velocv.__version__)"` → Expected: `0.1.0`
Run: `pytest` → Expected: `no tests ran` (exit code 5 is fine at this stage)

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "Scaffold velocv package: layout, MIT license, deps, pytest config"
```

---

### Task 2: `core/camera.py` — CameraModel

**Files:**
- Create: `velocv/core/camera.py`
- Test: `tests/test_camera.py`

**Interfaces:**
- Consumes: nothing.
- Produces (used by every later task):
  - `CameraModel(fx, fy, cx, cy, width, height, dist=np.zeros(5), tier="calibrated")` dataclass
  - `CameraModel.estimated(width, height, hfov_deg=68.0) -> CameraModel` (tier `"estimated"`)
  - `.project(pts3d: (N,3)) -> (N,2)` pinhole, no distortion (operates in undistorted space)
  - `.backproject(uv: (N,2), Z: (N,)) -> (N,3)`
  - `.undistort_points(uv: (N,2)) -> (N,2)`
  - `.f` property → `(fx + fy) / 2` (used for size↔depth)
  - `.to_yaml(path)`, `CameraModel.from_yaml(path)`
  - Module constants `TIER_CALIBRATED = "calibrated"`, `TIER_ESTIMATED = "estimated"`, `TIER_NONE = "none"`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_camera.py
import numpy as np
import pytest
from velocv.core.camera import CameraModel, TIER_ESTIMATED


def make_cam():
    return CameraModel(fx=1500.0, fy=1500.0, cx=960.0, cy=540.0,
                       width=1920, height=1080)


def test_project_backproject_roundtrip():
    cam = make_cam()
    pts = np.array([[0.5, -0.2, 3.0], [-1.0, 0.8, 10.0]])
    uv = cam.project(pts)
    back = cam.backproject(uv, pts[:, 2])
    assert np.allclose(back, pts, atol=1e-9)


def test_project_center_ray():
    cam = make_cam()
    uv = cam.project(np.array([[0.0, 0.0, 5.0]]))
    assert np.allclose(uv, [[960.0, 540.0]])


def test_estimated_focal_from_hfov():
    cam = CameraModel.estimated(1920, 1080, hfov_deg=90.0)
    # tan(45°)=1 → fx = width/2
    assert cam.fx == pytest.approx(960.0)
    assert cam.tier == TIER_ESTIMATED
    assert cam.cx == pytest.approx(960.0) and cam.cy == pytest.approx(540.0)


def test_undistort_identity_when_no_distortion():
    cam = make_cam()
    uv = np.array([[100.0, 200.0], [1800.0, 900.0]])
    assert np.allclose(cam.undistort_points(uv), uv)


def test_yaml_roundtrip(tmp_path):
    cam = make_cam()
    p = tmp_path / "camera.yaml"
    cam.to_yaml(p)
    cam2 = CameraModel.from_yaml(p)
    assert cam2.fx == cam.fx and cam2.tier == cam.tier
    assert np.allclose(cam2.dist, cam.dist)
    assert (cam2.width, cam2.height) == (1920, 1080)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_camera.py -v`
Expected: FAIL / collection error — `ModuleNotFoundError: No module named 'velocv.core.camera'`

- [ ] **Step 3: Implement `velocv/core/camera.py`**

```python
"""Pinhole camera model with calibration tiers.

Convention: X right, Y down (image v-axis), Z forward. All projection math
operates in undistorted image space; call undistort_points() on raw pixel
measurements first when the model carries distortion coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

TIER_CALIBRATED = "calibrated"
TIER_ESTIMATED = "estimated"
TIER_NONE = "none"


@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    tier: str = TIER_CALIBRATED

    @classmethod
    def estimated(cls, width: int, height: int, hfov_deg: float = 68.0) -> "CameraModel":
        fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        return cls(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0,
                   width=width, height=height, tier=TIER_ESTIMATED)

    @property
    def f(self) -> float:
        return (self.fx + self.fy) / 2.0

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]])

    def project(self, pts3d: np.ndarray) -> np.ndarray:
        p = np.asarray(pts3d, dtype=float).reshape(-1, 3)
        u = self.fx * p[:, 0] / p[:, 2] + self.cx
        v = self.fy * p[:, 1] / p[:, 2] + self.cy
        return np.stack([u, v], axis=1)

    def backproject(self, uv: np.ndarray, Z: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        Z = np.asarray(Z, dtype=float).reshape(-1)
        X = (uv[:, 0] - self.cx) * Z / self.fx
        Y = (uv[:, 1] - self.cy) * Z / self.fy
        return np.stack([X, Y, Z], axis=1)

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        if not np.asarray(self.dist).any():
            return uv
        pts = uv.reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, np.asarray(self.dist, dtype=float), P=self.K)
        return out.reshape(-1, 2)

    def to_yaml(self, path: str | Path) -> None:
        data = {"fx": float(self.fx), "fy": float(self.fy),
                "cx": float(self.cx), "cy": float(self.cy),
                "width": int(self.width), "height": int(self.height),
                "dist": [float(x) for x in np.asarray(self.dist).ravel()],
                "tier": self.tier}
        Path(path).write_text(yaml.safe_dump(data), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraModel":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(fx=data["fx"], fy=data["fy"], cx=data["cx"], cy=data["cy"],
                   width=data["width"], height=data["height"],
                   dist=np.array(data["dist"], dtype=float), tier=data["tier"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_camera.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/camera.py tests/test_camera.py
git commit -m "Add pinhole CameraModel with calibration tiers and YAML I/O"
```

---

### Task 3: `core/measure.py` — mask measurement

**Files:**
- Create: `velocv/core/measure.py`
- Test: `tests/test_measure.py`

**Interfaces:**
- Consumes: nothing from other tasks (pure cv2/numpy on boolean masks).
- Produces (used by pipeline, smoothing, ballistic):
  - `Observation` dataclass: `frame_idx: int`, `centroid: tuple[float, float] | None`, `size_px: float | None`, `ok: bool`, `flags: list[str]`
  - `measure_mask(mask: np.ndarray[bool, (H,W)], frame_idx: int, dim: str = "diameter") -> Observation` where `dim` ∈ `{"diameter", "height"}`
  - `MIN_SIZE_PX = 25.0` module constant
  - Flags produced: `"lost"` (empty mask), `"small"` (size < MIN_SIZE_PX), `"edge"` (mask touches frame border)
  - Diameter = **minor axis of fitted ellipse** on the largest contour (motion blur elongates along motion, so the minor axis approximates the true diameter); falls back to equivalent-area circle diameter for tiny contours (<5 points).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_measure.py
import cv2
import numpy as np
import pytest
from velocv.core.measure import Observation, measure_mask, MIN_SIZE_PX


def disk_mask(h, w, cx, cy, r):
    mask = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = True
    return mask


def test_disk_centroid_and_diameter():
    mask = disk_mask(480, 640, cx=300.0, cy=200.0, r=40)
    obs = measure_mask(mask, frame_idx=7, dim="diameter")
    assert obs.ok and obs.frame_idx == 7
    assert obs.centroid[0] == pytest.approx(300.0, abs=1.0)
    assert obs.centroid[1] == pytest.approx(200.0, abs=1.0)
    assert obs.size_px == pytest.approx(80.0, rel=0.05)
    assert obs.flags == []


def test_blur_elongated_disk_uses_minor_axis():
    # simulate motion smear: ellipse 120 wide x 80 tall; true diameter 80
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.ellipse(mask, (300, 200), (60, 40), 0, 0, 360, 1, -1)
    obs = measure_mask(mask.astype(bool), 0, dim="diameter")
    assert obs.size_px == pytest.approx(80.0, rel=0.05)


def test_height_dimension():
    mask = np.zeros((480, 640), dtype=bool)
    mask[100:300, 310:330] = True  # 200 px tall
    obs = measure_mask(mask, 0, dim="height")
    assert obs.size_px == pytest.approx(200.0, abs=2.0)


def test_lost_mask():
    obs = measure_mask(np.zeros((480, 640), dtype=bool), 3)
    assert not obs.ok and obs.flags == ["lost"]
    assert obs.centroid is None and obs.size_px is None


def test_small_flag():
    mask = disk_mask(480, 640, 300, 200, r=int(MIN_SIZE_PX / 2) - 4)
    obs = measure_mask(mask, 0, dim="diameter")
    assert obs.ok and "small" in obs.flags


def test_edge_flag():
    mask = disk_mask(480, 640, cx=5, cy=200, r=40)  # spills off left border
    obs = measure_mask(mask, 0, dim="diameter")
    assert "edge" in obs.flags
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_measure.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.core.measure'`

- [ ] **Step 3: Implement `velocv/core/measure.py`**

```python
"""Per-frame measurement of a tracked object's mask.

Produces the sub-pixel centroid and the pose-stable dimension in pixels,
plus quality flags that downstream fitting uses to exclude bad frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_SIZE_PX = 25.0


@dataclass
class Observation:
    frame_idx: int
    centroid: tuple[float, float] | None
    size_px: float | None
    ok: bool
    flags: list[str] = field(default_factory=list)


def measure_mask(mask: np.ndarray, frame_idx: int, dim: str = "diameter") -> Observation:
    if dim not in ("diameter", "height"):
        raise ValueError(f"dim must be 'diameter' or 'height', got {dim!r}")
    m8 = mask.astype(np.uint8)
    if not m8.any():
        return Observation(frame_idx, None, None, False, ["lost"])

    mom = cv2.moments(m8, binaryImage=True)
    centroid = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"])

    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)

    if dim == "diameter":
        if len(contour) >= 5:
            (_, _), (ax1, ax2), _ = cv2.fitEllipse(contour)
            size = float(min(ax1, ax2))  # minor axis: robust to motion-blur smear
        else:
            size = float(2.0 * np.sqrt(cv2.contourArea(contour) / np.pi))
    else:  # height
        rows = np.where(m8.any(axis=1))[0]
        size = float(rows.max() - rows.min() + 1)

    flags: list[str] = []
    if size < MIN_SIZE_PX:
        flags.append("small")
    h, w = m8.shape
    cols = np.where(m8.any(axis=0))[0]
    rows = np.where(m8.any(axis=1))[0]
    if rows.min() == 0 or cols.min() == 0 or rows.max() == h - 1 or cols.max() == w - 1:
        flags.append("edge")

    return Observation(frame_idx, centroid, size, True, flags)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_measure.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/measure.py tests/test_measure.py
git commit -m "Add mask measurement: sub-pixel centroid, pose-stable size, quality flags"
```

---

### Task 4: `core/smoothing.py` — general-mode kinematics

**Files:**
- Create: `velocv/core/smoothing.py`
- Test: `tests/test_smoothing.py`

**Interfaces:**
- Consumes: `CameraModel` (Task 2), `Observation` (Task 3).
- Produces (used by pipeline/renderer/report):
  - `Kinematics` dataclass: `t: (N,)`, `pos: (N,3)` meters, `vel: (N,3)` m/s, `acc: (N,3)` m/s², `speed: (N,)` m/s, `frame_idx: (N,) int`, `mode: str`
  - `pick_window(n_samples: int, fps: float) -> int` — odd Savitzky-Golay window: about a quarter second of frames, clamped to `[7, 31]` and to `n_samples` (must stay odd and > polyorder 3)
  - `general_kinematics(observations: list[Observation], camera: CameraModel, real_size_m: float, capture_fps: float) -> Kinematics` — uses only `obs.ok` frames; smooths the size signal FIRST, then converts to depth, then back-projects, then SG position/velocity/acceleration per axis. Raises `ValueError` if fewer than 10 usable frames.
  - Note: assumes near-uniform frame spacing among usable frames (SG requirement); frames dropped by quality flags are tolerated because the window is short.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_smoothing.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_smoothing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.core.smoothing'`

- [ ] **Step 3: Implement `velocv/core/smoothing.py`**

```python
"""General-mode kinematics: back-projection + Savitzky-Golay derivatives.

Order of operations matters: the size signal is smoothed BEFORE conversion
to depth (raw per-frame depth is too noisy to differentiate), then each 3D
axis is smoothed independently for velocity and acceleration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from velocv.core.camera import CameraModel
from velocv.core.measure import Observation

POLYORDER = 3
MIN_FRAMES = 10


@dataclass
class Kinematics:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    speed: np.ndarray
    frame_idx: np.ndarray
    mode: str = "general"


def pick_window(n_samples: int, fps: float) -> int:
    w = int(round(fps * 0.25))            # ~quarter second of context
    w = max(7, min(31, w))
    w = min(w, n_samples if n_samples % 2 == 1 else n_samples - 1)
    if w % 2 == 0:
        w -= 1
    return max(w, POLYORDER + 2 if (POLYORDER + 2) % 2 == 1 else POLYORDER + 3)


def general_kinematics(observations: list[Observation], camera: CameraModel,
                       real_size_m: float, capture_fps: float) -> Kinematics:
    good = [o for o in observations if o.ok and o.centroid is not None and o.size_px]
    if len(good) < MIN_FRAMES:
        raise ValueError(f"need >= {MIN_FRAMES} usable frames, got {len(good)}")

    frame_idx = np.array([o.frame_idx for o in good])
    t = frame_idx / capture_fps
    dt = 1.0 / capture_fps
    uv = camera.undistort_points(np.array([o.centroid for o in good]))
    d = np.array([o.size_px for o in good], dtype=float)

    w = pick_window(len(good), capture_fps)
    d_smooth = savgol_filter(d, w, POLYORDER)
    Z = camera.f * real_size_m / d_smooth
    pos_raw = camera.backproject(uv, Z)

    pos = np.empty_like(pos_raw)
    vel = np.empty_like(pos_raw)
    acc = np.empty_like(pos_raw)
    for ax in range(3):
        pos[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER)
        vel[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER, deriv=1, delta=dt)
        acc[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER, deriv=2, delta=dt)

    return Kinematics(t=t, pos=pos, vel=vel, acc=acc,
                      speed=np.linalg.norm(vel, axis=1), frame_idx=frame_idx)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_smoothing.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/smoothing.py tests/test_smoothing.py
git commit -m "Add general-mode kinematics: size-first smoothing, SG derivatives"
```

---
### Task 5: `core/ballistic.py` — flight fit, fitted-g and fps guard

**Files:**
- Create: `velocv/core/ballistic.py`
- Test: `tests/test_ballistic.py`

**Interfaces:**
- Consumes: `CameraModel` (Task 2).
- Produces (used by Task 6, pipeline, report):
  - `G = 9.81` module constant
  - `FlightFit` dataclass: `p0: (3,)`, `v0: (3,)`, `g_vec: (3,)`, `times: (N,)`, `residual_rms_px: float`, `fitted_g: float | None` (set only by `g_free=True` fits), methods `positions(times) -> (M,3)`, `velocities(times) -> (M,3)`, `speeds(times) -> (M,)`, properties `launch_speed: float`, `launch_angle_deg: float` (angle between v0 and the plane perpendicular to g_vec)
  - `fit_flight(times, uv, camera, sizes_px=None, real_size_m=None, fit_g_dir=False, g_free=False) -> FlightFit` — `times: (N,)` seconds, `uv: (N,2)` undistorted pixels. Model P(t) = p0 + v0·t + ½·g_vec·t². Residuals: reprojection (σ=0.5 px) plus, when sizes given, size prediction `camera.f * real_size_m / Z(t)` vs observed (σ=1.0 px). **`g_free=True` without sizes raises `ValueError`** — with centroids only, scaling (p0, v0, g) together leaves projections identical, so |g| is unobservable without the size anchor. Same physics means a wrong capture fps silently rescales centroid-only speeds: the report must always carry the warning "speeds scale linearly with capture fps" for size-free fits.
  - `implied_fps(fitted_g: float, assumed_fps: float) -> float` = `assumed_fps * sqrt(G / fitted_g)` (an fps error of factor k scales fitted g by 1/k²)

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ballistic.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ballistic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.core.ballistic'`

- [ ] **Step 3: Implement `velocv/core/ballistic.py`**

```python
"""Ballistic (free-flight) trajectory fitting against 2D observations.

The 3D path P(t) = p0 + v0*t + 0.5*g*t^2 is fit by least squares so its
pinhole projection matches the observed centroid track (and optionally the
observed apparent-size track). Gravity's known magnitude provides absolute
metric scale for centroid-only fits; freeing |g| therefore REQUIRES size
observations, which anchor scale independently.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from velocv.core.camera import CameraModel

G = 9.81
SIGMA_PX = 0.5   # centroid measurement noise, pixels
SIGMA_D = 1.0    # apparent-size measurement noise, pixels


@dataclass
class FlightFit:
    p0: np.ndarray
    v0: np.ndarray
    g_vec: np.ndarray
    times: np.ndarray
    residual_rms_px: float
    fitted_g: float | None = None

    def positions(self, times: np.ndarray) -> np.ndarray:
        t = np.asarray(times, dtype=float)[:, None]
        return self.p0 + self.v0 * t + 0.5 * self.g_vec * t ** 2

    def velocities(self, times: np.ndarray) -> np.ndarray:
        t = np.asarray(times, dtype=float)[:, None]
        return self.v0 + self.g_vec * t

    def speeds(self, times: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.velocities(times), axis=1)

    @property
    def launch_speed(self) -> float:
        return float(np.linalg.norm(self.v0))

    @property
    def launch_angle_deg(self) -> float:
        g_hat = self.g_vec / np.linalg.norm(self.g_vec)
        v_up = -float(np.dot(self.v0, g_hat))          # component against gravity
        v_horiz = float(np.linalg.norm(self.v0 - np.dot(self.v0, g_hat) * g_hat))
        return float(np.degrees(np.arctan2(v_up, v_horiz)))


def _g_vector(g_mag: float, a: float, b: float) -> np.ndarray:
    d = np.array([a, 1.0, b])
    return g_mag * d / np.linalg.norm(d)


def fit_flight(times: np.ndarray, uv: np.ndarray, camera: CameraModel,
               sizes_px: np.ndarray | None = None,
               real_size_m: float | None = None,
               fit_g_dir: bool = False, g_free: bool = False) -> FlightFit:
    times = np.asarray(times, dtype=float)
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    use_sizes = sizes_px is not None
    if use_sizes and real_size_m is None:
        raise ValueError("sizes_px given but real_size_m missing")
    if g_free and not use_sizes:
        raise ValueError("g_free fit is scale-degenerate without size observations")

    t0 = times - times[0]

    # Initial guess: depth from median size when available, else nominal 3 m.
    if use_sizes:
        Z0 = camera.f * real_size_m / float(np.median(sizes_px))
    else:
        Z0 = 3.0
    p0_guess = camera.backproject(uv[:1], np.array([Z0]))[0]
    j = min(5, len(t0) - 1)
    pj = camera.backproject(uv[j:j + 1], np.array([Z0]))[0]
    v0_guess = (pj - p0_guess) / (t0[j] - t0[0])

    x0 = list(p0_guess) + list(v0_guess)
    if fit_g_dir:
        x0 += [0.0, 0.0]                    # gravity-direction params a, b
    if g_free:
        x0 += [G]                           # gravity magnitude

    def unpack(x):
        p0, v0 = np.array(x[:3]), np.array(x[3:6])
        i = 6
        a = b = 0.0
        if fit_g_dir:
            a, b = x[i], x[i + 1]
            i += 2
        g_mag = x[i] if g_free else G
        return p0, v0, _g_vector(g_mag, a, b), g_mag

    def residuals(x):
        p0, v0, g_vec, _ = unpack(x)
        P = p0 + v0 * t0[:, None] + 0.5 * g_vec * t0[:, None] ** 2
        if np.any(P[:, 2] <= 0.05):        # behind/at camera: hard penalty
            return np.full(2 * len(t0) + (len(t0) if use_sizes else 0), 1e6)
        r = ((camera.project(P) - uv) / SIGMA_PX).ravel()
        if use_sizes:
            d_pred = camera.f * real_size_m / P[:, 2]
            r = np.concatenate([r, (d_pred - sizes_px) / SIGMA_D])
        return r

    sol = least_squares(residuals, x0, method="trf", max_nfev=2000)
    p0, v0, g_vec, g_mag = unpack(sol.x)

    P = p0 + v0 * t0[:, None] + 0.5 * g_vec * t0[:, None] ** 2
    reproj = camera.project(P) - uv
    rms = float(np.sqrt(np.mean(reproj ** 2)))

    return FlightFit(p0=p0, v0=v0, g_vec=g_vec, times=times,
                     residual_rms_px=rms,
                     fitted_g=float(g_mag) if g_free else None)


def implied_fps(fitted_g: float, assumed_fps: float) -> float:
    """If fitted g is absurd, the capture fps was wrong by sqrt(G/fitted_g)."""
    return float(assumed_fps * np.sqrt(G / fitted_g))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ballistic.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/ballistic.py tests/test_ballistic.py
git commit -m "Add ballistic flight fit with fitted-g validation and fps guard"
```

---

### Task 6: `core/ballistic.py` — flight-segment search

**Files:**
- Modify: `velocv/core/ballistic.py` (append function)
- Test: `tests/test_ballistic.py` (append tests)

**Interfaces:**
- Consumes: `fit_flight` (Task 5).
- Produces (used by pipeline auto mode):
  - `find_flight_segments(times, uv, camera, min_len=12, window=15, stride=5, resid_thresh_px=2.0) -> list[tuple[int, int]]` — half-open index ranges `(start, end)` into the input arrays. Slides fixed-size windows, marks a frame ballistic-consistent when any window covering it fits with reprojection RMS below threshold, and returns maximal consistent runs of at least `min_len` frames. A bounce splits runs because windows spanning the velocity discontinuity fail the threshold.

- [ ] **Step 1: Write the failing tests (append to tests/test_ballistic.py)**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ballistic.py -v -k segment`
Expected: FAIL — `ImportError: cannot import name 'find_flight_segments'`

- [ ] **Step 3: Append implementation to `velocv/core/ballistic.py`**

```python
def find_flight_segments(times: np.ndarray, uv: np.ndarray, camera: CameraModel,
                         min_len: int = 12, window: int = 15, stride: int = 5,
                         resid_thresh_px: float = 2.0) -> list[tuple[int, int]]:
    """Find index ranges consistent with a single ballistic arc.

    RANSAC-flavored sliding window: each window is fit centroid-only with g
    fixed; frames covered by any passing window are marked consistent, and
    maximal consistent runs of >= min_len are returned as (start, end)
    half-open ranges. Velocity discontinuities (release, bounce, catch)
    fail every window that spans them, which is what splits segments.
    """
    n = len(times)
    if n < window:
        return []
    consistent = np.zeros(n, dtype=bool)
    for s in range(0, n - window + 1, stride):
        e = s + window
        try:
            fit = fit_flight(times[s:e], uv[s:e], camera)
        except Exception:
            continue
        if fit.residual_rms_px < resid_thresh_px:
            consistent[s:e] = True

    segments: list[tuple[int, int]] = []
    start = None
    for i in range(n + 1):
        on = i < n and consistent[i]
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_len:
                segments.append((start, i))
            start = None
    return segments
```

- [ ] **Step 4: Run the full ballistic suite**

Run: `pytest tests/test_ballistic.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/ballistic.py tests/test_ballistic.py
git commit -m "Add sliding-window flight-segment search with bounce splitting"
```

---

### Task 7: `core/calibration.py` — checkerboard + reference-photo size

**Files:**
- Create: `velocv/core/calibration.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `CameraModel` (Task 2).
- Produces (used by CLI):
  - `CREDIT_CARD_WIDTH_M = 0.0856`, `QUARTER_DIAMETER_M = 0.02426` constants
  - `calibrate_from_corner_sets(obj_points: list[(K,3)], img_points: list[(K,1,2)], image_size: (w, h)) -> CameraModel` — wraps `cv2.calibrateCamera`, tier `"calibrated"`
  - `calibrate_from_video(video_path, pattern=(9, 6), square_size_m=0.024, sample_stride=15, min_detections=10) -> CameraModel` — samples frames, `cv2.findChessboardCorners` + `cv2.cornerSubPix`, raises `ValueError` if fewer than `min_detections` frames detect the pattern
  - `size_from_reference(object_px: float, reference_px: float, reference_real_m: float) -> float` — same-plane scale transfer

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_calibration.py
import cv2
import numpy as np
import pytest
from velocv.core.calibration import (CREDIT_CARD_WIDTH_M, QUARTER_DIAMETER_M,
                                     calibrate_from_corner_sets,
                                     size_from_reference)


def test_size_from_reference():
    # object 300 px wide next to a credit card 428 px wide
    size = size_from_reference(300.0, 428.0, CREDIT_CARD_WIDTH_M)
    assert size == pytest.approx(0.06, abs=0.001)
    assert QUARTER_DIAMETER_M == pytest.approx(0.02426)


def test_calibrate_recovers_known_intrinsics():
    pattern, square = (9, 6), 0.024
    K_true = np.array([[1200.0, 0, 640.0], [0, 1200.0, 360.0], [0, 0, 1]])
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square

    rng = np.random.default_rng(0)
    obj_pts, img_pts = [], []
    for _ in range(15):
        rvec = rng.normal(0, 0.25, 3)
        tvec = np.array([rng.normal(-0.08, 0.05), rng.normal(-0.05, 0.05),
                         rng.uniform(0.5, 0.9)])
        proj, _ = cv2.projectPoints(grid, rvec, tvec, K_true, np.zeros(5))
        obj_pts.append(grid)
        img_pts.append(proj.astype(np.float32))

    cam = calibrate_from_corner_sets(obj_pts, img_pts, (1280, 720))
    assert cam.fx == pytest.approx(1200.0, rel=0.01)
    assert cam.fy == pytest.approx(1200.0, rel=0.01)
    assert cam.tier == "calibrated"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_calibration.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.core.calibration'`

- [ ] **Step 3: Implement `velocv/core/calibration.py`**

```python
"""Camera calibration (checkerboard) and object-size-from-reference-photo.

The checkerboard video MUST be recorded in the same video mode (zoom, lens,
resolution) as capture footage: phones crop the sensor differently between
photo and video modes, so EXIF focal lengths from stills do not transfer.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from velocv.core.camera import CameraModel

CREDIT_CARD_WIDTH_M = 0.0856     # ISO/IEC 7810 ID-1
QUARTER_DIAMETER_M = 0.02426     # US quarter


def calibrate_from_corner_sets(obj_points, img_points, image_size) -> CameraModel:
    ret, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, tuple(image_size), None, None)
    if not ret:
        raise ValueError("cv2.calibrateCamera failed")
    return CameraModel(fx=float(K[0, 0]), fy=float(K[1, 1]),
                       cx=float(K[0, 2]), cy=float(K[1, 2]),
                       width=int(image_size[0]), height=int(image_size[1]),
                       dist=np.asarray(dist).ravel()[:5], tier="calibrated")


def calibrate_from_video(video_path: str | Path, pattern=(9, 6),
                         square_size_m: float = 0.024, sample_stride: int = 15,
                         min_detections: int = 10) -> CameraModel:
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_size_m

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    obj_pts, img_pts, size = [], [], None
    idx = 0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = (gray.shape[1], gray.shape[0])
            found, corners = cv2.findChessboardCorners(gray, pattern)
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                obj_pts.append(grid)
                img_pts.append(corners)
        idx += 1
    cap.release()
    if len(obj_pts) < min_detections:
        raise ValueError(
            f"checkerboard found in only {len(obj_pts)} frames "
            f"(need >= {min_detections}); reshoot with better lighting/angles")
    return calibrate_from_corner_sets(obj_pts, img_pts, size)


def size_from_reference(object_px: float, reference_px: float,
                        reference_real_m: float) -> float:
    """Same-plane scale transfer: meters-per-pixel from the reference."""
    return float(object_px * reference_real_m / reference_px)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_calibration.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/core/calibration.py tests/test_calibration.py
git commit -m "Add checkerboard calibration and reference-photo size transfer"
```

---

### Task 8: `validate/synthetic.py` — synthetic clip generator

**Files:**
- Create: `velocv/validate/synthetic.py`
- Test: `tests/test_synthetic.py`

**Interfaces:**
- Consumes: `CameraModel` (Task 2), `G` (Task 5).
- Produces (used by pipeline E2E test, regression, webapp smoke test):
  - `ballistic_trajectory(p0: (3,), v0: (3,), times: (N,), g_vec=(0, G, 0)) -> (N,3)`
  - `render_ball_clip(path, camera: CameraModel, traj3d: (N,3), ball_diam_m: float, fps: float) -> list[np.ndarray]` — writes an `.mp4` (uniform gray background, filled white disk of radius `camera.f * ball_diam_m / Z / 2` at the projected center each frame) and returns the boolean masks it drew, for use with `FakeTracker`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_synthetic.py
import cv2
import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.core.ballistic import G
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_trajectory_matches_kinematics():
    times = np.arange(50) / 100.0
    p0, v0 = np.array([0.0, 0.0, 5.0]), np.array([1.0, -2.0, 0.0])
    traj = ballistic_trajectory(p0, v0, times)
    assert np.allclose(traj[0], p0)
    assert traj[10, 1] == pytest.approx(-2.0 * 0.1 + 0.5 * G * 0.01, abs=1e-9)


def test_render_ball_clip(tmp_path):
    cam = CameraModel(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    times = np.arange(30) / 60.0
    traj = ballistic_trajectory(np.array([-0.5, 0.0, 3.0]),
                                np.array([1.5, -2.0, 0.0]), times)
    out = tmp_path / "clip.mp4"
    masks = render_ball_clip(out, cam, traj, ball_diam_m=0.22, fps=60.0)

    assert out.exists() and len(masks) == 30
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()
    # mask diameter matches pinhole prediction on frame 0
    cols = np.where(masks[0].any(axis=0))[0]
    measured = cols.max() - cols.min() + 1
    predicted = cam.f * 0.22 / traj[0, 2]
    assert measured == pytest.approx(predicted, rel=0.08)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_synthetic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.validate.synthetic'`

- [ ] **Step 3: Implement `velocv/validate/synthetic.py`**

```python
"""Synthetic ballistic clips with exact ground truth, for tests and regression."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from velocv.core.ballistic import G
from velocv.core.camera import CameraModel

BG_GRAY = 40


def ballistic_trajectory(p0, v0, times, g_vec=(0.0, G, 0.0)) -> np.ndarray:
    t = np.asarray(times, dtype=float)[:, None]
    return np.asarray(p0) + np.asarray(v0) * t + 0.5 * np.asarray(g_vec) * t ** 2


def render_ball_clip(path: str | Path, camera: CameraModel, traj3d: np.ndarray,
                     ball_diam_m: float, fps: float) -> list[np.ndarray]:
    uv = camera.project(traj3d)
    radii = camera.f * ball_diam_m / traj3d[:, 2] / 2.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (camera.width, camera.height))
    masks: list[np.ndarray] = []
    for (u, v), r in zip(uv, radii):
        frame = np.full((camera.height, camera.width, 3), BG_GRAY, np.uint8)
        mask = np.zeros((camera.height, camera.width), np.uint8)
        center = (int(round(u)), int(round(v)))
        cv2.circle(frame, center, int(round(r)), (255, 255, 255), -1)
        cv2.circle(mask, center, int(round(r)), 1, -1)
        writer.write(frame)
        masks.append(mask.astype(bool))
    writer.release()
    return masks
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_synthetic.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/validate/synthetic.py tests/test_synthetic.py
git commit -m "Add synthetic ballistic clip generator for tests and regression"
```

---
### Task 9: `tracking/base.py` + `tracking/classify.py` — tracker interface and category defaults

**Files:**
- Create: `velocv/tracking/base.py`, `velocv/tracking/classify.py`
- Test: `tests/test_tracking_base.py`, `tests/test_classify.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces (used by pipeline, SAM2 task, selector/CLI):
  - `Tracker` protocol: `track(frames: list[np.ndarray], box: tuple[int, int, int, int], prompt_frame_idx: int) -> list[np.ndarray]` — `box` is `(x, y, w, h)` on the prompt frame; returns one boolean mask (H, W) per input frame (empty mask = lost).
  - `FakeTracker(masks: list[np.ndarray])` — returns the given masks; test double for the whole pipeline.
  - `ObjectCategory` dataclass: `name: str`, `dim_type: str` (`"diameter"` | `"height"`), `default_size_m: float | None`, `confidence: float`
  - `CATEGORY_DEFAULTS: dict[str, tuple[str, float]]` = `{"person": ("height", 1.70), "car": ("height", 1.50), "truck": ("height", 2.50), "bus": ("height", 3.00), "motorcycle": ("height", 1.10), "bicycle": ("height", 1.05), "sports ball": ("diameter", 0.22)}`
  - `classify_box(frame: np.ndarray, box: tuple, predict_fn=None) -> ObjectCategory` — crops the box, classifies via `predict_fn(crop) -> (class_name, confidence)`; when `predict_fn is None`, lazily builds one from Ultralytics `YOLO("yolov8n.pt")` (top box class by confidence within the crop). Unknown classes map to `ObjectCategory(name, "height", None, conf)` — no fake default size.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tracking_base.py
import numpy as np
from velocv.tracking.base import FakeTracker


def test_fake_tracker_returns_given_masks():
    masks = [np.zeros((10, 10), bool) for _ in range(3)]
    masks[1][4:6, 4:6] = True
    out = FakeTracker(masks).track([np.zeros((10, 10, 3), np.uint8)] * 3,
                                   box=(4, 4, 2, 2), prompt_frame_idx=0)
    assert len(out) == 3 and out[1].sum() == 4
```

```python
# tests/test_classify.py
import numpy as np
from velocv.tracking.classify import CATEGORY_DEFAULTS, ObjectCategory, classify_box


def test_known_category_gets_defaults():
    frame = np.zeros((480, 640, 3), np.uint8)
    cat = classify_box(frame, (100, 100, 50, 80),
                       predict_fn=lambda crop: ("sports ball", 0.9))
    assert cat.dim_type == "diameter"
    assert cat.default_size_m == 0.22
    assert cat.confidence == 0.9


def test_unknown_category_has_no_default_size():
    frame = np.zeros((480, 640, 3), np.uint8)
    cat = classify_box(frame, (0, 0, 50, 50),
                       predict_fn=lambda crop: ("frisbee", 0.7))
    assert cat.name == "frisbee" and cat.default_size_m is None
    assert cat.dim_type == "height"


def test_defaults_table_complete():
    for name, (dim, size) in CATEGORY_DEFAULTS.items():
        assert dim in ("diameter", "height") and size > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tracking_base.py tests/test_classify.py -v`
Expected: FAIL — module not found errors

- [ ] **Step 3: Implement `velocv/tracking/base.py`**

```python
"""Tracker interface. Any implementation (SAM2 now, a mobile model later)
plugs into the pipeline through this contract."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Tracker(Protocol):
    def track(self, frames: list[np.ndarray], box: tuple[int, int, int, int],
              prompt_frame_idx: int) -> list[np.ndarray]:
        """One boolean mask (H, W) per frame; empty mask means lost."""
        ...


class FakeTracker:
    """Test double: returns pre-computed masks regardless of input."""

    def __init__(self, masks: list[np.ndarray]):
        self._masks = masks

    def track(self, frames, box, prompt_frame_idx):
        return list(self._masks)
```

- [ ] **Step 4: Implement `velocv/tracking/classify.py`**

```python
"""Category identification for the selected box: smart defaults the user
confirms or overrides. Unknown categories get NO default size — the user
must supply one; the tool never silently guesses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CATEGORY_DEFAULTS: dict[str, tuple[str, float]] = {
    "person": ("height", 1.70),
    "car": ("height", 1.50),
    "truck": ("height", 2.50),
    "bus": ("height", 3.00),
    "motorcycle": ("height", 1.10),
    "bicycle": ("height", 1.05),
    "sports ball": ("diameter", 0.22),
}


@dataclass
class ObjectCategory:
    name: str
    dim_type: str
    default_size_m: float | None
    confidence: float


def _yolo_predict_fn():
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")

    def predict(crop: np.ndarray):
        res = model(crop, verbose=False)[0]
        if len(res.boxes) == 0:
            return ("unknown", 0.0)
        best = int(res.boxes.conf.argmax())
        return (res.names[int(res.boxes.cls[best])], float(res.boxes.conf[best]))

    return predict


def classify_box(frame: np.ndarray, box: tuple, predict_fn=None) -> ObjectCategory:
    if predict_fn is None:
        predict_fn = _yolo_predict_fn()
    x, y, w, h = box
    crop = frame[max(0, y):y + h, max(0, x):x + w]
    name, conf = predict_fn(crop)
    dim_type, default = CATEGORY_DEFAULTS.get(name, ("height", None))
    return ObjectCategory(name=name, dim_type=dim_type,
                          default_size_m=default, confidence=conf)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_tracking_base.py tests/test_classify.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add velocv/tracking/base.py velocv/tracking/classify.py tests/test_tracking_base.py tests/test_classify.py
git commit -m "Add tracker interface, fake tracker, and YOLO category defaults"
```

---

### Task 10: `tracking/sam2_tracker.py` — SAM2 video tracking

**Files:**
- Create: `velocv/tracking/sam2_tracker.py`
- Test: `tests/test_sam2_tracker.py` (marked `slow`)

**Interfaces:**
- Consumes: `Tracker` contract (Task 9); synthetic clip generator (Task 8) for the smoke test.
- Produces: `Sam2Tracker(model_id: str = "facebook/sam2.1-hiera-tiny", device: str = "cpu")` implementing `Tracker.track`. Frames arrive as BGR uint8 (OpenCV convention); convert to RGB before the model. If the prompt frame is not frame 0, the wrapper must produce masks for ALL frames: propagate forward from the prompt frame, and obtain earlier frames' masks by running a second propagation over the reversed frame list, then stitching (frames before the prompt come from the reversed pass).

- [ ] **Step 1: Verify the current transformers SAM2 video API**

The `transformers` library (>= 4.56) ships SAM2 video classes. Before writing code, fetch current docs with the Context7 MCP tools (`resolve-library-id` for `transformers`, then `query-docs` for "SAM2 video tracking Sam2VideoModel box prompt propagate"). Confirm the exact class names and the session workflow (expected shape: a video processor + model, an inference session object, `add box prompt on frame i`, then iterate propagation to get per-frame masks). If the API differs from the sketch in Step 3, adapt Step 3 to the documented API — the `Tracker` contract must not change.

- [ ] **Step 2: Write the failing smoke test**

```python
# tests/test_sam2_tracker.py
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
```

- [ ] **Step 3: Implement `velocv/tracking/sam2_tracker.py`**

```python
"""SAM2 video tracking behind the Tracker interface (transformers backend).

NOTE: verify class/method names against current transformers docs (plan
Task 10 Step 1) — this sketch follows the documented Sam2 video workflow.
"""
from __future__ import annotations

import numpy as np
import torch


class Sam2Tracker:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-tiny",
                 device: str = "cpu"):
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device = device
        self.model = Sam2VideoModel.from_pretrained(model_id).to(device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(model_id)

    def _propagate(self, frames_rgb: list[np.ndarray], box, prompt_idx: int):
        session = self.processor.init_video_session(
            video=frames_rgb, inference_device=self.device)
        x, y, w, h = box
        self.processor.add_inputs_to_inference_session(
            inference_session=session, frame_idx=prompt_idx, obj_ids=1,
            input_boxes=[[[x, y, x + w, y + h]]])
        masks: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for out in self.model.propagate_in_video_iterator(session):
                m = self.processor.post_process_masks(
                    [out.pred_masks],
                    original_sizes=[frames_rgb[0].shape[:2]])[0]
                masks[out.frame_idx] = np.asarray(m).squeeze() > 0.5
        return masks

    def track(self, frames, box, prompt_frame_idx: int):
        rgb = [f[:, :, ::-1].copy() for f in frames]
        fwd = self._propagate(rgb, box, prompt_frame_idx)
        n = len(frames)
        if prompt_frame_idx > 0 and (prompt_frame_idx - 1) not in fwd:
            # second pass over reversed frames covers indices before the prompt
            rev = self._propagate(rgb[::-1], box, n - 1 - prompt_frame_idx)
            for ri, m in rev.items():
                oi = n - 1 - ri
                if oi < prompt_frame_idx:
                    fwd[oi] = m
        empty = np.zeros(frames[0].shape[:2], dtype=bool)
        return [fwd.get(i, empty) for i in range(n)]
```

- [ ] **Step 4: Run the smoke test (downloads ~150 MB tiny weights on first run)**

Run: `pytest tests/test_sam2_tracker.py -v -m slow`
Expected: 1 passed (several minutes on CPU is normal)

Also run the fast suite to confirm nothing else broke: `pytest -m "not slow"` → all pass.

- [ ] **Step 5: Commit**

```bash
git add velocv/tracking/sam2_tracker.py tests/test_sam2_tracker.py
git commit -m "Add SAM2 video tracker implementation behind Tracker interface"
```

---

### Task 11: `renderer.py` — annotated output video

**Files:**
- Create: `velocv/renderer.py`
- Test: `tests/test_renderer.py`

**Interfaces:**
- Consumes: `Kinematics` (Task 4) — flight-mode results are converted to a `Kinematics` by the pipeline (Task 13), so the renderer only ever sees one type.
- Produces: `render_video(video_path, masks: list[np.ndarray], kinematics: Kinematics | None, out_path, tier_label: str, warnings: list[str]) -> None` — writes an `.mp4` with, per frame: mask contour (green), centroid trail (last 30 centroids, yellow), and a top-left info panel with `speed m/s`, `speed km/h`, `|accel| m/s²`, mode, and calibration tier. Frames without kinematics (not in `kinematics.frame_idx`) show `--` for the numbers. Warnings render once, bottom-left, every frame.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_renderer.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_renderer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.renderer'`

- [ ] **Step 3: Implement `velocv/renderer.py`**

```python
"""Annotated output video: mask outline, centroid trail, live readout panel."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from velocv.core.smoothing import Kinematics

GREEN, YELLOW, WHITE, RED = (0, 220, 0), (0, 220, 220), (240, 240, 240), (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def render_video(video_path: str | Path, masks: list[np.ndarray],
                 kinematics: Kinematics | None, out_path: str | Path,
                 tier_label: str, warnings: list[str]) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    by_frame = {}
    if kinematics is not None:
        for i, fi in enumerate(kinematics.frame_idx):
            by_frame[int(fi)] = i

    trail: deque = deque(maxlen=30)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx < len(masks) and masks[idx].any():
            m8 = masks[idx].astype(np.uint8)
            contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, GREEN, 2)
            mom = cv2.moments(m8, binaryImage=True)
            trail.append((int(mom["m10"] / mom["m00"]), int(mom["m01"] / mom["m00"])))
        for p in trail:
            cv2.circle(frame, p, 3, YELLOW, -1)

        if idx in by_frame and kinematics is not None:
            i = by_frame[idx]
            sp = kinematics.speed[i]
            acc = float(np.linalg.norm(kinematics.acc[i]))
            lines = [f"speed {sp:5.2f} m/s  ({sp * 3.6:5.1f} km/h)",
                     f"accel {acc:5.2f} m/s^2",
                     f"mode {kinematics.mode} | {tier_label}"]
        else:
            lines = ["speed  -- m/s", "accel  -- m/s^2",
                     f"mode -- | {tier_label}"]
        for k, text in enumerate(lines):
            cv2.putText(frame, text, (12, 28 + 24 * k), FONT, 0.6, WHITE, 2)
        for k, warning in enumerate(warnings):
            cv2.putText(frame, warning, (12, h - 12 - 22 * k), FONT, 0.5, RED, 1)

        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_renderer.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/renderer.py tests/test_renderer.py
git commit -m "Add annotated video renderer with readout panel and trail"
```

---

### Task 12: `report.py` — plots and metrics JSON

**Files:**
- Create: `velocv/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `Kinematics` (Task 4), `FlightFit` (Task 5).
- Produces: `write_report(outdir, kinematics: Kinematics | None, flight: FlightFit | None, meta: dict) -> dict` — writes `metrics.json` and PNG plots into `outdir`, returns the metrics dict. `meta` carries `mode`, `tier`, `capture_fps`, `warnings: list[str]`, `dim_type`, `size_m`. Metrics keys (always present): `mode`, `tier`, `capture_fps`, `warnings`, `n_frames_used`; when kinematics: `speed_mean_ms`, `speed_max_ms`, `speed_mean_kmh`; when flight: `launch_speed_ms`, `launch_angle_deg`, `residual_rms_px`, and `fitted_g_ms2` + `implied_fps` when the g-free refit ran. Plots: `position.png`, `velocity.png`, `acceleration.png` (per-axis vs t); `residuals.png` when flight.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_report.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.report'`

- [ ] **Step 3: Implement `velocv/report.py`**

```python
"""Machine-readable metrics + plots. README numbers come from metrics.json,
never from hand-typing."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from velocv.core.ballistic import G, FlightFit, implied_fps
from velocv.core.smoothing import Kinematics

AXES = ("X (right)", "Y (down)", "Z (depth)")


def _plot_series(t, arr, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, label in enumerate(AXES):
        ax.plot(t, arr[:, i], label=label)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(outdir: str | Path, kinematics: Kinematics | None,
                 flight: FlightFit | None, meta: dict) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {"mode": meta["mode"], "tier": meta["tier"],
               "capture_fps": meta["capture_fps"], "warnings": meta["warnings"],
               "dim_type": meta.get("dim_type"), "size_m": meta.get("size_m"),
               "n_frames_used": 0}

    if kinematics is not None:
        metrics["n_frames_used"] = int(len(kinematics.t))
        metrics["speed_mean_ms"] = round(float(np.mean(kinematics.speed)), 4)
        metrics["speed_max_ms"] = round(float(np.max(kinematics.speed)), 4)
        metrics["speed_mean_kmh"] = round(metrics["speed_mean_ms"] * 3.6, 4)
        _plot_series(kinematics.t, kinematics.pos, "position (m)", outdir / "position.png")
        _plot_series(kinematics.t, kinematics.vel, "velocity (m/s)", outdir / "velocity.png")
        _plot_series(kinematics.t, kinematics.acc, "acceleration (m/s^2)", outdir / "acceleration.png")

    if flight is not None:
        metrics["launch_speed_ms"] = round(flight.launch_speed, 4)
        metrics["launch_angle_deg"] = round(flight.launch_angle_deg, 2)
        metrics["residual_rms_px"] = round(flight.residual_rms_px, 3)
        if flight.fitted_g is not None:
            metrics["fitted_g_ms2"] = round(flight.fitted_g, 4)
            metrics["fitted_g_error_pct"] = round(
                100.0 * abs(flight.fitted_g - G) / G, 2)
            metrics["implied_fps"] = round(
                implied_fps(flight.fitted_g, meta["capture_fps"]), 2)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axhline(flight.residual_rms_px, color="tab:red", ls="--",
                   label=f"RMS {flight.residual_rms_px:.2f} px")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("reprojection residual (px)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "residuals.png", dpi=120)
        plt.close(fig)

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                         encoding="utf-8")
    return metrics
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_report.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/report.py tests/test_report.py
git commit -m "Add metrics JSON and kinematics/residual plots"
```

---

### Task 13: `pipeline.py` + `core/stillness.py` — orchestration, camera-motion guard, synthetic end-to-end test

**Files:**
- Create: `velocv/core/stillness.py`, `velocv/pipeline.py`
- Test: `tests/test_stillness.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above.
- Produces (stillness): `camera_moving(frames: list[np.ndarray], masks: list[np.ndarray], thresh_px: float = 2.0, sample_stride: int = 5) -> bool` — tracks background features (Shi-Tomasi corners OUTSIDE the object mask) with Lucas-Kanade optical flow across sampled frame pairs; returns True when the median background displacement per sampled pair exceeds `thresh_px`. Used by the pipeline: a moving camera adds warning `"camera motion detected: real-world units refused"` and forces pixel-only output (`kinematics=None`).
- Produces (used by CLI, webapp, validation harness):
  - `PipelineResult` dataclass: `annotated_video: Path`, `metrics: dict`, `outdir: Path`, `kinematics: Kinematics | None`, `flight: FlightFit | None`
  - `run_pipeline(video_path, box, prompt_frame_idx, capture_fps, camera: CameraModel, dim_type: str, size_m: float | None, mode: str, outdir, tracker: Tracker | None = None) -> PipelineResult`
  - Behavior: load all frames (cv2) → `tracker.track` (default `Sam2Tracker()` when `tracker=None`) → `measure_mask` per frame → undistort centroids → mode logic:
    - `auto`/`flight`: `find_flight_segments` on usable frames; take the longest segment; refit it with sizes (when `size_m` given) plus `fit_g_dir=True`; run the g-free refit for `fitted_g` when sizes are available. Build a `Kinematics` from the fit (`mode="flight"`, positions/velocities/accelerations evaluated at segment times, `acc = g_vec` constant).
    - No segment found (or `mode="general"`): `general_kinematics` over all usable frames — requires `size_m`; without it, produce `kinematics=None` and warning `"no real-world scale: provide object size"` (pixel-only render).
    - `mode="flight"` with no segment found: fall back to general with warning `"no ballistic segment found; used general mode"`.
  - Warnings collected: size-free flight fit → `"speeds scale linearly with capture fps; confirm fps"`; ≥20% of frames flagged `small` → `"object small in frame: depth accuracy degraded (sigma_Z/Z ~ sigma_d/d)"`; fitted_g error > 20% → `"fitted g far from 9.81: check capture fps (implied fps in metrics)"`; camera tier `estimated` → `"estimated intrinsics: accuracy reduced"`.
  - Then `render_video` + `write_report` into `outdir`.

- [ ] **Step 1a: Write the failing stillness test**

```python
# tests/test_stillness.py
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
```

- [ ] **Step 1b: Run it, verify failure**

Run: `pytest tests/test_stillness.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.core.stillness'`

- [ ] **Step 1c: Implement `velocv/core/stillness.py`**

```python
"""Camera-motion guard: if the background moves, the camera moved, and
real-world units are refused rather than silently wrong."""
from __future__ import annotations

import cv2
import numpy as np


def camera_moving(frames, masks, thresh_px: float = 2.0,
                  sample_stride: int = 5) -> bool:
    displacements = []
    for i in range(0, len(frames) - sample_stride, sample_stride):
        g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(frames[i + sample_stride], cv2.COLOR_BGR2GRAY)
        bg = (~masks[i]).astype(np.uint8) if i < len(masks) else None
        pts = cv2.goodFeaturesToTrack(g0, maxCorners=100, qualityLevel=0.01,
                                      minDistance=10, mask=bg)
        if pts is None or len(pts) < 8:
            continue
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None)
        ok = status.ravel() == 1
        if ok.sum() < 8:
            continue
        d = np.linalg.norm((nxt - pts).reshape(-1, 2)[ok], axis=1)
        displacements.append(float(np.median(d)))
    if not displacements:
        return False  # cannot tell; do not block, pipeline still warns on tier
    return float(np.median(displacements)) > thresh_px
```

- [ ] **Step 1d: Run it, verify pass**

Run: `pytest tests/test_stillness.py -v`
Expected: 2 passed

- [ ] **Step 2: Write the failing end-to-end pipeline test**

```python
# tests/test_pipeline.py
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


def test_general_mode_without_size_is_pixel_only(synthetic_case):
    cam, fps, clip, masks, v0, tmp = synthetic_case
    res = run_pipeline(clip, box=(0, 0, 10, 10), prompt_frame_idx=0,
                       capture_fps=fps, camera=cam, dim_type="diameter",
                       size_m=None, mode="general", outdir=tmp / "out2",
                       tracker=FakeTracker(masks))
    assert res.kinematics is None
    assert any("scale" in w for w in res.metrics["warnings"])
    assert res.annotated_video.exists()
```

- [ ] **Step 3: Run pipeline tests to verify they fail**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.pipeline'`

- [ ] **Step 4: Implement `velocv/pipeline.py`**

```python
"""End-to-end orchestration: frames -> masks -> observations -> kinematics
-> annotated video + report. The single entry point every UI calls."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from velocv.core.ballistic import (G, FlightFit, find_flight_segments,
                                   fit_flight)
from velocv.core.camera import CameraModel
from velocv.core.measure import measure_mask
from velocv.core.smoothing import Kinematics, general_kinematics
from velocv.core.stillness import camera_moving
from velocv.renderer import render_video
from velocv.report import write_report


@dataclass
class PipelineResult:
    annotated_video: Path
    metrics: dict
    outdir: Path
    kinematics: Kinematics | None
    flight: FlightFit | None


def _load_frames(video_path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"no frames read from {video_path}")
    return frames


def _flight_to_kinematics(fit: FlightFit, times, frame_idx) -> Kinematics:
    vel = fit.velocities(times)
    return Kinematics(t=np.asarray(times), pos=fit.positions(times), vel=vel,
                      acc=np.tile(fit.g_vec, (len(times), 1)),
                      speed=np.linalg.norm(vel, axis=1),
                      frame_idx=np.asarray(frame_idx), mode="flight")


def run_pipeline(video_path, box, prompt_frame_idx, capture_fps,
                 camera: CameraModel, dim_type: str, size_m: float | None,
                 mode: str, outdir, tracker=None) -> PipelineResult:
    if mode not in ("auto", "flight", "general"):
        raise ValueError(f"mode must be auto|flight|general, got {mode!r}")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    if camera.tier == "estimated":
        warnings.append("estimated intrinsics: accuracy reduced")

    frames = _load_frames(video_path)
    if tracker is None:
        from velocv.tracking.sam2_tracker import Sam2Tracker
        tracker = Sam2Tracker()
    masks = tracker.track(frames, box, prompt_frame_idx)

    obs = [measure_mask(m, i, dim=dim_type) for i, m in enumerate(masks)]
    good = [o for o in obs if o.ok]

    moving = camera_moving(frames, masks)
    if moving:
        warnings.append("camera motion detected: real-world units refused")
    if len(good) < 10 or moving:
        if len(good) < 10:
            warnings.append(f"tracking too sparse: {len(good)} usable frames")
        out_video = outdir / "annotated.mp4"
        render_video(video_path, masks, None, out_video,
                     tier_label=camera.tier, warnings=warnings)
        meta = {"mode": "none", "tier": camera.tier, "capture_fps": capture_fps,
                "warnings": warnings, "dim_type": dim_type, "size_m": size_m}
        metrics = write_report(outdir, None, None, meta)
        return PipelineResult(annotated_video=out_video, metrics=metrics,
                              outdir=outdir, kinematics=None, flight=None)

    if sum("small" in o.flags for o in good) >= 0.2 * len(good):
        warnings.append("object small in frame: depth accuracy degraded "
                        "(sigma_Z/Z ~ sigma_d/d)")

    times = np.array([o.frame_idx for o in good]) / capture_fps
    uv = camera.undistort_points(np.array([o.centroid for o in good]))
    sizes = np.array([o.size_px for o in good], dtype=float)
    frame_idx = np.array([o.frame_idx for o in good])

    kin, flight, used_mode = None, None, "general"

    if mode in ("auto", "flight") and len(good) >= 12:
        segments = find_flight_segments(times, uv, camera)
        if segments:
            s, e = max(segments, key=lambda se: se[1] - se[0])
            kw = {}
            if size_m is not None:
                kw = {"sizes_px": sizes[s:e], "real_size_m": size_m}
            flight = fit_flight(times[s:e], uv[s:e], camera,
                                fit_g_dir=True, **kw)
            if size_m is not None:
                gfit = fit_flight(times[s:e], uv[s:e], camera, g_free=True, **kw)
                flight.fitted_g = gfit.fitted_g
                if abs(gfit.fitted_g - G) / G > 0.2:
                    warnings.append("fitted g far from 9.81: check capture "
                                    "fps (implied fps in metrics)")
            else:
                warnings.append("speeds scale linearly with capture fps; "
                                "confirm fps")
            kin = _flight_to_kinematics(flight, times[s:e], frame_idx[s:e])
            used_mode = "flight"
        elif mode == "flight":
            warnings.append("no ballistic segment found; used general mode")

    if kin is None:
        if size_m is None:
            warnings.append("no real-world scale: provide object size")
        else:
            kin = general_kinematics(good, camera, size_m, capture_fps)
            used_mode = "general"

    out_video = outdir / "annotated.mp4"
    render_video(video_path, masks, kin, out_video,
                 tier_label=camera.tier, warnings=warnings)
    meta = {"mode": used_mode if kin is not None else "none",
            "tier": camera.tier, "capture_fps": capture_fps,
            "warnings": warnings, "dim_type": dim_type, "size_m": size_m}
    metrics = write_report(outdir, kin, flight, meta)
    return PipelineResult(annotated_video=out_video, metrics=metrics,
                          outdir=outdir, kinematics=kin, flight=flight)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_stillness.py tests/test_pipeline.py -v`
Expected: 4 passed. Also run `pytest -m "not slow"` → all pass. (The synthetic clips have a featureless background, so `camera_moving` finds no corners and correctly returns False.)

- [ ] **Step 6: Commit**

```bash
git add velocv/core/stillness.py velocv/pipeline.py tests/test_stillness.py tests/test_pipeline.py
git commit -m "Add pipeline orchestration with camera-motion guard and mode selection"
```

---
### Task 14: `ui/cli.py` — command-line interface

**Files:**
- Create: `velocv/ui/cli.py`, `velocv/__main__.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `run_pipeline` (Task 13), `calibrate_from_video`, `size_from_reference` (Task 7), `CameraModel` (Task 2), `classify_box` (Task 9).
- Produces: `python -m velocv <subcommand>`:
  - `run --video V --box X,Y,W,H --frame N --fps F --out DIR [--camera camera.yaml] [--dim diameter|height] [--size METERS] [--mode auto|flight|general] [--hfov DEG]` — camera resolution: `--camera` YAML if given, else `CameraModel.estimated(width, height, hfov)` from the video's frame size. When `--dim`/`--size` omitted, runs `classify_box` on the prompt frame and prints the category, chosen dimension, and default size it is using (or exits with an error message if the category is unknown and `--size` was not provided). Box also selectable interactively with `--select` (OpenCV `cv2.selectROI` on the prompt frame) when a display is available.
  - `calibrate --video V --pattern 9x6 --square-mm 24 --out camera.yaml`
  - `size-ref --object-px P --reference-px R --reference card|quarter|METERS` — prints object size in meters.
  - `main(argv=None) -> int` for testability.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
import numpy as np
import pytest
import velocv.ui.cli as cli
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def test_run_subcommand_end_to_end(tmp_path, monkeypatch):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0, width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / "clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)
    cam_yaml = tmp_path / "camera.yaml"
    cam.to_yaml(cam_yaml)

    monkeypatch.setattr(cli, "_make_tracker", lambda: FakeTracker(masks))
    rc = cli.main(["run", "--video", str(clip), "--box", "10,10,60,60",
                   "--frame", "0", "--fps", "120", "--camera", str(cam_yaml),
                   "--dim", "diameter", "--size", "0.22",
                   "--out", str(tmp_path / "out")])
    assert rc == 0
    assert (tmp_path / "out" / "metrics.json").exists()
    assert (tmp_path / "out" / "annotated.mp4").exists()


def test_size_ref_subcommand(capsys):
    rc = cli.main(["size-ref", "--object-px", "300", "--reference-px", "428",
                   "--reference", "card"])
    assert rc == 0
    assert "0.06" in capsys.readouterr().out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.ui.cli'`

- [ ] **Step 3: Implement `velocv/ui/cli.py`**

```python
"""CLI: python -m velocv run|calibrate|size-ref."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from velocv.core.calibration import (CREDIT_CARD_WIDTH_M, QUARTER_DIAMETER_M,
                                     calibrate_from_video, size_from_reference)
from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline


def _make_tracker():
    from velocv.tracking.sam2_tracker import Sam2Tracker
    return Sam2Tracker()


def _video_size(path):
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _read_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} from {path}")
    return frame


def _cmd_run(a) -> int:
    if a.camera:
        cam = CameraModel.from_yaml(a.camera)
    else:
        w, h = _video_size(a.video)
        cam = CameraModel.estimated(w, h, a.hfov)
        print(f"[velocv] no camera.yaml: using ESTIMATED intrinsics "
              f"(hfov {a.hfov} deg) - accuracy reduced")

    if a.select:
        frame = _read_frame(a.video, a.frame)
        x, y, w, h = cv2.selectROI("select object", frame)
        cv2.destroyAllWindows()
        box = (int(x), int(y), int(w), int(h))
    else:
        box = tuple(int(v) for v in a.box.split(","))

    dim, size = a.dim, a.size
    if dim is None or size is None:
        from velocv.tracking.classify import classify_box
        cat = classify_box(_read_frame(a.video, a.frame), box)
        print(f"[velocv] detected category: {cat.name} "
              f"(confidence {cat.confidence:.2f})")
        dim = dim or cat.dim_type
        if size is None:
            if cat.default_size_m is None:
                print("[velocv] unknown category and no --size given; "
                      "provide --size METERS", file=sys.stderr)
                return 2
            size = cat.default_size_m
            print(f"[velocv] using category-average {dim} = {size} m "
                  f"(pass --size for the exact value: better accuracy)")

    res = run_pipeline(a.video, box, a.frame, a.fps, cam, dim, size,
                       a.mode, a.out, tracker=_make_tracker())
    print(f"[velocv] wrote {res.annotated_video}")
    for k, v in res.metrics.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_calibrate(a) -> int:
    pw, ph = (int(x) for x in a.pattern.split("x"))
    cam = calibrate_from_video(a.video, pattern=(pw, ph),
                               square_size_m=a.square_mm / 1000.0)
    cam.to_yaml(a.out)
    print(f"[velocv] wrote {a.out}: fx={cam.fx:.1f} fy={cam.fy:.1f}")
    return 0


def _cmd_size_ref(a) -> int:
    ref_m = {"card": CREDIT_CARD_WIDTH_M, "quarter": QUARTER_DIAMETER_M}.get(
        a.reference)
    if ref_m is None:
        ref_m = float(a.reference)
    size = size_from_reference(a.object_px, a.reference_px, ref_m)
    print(f"object size: {size:.4f} m")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="velocv")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="track an object and overlay speed/accel")
    r.add_argument("--video", required=True)
    r.add_argument("--box", help="x,y,w,h on the prompt frame")
    r.add_argument("--select", action="store_true",
                   help="draw the box interactively instead of --box")
    r.add_argument("--frame", type=int, default=0)
    r.add_argument("--fps", type=float, required=True,
                   help="TRUE capture fps (slo-mo files lie; see README)")
    r.add_argument("--camera", help="camera.yaml from calibrate")
    r.add_argument("--hfov", type=float, default=68.0)
    r.add_argument("--dim", choices=["diameter", "height"])
    r.add_argument("--size", type=float, help="real size in meters")
    r.add_argument("--mode", choices=["auto", "flight", "general"],
                   default="auto")
    r.add_argument("--out", default="results")
    r.set_defaults(fn=_cmd_run)

    c = sub.add_parser("calibrate", help="checkerboard video -> camera.yaml")
    c.add_argument("--video", required=True)
    c.add_argument("--pattern", default="9x6")
    c.add_argument("--square-mm", type=float, default=24.0)
    c.add_argument("--out", default="camera.yaml")
    c.set_defaults(fn=_cmd_calibrate)

    s = sub.add_parser("size-ref", help="object size from reference photo pixels")
    s.add_argument("--object-px", type=float, required=True)
    s.add_argument("--reference-px", type=float, required=True)
    s.add_argument("--reference", required=True,
                   help="'card', 'quarter', or meters as a number")
    s.set_defaults(fn=_cmd_size_ref)

    a = p.parse_args(argv)
    if a.cmd == "run" and not a.select and not a.box:
        p.error("run needs --box or --select")
    return a.fn(a)
```

And `velocv/__main__.py`:

```python
import sys

from velocv.ui.cli import main

sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/ui/cli.py velocv/__main__.py tests/test_cli.py
git commit -m "Add CLI: run, calibrate, size-ref subcommands"
```

---

### Task 15: `validate/physics.py` — physics-validation harness + regression

**Files:**
- Create: `velocv/validate/physics.py`
- Test: `tests/test_physics_validation.py`

**Interfaces:**
- Consumes: `run_pipeline` (Task 13), synthetic generator (Task 8).
- Produces:
  - `validate_clip(video_path, config: dict, outdir, tracker=None) -> dict` — config keys: `fps`, `box` (x,y,w,h), `frame`, `dim`, `size_m`, optional `camera_yaml`, optional `known_speed_ms` (tape-measure/stopwatch check) and `known_speed_tolerance_pct` (default 15). Runs the pipeline in auto mode and returns a row dict: `clip`, `mode`, `fitted_g_ms2`, `fitted_g_error_pct`, `launch_speed_ms`, `speed_mean_ms`, `known_speed_ms`, `speed_error_pct`, `warnings`.
  - `validate_dir(clips_dir, outdir, tracker=None) -> Path` — every `*.mp4` with a same-stem `.yaml` sidecar is validated; writes `validation_report.md` (markdown table of rows) and `validation.json`; returns the report path.
  - `run_regression(outdir) -> dict` — generates the standard synthetic clip (same parameters as the pipeline E2E test), runs the full pipeline with `FakeTracker`, asserts launch-speed error < 5% and fitted-g error < 10%, and returns the metrics. This is the CI-style break detector: `python -c "from velocv.validate.physics import run_regression; run_regression('results/regression')"`.
  - `validate/README.md` snippet is NOT needed — recording instructions live in the main README task.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_physics_validation.py
import numpy as np
import yaml
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.validate.physics import run_regression, validate_clip, validate_dir
from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip


def _make_clip(tmp_path, name="drop.mp4"):
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]),
                                np.array([2.0, -3.5, 0.5]), times)
    clip = tmp_path / name
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)
    cam_yaml = tmp_path / "camera.yaml"
    cam.to_yaml(cam_yaml)
    cfg = {"fps": 120.0, "box": [10, 10, 60, 60], "frame": 0,
           "dim": "diameter", "size_m": 0.22, "camera_yaml": str(cam_yaml)}
    return clip, cfg, masks


def test_validate_clip_reports_fitted_g(tmp_path):
    clip, cfg, masks = _make_clip(tmp_path)
    row = validate_clip(clip, cfg, tmp_path / "out", tracker=FakeTracker(masks))
    assert row["mode"] == "flight"
    assert abs(row["fitted_g_ms2"] - 9.81) / 9.81 < 0.1
    assert row["fitted_g_error_pct"] < 10.0


def test_validate_dir_writes_report(tmp_path):
    clip, cfg, masks = _make_clip(tmp_path)
    (tmp_path / "drop.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    # patch tracker creation by passing FakeTracker through
    report = validate_dir(tmp_path, tmp_path / "out", tracker=FakeTracker(masks))
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "fitted_g" in text and "drop.mp4" in text


def test_run_regression(tmp_path):
    metrics = run_regression(tmp_path / "reg")
    assert metrics["mode"] == "flight"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_physics_validation.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'velocv.validate.physics'`

- [ ] **Step 3: Implement `velocv/validate/physics.py`**

```python
"""Physics-validation harness: the README's headline numbers come from here.

Real clips: film drops/tosses, add a same-stem YAML sidecar (fps, box, frame,
dim, size_m, optional camera_yaml / known_speed_ms), run validate_dir().
Synthetic regression: run_regression() breaks loudly if the pipeline drifts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from velocv.core.ballistic import G
from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

ROW_KEYS = ("clip", "mode", "fitted_g_ms2", "fitted_g_error_pct",
            "launch_speed_ms", "speed_mean_ms", "known_speed_ms",
            "speed_error_pct", "warnings")


def validate_clip(video_path, config: dict, outdir, tracker=None) -> dict:
    cam = (CameraModel.from_yaml(config["camera_yaml"])
           if config.get("camera_yaml") else None)
    if cam is None:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        cam = CameraModel.estimated(w, h)
    res = run_pipeline(video_path, tuple(config["box"]), config.get("frame", 0),
                       config["fps"], cam, config.get("dim", "diameter"),
                       config.get("size_m"), "auto", outdir, tracker=tracker)
    m = res.metrics
    row = {"clip": Path(video_path).name, "mode": m["mode"],
           "fitted_g_ms2": m.get("fitted_g_ms2"),
           "fitted_g_error_pct": m.get("fitted_g_error_pct"),
           "launch_speed_ms": m.get("launch_speed_ms"),
           "speed_mean_ms": m.get("speed_mean_ms"),
           "known_speed_ms": config.get("known_speed_ms"),
           "speed_error_pct": None, "warnings": "; ".join(m["warnings"])}
    if config.get("known_speed_ms") and m.get("speed_mean_ms"):
        row["speed_error_pct"] = round(
            100.0 * abs(m["speed_mean_ms"] - config["known_speed_ms"])
            / config["known_speed_ms"], 2)
    return row


def validate_dir(clips_dir, outdir, tracker=None) -> Path:
    clips_dir, outdir = Path(clips_dir), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in sorted(clips_dir.glob("*.mp4")):
        sidecar = clip.with_suffix(".yaml")
        if not sidecar.exists():
            continue
        config = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
        rows.append(validate_clip(clip, config, outdir / clip.stem,
                                  tracker=tracker))

    lines = ["# VeloCV physics validation", "",
             "| " + " | ".join(ROW_KEYS) + " |",
             "|" + "---|" * len(ROW_KEYS)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in ROW_KEYS) + " |")
    report = outdir / "validation_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "validation.json").write_text(json.dumps(rows, indent=2),
                                            encoding="utf-8")
    return report


def run_regression(outdir) -> dict:
    """Synthetic end-to-end check with exact ground truth."""
    from velocv.tracking.base import FakeTracker
    from velocv.validate.synthetic import ballistic_trajectory, render_ball_clip

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cam = CameraModel(fx=900.0, fy=900.0, cx=480.0, cy=270.0,
                      width=960, height=540)
    fps, n = 120.0, 100
    times = np.arange(n) / fps
    v0 = np.array([2.0, -3.5, 0.5])
    traj = ballistic_trajectory(np.array([-0.8, 0.3, 3.0]), v0, times)
    clip = outdir / "regression_clip.mp4"
    masks = render_ball_clip(clip, cam, traj, 0.22, fps)

    res = run_pipeline(clip, (10, 10, 60, 60), 0, fps, cam, "diameter",
                       0.22, "auto", outdir, tracker=FakeTracker(masks))
    m = res.metrics
    speed_err = abs(m["launch_speed_ms"] - np.linalg.norm(v0)) / np.linalg.norm(v0)
    g_err = abs(m["fitted_g_ms2"] - G) / G
    assert m["mode"] == "flight", f"regression: expected flight, got {m['mode']}"
    assert speed_err < 0.05, f"regression: launch speed error {speed_err:.1%}"
    assert g_err < 0.10, f"regression: fitted-g error {g_err:.1%}"
    print(f"regression OK: speed err {speed_err:.2%}, g err {g_err:.2%}")
    return m
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_physics_validation.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add velocv/validate/physics.py tests/test_physics_validation.py
git commit -m "Add physics validation harness and synthetic regression check"
```

---

### Task 16: `ui/webapp.py` — Gradio web demo

**Files:**
- Create: `velocv/ui/webapp.py`, `app.py` (repo root — Hugging Face Spaces entry point)
- Test: `tests/test_webapp.py`

**Interfaces:**
- Consumes: `run_pipeline` (Task 13), `CameraModel.estimated` (Task 2).
- Produces:
  - `process(video_file: str, x: int, y: int, w: int, h: int, frame: int, fps: float, dim: str, size_m: float | None, tracker=None) -> tuple[str, dict]` — the pure callback: returns (annotated video path, metrics dict). Uses `CameraModel.estimated` from the clip's frame size (tier `estimated` — the demo tier), caps input at `MAX_FRAMES = 300` (raises `gr.Error`-compatible `ValueError` with a friendly message beyond that), writes to a temp results dir.
  - `build_app() -> gr.Blocks` — upload video; number inputs for box/frame/fps/size; dim dropdown; run button; outputs: annotated video player + metrics JSON view; a markdown intro explaining the capture protocol (true fps for slo-mo!) and the estimated-intrinsics accuracy note; sample pre-calibrated clip linked when present at `samples/`.
  - `app.py` (root): `from velocv.ui.webapp import build_app` / `build_app().launch()` — the file HF Spaces runs.

- [ ] **Step 1: Verify current Gradio API**

Fetch current docs with Context7 (`resolve-library-id` "gradio", then `query-docs` "Blocks video upload button click JSON output") and confirm `gr.Video`, `gr.Number`, `gr.Dropdown`, `gr.JSON`, `Blocks` wiring matches Step 3; adapt if the API moved.

- [ ] **Step 2: Write the failing test (callback only — no server)**

```python
# tests/test_webapp.py
import numpy as np
import pytest
from velocv.core.camera import CameraModel
from velocv.tracking.base import FakeTracker
from velocv.ui.webapp import MAX_FRAMES, process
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
```

- [ ] **Step 3: Implement `velocv/ui/webapp.py`**

```python
"""Gradio demo: upload a clip, get the annotated video + metrics back.
Runs at the 'estimated' calibration tier (visitors have no checkerboard)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2

from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

MAX_FRAMES = 300

INTRO = """# VeloCV — speed & acceleration from a single camera
Draw-a-box object tracking + physics fitting. **Slow-motion uploads:** enter
the TRUE capture fps (iPhone slo-mo files claim 30 fps; the real rate is
120/240). Results here use estimated camera intrinsics — accuracy is reduced
vs. a checkerboard-calibrated run (see README).
Clips are capped at 300 frames on this demo server."""


def process(video_file: str, x: int, y: int, w: int, h: int, frame: int,
            fps: float, dim: str, size_m: float | None, tracker=None):
    cap = cv2.VideoCapture(video_file)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n > MAX_FRAMES:
        raise ValueError(f"clip too long: {n} frames > {MAX_FRAMES} cap "
                         "on this demo server - trim and retry")
    cam = CameraModel.estimated(fw, fh)
    outdir = Path(tempfile.mkdtemp(prefix="velocv_"))
    res = run_pipeline(video_file, (int(x), int(y), int(w), int(h)),
                       int(frame), float(fps), cam, dim,
                       float(size_m) if size_m else None, "auto", outdir,
                       tracker=tracker)
    return str(res.annotated_video), res.metrics


def build_app():
    import gradio as gr

    with gr.Blocks(title="VeloCV") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="input clip")
                with gr.Row():
                    x = gr.Number(label="box x", value=0, precision=0)
                    y = gr.Number(label="box y", value=0, precision=0)
                    w = gr.Number(label="box w", value=50, precision=0)
                    h = gr.Number(label="box h", value=50, precision=0)
                frame = gr.Number(label="prompt frame", value=0, precision=0)
                fps = gr.Number(label="TRUE capture fps", value=30.0)
                dim = gr.Dropdown(["diameter", "height"], value="diameter",
                                  label="pose-stable dimension")
                size = gr.Number(label="real size (meters, blank = category "
                                 "average unavailable here)", value=0.22)
                run = gr.Button("Run")
            with gr.Column():
                out_video = gr.Video(label="annotated output")
                out_metrics = gr.JSON(label="metrics")
        run.click(fn=lambda *a: process(*a),
                  inputs=[video, x, y, w, h, frame, fps, dim, size],
                  outputs=[out_video, out_metrics])
    return demo
```

And `app.py` at repo root:

```python
from velocv.ui.webapp import build_app

build_app().launch()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_webapp.py -v`
Expected: 2 passed
Also smoke-launch locally: `python app.py` → Gradio serves on localhost; open it, confirm the form renders, Ctrl-C. (Full phone-browser test happens after HF Spaces deployment — manual step in Task 17.)

- [ ] **Step 5: Commit**

```bash
git add velocv/ui/webapp.py app.py tests/test_webapp.py
git commit -m "Add Gradio web demo with estimated-intrinsics tier and frame cap"
```

---

### Task 17: Real validation runs, demo media, README

This task is part real-world procedure (user records clips), part automation. Nothing here invents numbers: every figure in the README is read from `metrics.json` / `validation.json`.

**Files:**
- Create: `README.md`, `samples/` (real clips + sidecars), `results/` content (gitignored except curated media copied to `docs/media/`)
- Create: `docs/media/demo.gif`, `docs/media/` plots

**Interfaces:**
- Consumes: everything; `validate_dir` (Task 15).
- Produces: the public face of the repo.

- [ ] **Step 1: Record validation clips (user, with agent guidance)**

Capture protocol (also goes in README): stationary phone (lean it against something solid), slo-mo mode (note the TRUE fps from camera settings, e.g. 240), good daylight, plain-ish background. Record:
1. Three drop clips: ball held up, dropped straight down, ~2–4 m from camera, side-on.
2. Three toss clips: gentle underhand arc across the frame, side-on.
3. One toward-camera toss (the honest weak case — reported separately).
4. One walking clip: person walks a tape-measured 5.00 m, stopwatch timed (gives `known_speed_ms` for the sidecar).
5. One checkerboard calibration video in the SAME slo-mo mode: print a 9×6 checkerboard (24 mm squares), wave it slowly around the frame for ~30 s.
Also: one reference photo of the ball next to a credit card, flat-on → `python -m velocv size-ref` for the exact diameter.

- [ ] **Step 2: Calibrate and validate**

```bash
python -m velocv calibrate --video samples/checkerboard.mp4 --pattern 9x6 --square-mm 24 --out camera.yaml
```
Write a YAML sidecar per clip (fps, box, frame, dim, size_m, camera_yaml, known_speed_ms for the walk), then:
```bash
python -c "from velocv.validate.physics import validate_dir; validate_dir('samples', 'results/validation')"
```
Read `results/validation/validation_report.md`. Sanity-gate: fitted g within ±0.5 m/s² on drop/toss clips; if not, debug with the systematic-debugging skill before writing any README numbers.

- [ ] **Step 3: Generate demo media**

Pick the best toss clip's annotated output and convert to GIF (ffmpeg two-pass palette for quality):
```bash
ffmpeg -i results/validation/<clip>/annotated.mp4 -vf "fps=15,scale=640:-1:flags=lanczos,palettegen" docs/media/palette.png
ffmpeg -i results/validation/<clip>/annotated.mp4 -i docs/media/palette.png -filter_complex "fps=15,scale=640:-1:flags=lanczos[x];[x][1:v]paletteuse" docs/media/demo.gif
```
Copy `velocity.png` / `residuals.png` from the same run into `docs/media/`. Delete `docs/media/palette.png`.

- [ ] **Step 4: Write README.md**

Structure (all numbers pasted from `validation.json`, cite which clip):
1. Title + one-line pitch + demo GIF.
2. Badges: Python version, MIT license, link to HF Spaces demo (added in Step 5).
3. "How it works" — plain-language walk through the pipeline diagram from the spec: SAM2 tracking, pinhole camera, two modes, why gravity provides scale in flight mode, why depth is the noisy axis (σ_Z/Z ≈ σ_d/d).
4. "Validation — real numbers": table from `validation_report.md` (fitted g per clip vs 9.81, walk-clip speed vs tape-measure truth, toward-camera clip reported separately and honestly).
5. Quick start: install, calibrate, size-ref, run — exact commands.
6. Capture protocol (incl. the slo-mo TRUE-fps warning).
7. Stated limitations — copy the spec's list verbatim.
8. Tech stack + license.

- [ ] **Step 5: Deploy web demo to Hugging Face Spaces (manual + verify)**

Create a Space (Gradio SDK, CPU basic), push `app.py`, `velocv/`, `requirements.txt`, one small sample clip. Open the Space URL from a phone browser and run the sample end-to-end. Paste the URL into the README badge/link. If the free tier's cold start or runtime is unacceptable, note it in the README rather than hiding it.

- [ ] **Step 6: Final verification + commit**

```bash
pytest -m "not slow"          # all green
python -c "from velocv.validate.physics import run_regression; run_regression('results/regression')"
git add README.md docs/media samples/*.yaml
git commit -m "Add README with real validation numbers and demo media"
```
(Large .mp4 samples stay out of git per .gitignore; sidecars and curated media go in. Verify with `git status` that no large binaries were staged.)

---

## Execution notes

- Task order is dependency order; Tasks 2–8 are pure-math and can be reviewed strictly by their tests. Task 10 (SAM2) and Task 17 (real recordings) are the two tasks with real-world friction — budget review time there.
- After every task: `pytest -m "not slow"` must be fully green before commit.
- The implementer for each task sees only that task: the **Interfaces** blocks are authoritative for cross-task names and signatures.

