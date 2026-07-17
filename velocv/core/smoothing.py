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
MIN_WINDOW = 7
MAX_WINDOW = 31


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
    """Odd Savitzky-Golay window: ~quarter second of frames, clamped to
    [MIN_WINDOW, MAX_WINDOW] and to n_samples, always odd and > POLYORDER."""
    w = int(round(fps * 0.25))  # ~quarter second of context
    w = max(MIN_WINDOW, min(MAX_WINDOW, w))
    if w % 2 == 0:
        w += 1

    # clamp to the number of available samples (must remain odd)
    max_allowed = n_samples if n_samples % 2 == 1 else n_samples - 1
    w = min(w, max_allowed)

    # must stay strictly greater than polyorder, and odd
    floor = POLYORDER + 1 if (POLYORDER + 1) % 2 == 1 else POLYORDER + 2
    w = max(w, floor)
    if w % 2 == 0:
        w += 1
    return w


def general_kinematics(observations: list[Observation], camera: CameraModel,
                       real_size_m: float, capture_fps: float) -> Kinematics:
    good = [o for o in observations if o.ok and o.centroid is not None and o.size_px]
    if len(good) < MIN_FRAMES:
        raise ValueError(f"need >= {MIN_FRAMES} usable frames, got {len(good)}")

    frame_idx = np.array([o.frame_idx for o in good])
    t = frame_idx / capture_fps
    dt = 1.0 / capture_fps
    uv = camera.undistort_points(np.array([o.centroid for o in good]))
    size_px = np.array([o.size_px for o in good], dtype=float)

    w = pick_window(len(good), capture_fps)

    # Step 1: smooth the apparent SIZE signal first -- raw per-frame depth
    # (which is derived from size) is far too noisy to differentiate directly.
    size_smooth = savgol_filter(size_px, w, POLYORDER)

    # Step 2: convert the smoothed size to depth via the pinhole relation.
    Z = camera.f * real_size_m / size_smooth

    # Step 3: back-project to 3D using the (already-smoothed) depth.
    pos_raw = camera.backproject(uv, Z)

    # Step 4: smooth per-axis for position/velocity/acceleration.
    pos = np.empty_like(pos_raw)
    vel = np.empty_like(pos_raw)
    acc = np.empty_like(pos_raw)
    for ax in range(3):
        pos[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER)
        vel[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER, deriv=1, delta=dt)
        acc[:, ax] = savgol_filter(pos_raw[:, ax], w, POLYORDER, deriv=2, delta=dt)

    return Kinematics(t=t, pos=pos, vel=vel, acc=acc,
                      speed=np.linalg.norm(vel, axis=1), frame_idx=frame_idx)
