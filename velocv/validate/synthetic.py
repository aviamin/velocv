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
