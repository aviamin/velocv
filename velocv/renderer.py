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
