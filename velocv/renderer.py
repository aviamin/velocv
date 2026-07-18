"""Annotated output video: mask outline, fading position trail, live HUD panel.

Written with imageio's libx264 encoder (not cv2.VideoWriter's mp4v) because
mp4v-tagged output is unplayable in browser <video> tags (Chrome/Edge only
decode H.264/VP9/AV1) even though OpenCV itself can read it back fine."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from velocv.core.smoothing import Kinematics

GREEN, WHITE, RED = (0, 220, 0), (240, 240, 240), (0, 0, 255)
ACCENT = (235, 190, 40)          # teal-ish (BGR) -- matches the web UI's theme
PANEL_BG = (18, 18, 18)
MARKER = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_W = 250


def _draw_hud_panel(frame: np.ndarray, lines: list[tuple[str, tuple, float, int]],
                    origin: tuple[int, int] = (12, 12), line_height: int = 26) -> None:
    """Semi-transparent dark panel behind the readout text so it stays
    legible over any background, with the primary metric (speed) emphasized
    over the secondary ones (accel, mode/tier)."""
    x0, y0 = origin
    h = line_height * len(lines) + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + PANEL_W, y0 + h), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, (text, color, scale, thick) in enumerate(lines):
        ty = y0 + 24 + i * line_height
        cv2.putText(frame, text, (x0 + 12, ty), FONT, scale, color, thick,
                   cv2.LINE_AA)


def _draw_trail(frame: np.ndarray, trail: list[tuple[int, int]]) -> None:
    """Fading history trail (older points smaller & dimmer) ending in a
    crosshair marker at the current position -- reads as "path so far
    leading to here", not an ambiguous string of identical dots."""
    n = len(trail)
    for i, p in enumerate(trail[:-1] if n > 1 else []):
        age = (n - 1 - i) / max(n - 1, 1)          # 0 = newest, 1 = oldest
        radius = max(2, int(6 * (1 - age)))
        alpha = 0.15 + 0.55 * (1 - age)
        overlay = frame.copy()
        cv2.circle(overlay, p, radius, ACCENT, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    if trail:
        cx, cy = trail[-1]
        cv2.circle(frame, (cx, cy), 9, MARKER, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, MARKER, -1, cv2.LINE_AA)
        for (x1, y1, x2, y2) in [(cx - 15, cy, cx - 6, cy),
                                 (cx + 6, cy, cx + 15, cy),
                                 (cx, cy - 15, cx, cy - 6),
                                 (cx, cy + 6, cx, cy + 15)]:
            cv2.line(frame, (x1, y1), (x2, y2), MARKER, 1, cv2.LINE_AA)


def render_video(video_path: str | Path, masks: list[np.ndarray],
                 kinematics: Kinematics | None, out_path: str | Path,
                 tier_label: str, warnings: list[str]) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # H.264/yuv420p needs even dimensions; trim a stray odd pixel if needed
    # rather than letting the encoder pad/resize (which would desync the
    # output size from the input and from the mask arrays).
    w, h = w - (w % 2), h - (h % 2)
    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=None)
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
        frame = frame[:h, :w]
        if idx < len(masks) and masks[idx].any():
            m8 = masks[idx].astype(np.uint8)
            contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, GREEN, 2, cv2.LINE_AA)
            mom = cv2.moments(m8, binaryImage=True)
            trail.append((int(mom["m10"] / mom["m00"]), int(mom["m01"] / mom["m00"])))
        _draw_trail(frame, list(trail))

        if idx in by_frame and kinematics is not None:
            i = by_frame[idx]
            sp = kinematics.speed[i]
            acc = float(np.linalg.norm(kinematics.acc[i]))
            lines = [(f"{sp:5.2f} m/s  ({sp * 3.6:5.1f} km/h)", ACCENT, 0.65, 2),
                     (f"accel  {acc:5.2f} m/s^2", WHITE, 0.5, 1),
                     (f"{kinematics.mode} | {tier_label}", WHITE, 0.45, 1)]
        else:
            lines = [("--  m/s", WHITE, 0.65, 2),
                     ("accel  -- m/s^2", WHITE, 0.5, 1),
                     (f"-- | {tier_label}", WHITE, 0.45, 1)]
        _draw_hud_panel(frame, lines)

        for k, warning in enumerate(warnings):
            cv2.putText(frame, warning, (12, h - 12 - 22 * k), FONT, 0.5, RED,
                       1, cv2.LINE_AA)

        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    writer.close()
