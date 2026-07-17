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
    try:
        ret, K, dist, _, _ = cv2.calibrateCamera(
            obj_points, img_points, tuple(image_size), None, None)
    except cv2.error as e:
        raise ValueError(f"cv2.calibrateCamera failed: {e}") from e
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
