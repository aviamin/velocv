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
