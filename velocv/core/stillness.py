"""Camera-motion guard: if the background moves, the camera moved, and
real-world units are refused rather than silently wrong."""
from __future__ import annotations

import cv2
import numpy as np

# Margin (px) dilated onto the object mask before it is inverted into a
# background-candidate mask. Lossy video codecs (and real motion blur) leave
# ringing/smear right at the object's edge; those pixels move WITH the
# foreground object, not the background, so a bare `~mask` lets them leak in
# as false "background" corners and reports camera motion that isn't there.
_MASK_MARGIN_PX = 15


def camera_moving(frames, masks, thresh_px: float = 2.0,
                  sample_stride: int = 5) -> bool:
    kernel = np.ones((2 * _MASK_MARGIN_PX + 1, 2 * _MASK_MARGIN_PX + 1), np.uint8)
    displacements = []
    for i in range(0, len(frames) - sample_stride, sample_stride):
        g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(frames[i + sample_stride], cv2.COLOR_BGR2GRAY)
        if i < len(masks):
            dilated = cv2.dilate(masks[i].astype(np.uint8), kernel)
            bg = (~dilated.astype(bool)).astype(np.uint8)
        else:
            bg = None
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
