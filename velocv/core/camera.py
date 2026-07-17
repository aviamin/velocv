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
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5), compare=False)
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
