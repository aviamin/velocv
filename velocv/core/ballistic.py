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


MAX_PLAUSIBLE_SPEED_MPS = 150.0   # generous ceiling for vehicles/sports projectiles
MAX_PLAUSIBLE_DEPTH_M = 200.0     # generous ceiling for in-frame scene depth


def find_flight_segments(times: np.ndarray, uv: np.ndarray, camera: CameraModel,
                         min_len: int = 12, window: int = 15, stride: int = 5,
                         resid_thresh_px: float = 2.0) -> list[tuple[int, int]]:
    """Find index ranges consistent with a single ballistic arc.

    RANSAC-flavored sliding window: each window is fit centroid-only with g
    fixed, and its pass/fail verdict is attributed only to its *center*
    third (width = stride, the default window=3*stride) rather than its
    whole span. Attributing the verdict to the full window instead of just
    its core is what naive sliding-window marking gets wrong here: with
    window and stride both dividing evenly into a real discontinuity's
    position, a window ending exactly at the boundary and another starting
    exactly at it can each independently pass (neither one spans the
    discontinuity), leaving *zero* gap between two OR-marked "consistent"
    stretches even though every window that actually straddles the
    discontinuity fails outright. Center-third attribution avoids this: any
    window whose span crosses the discontinuity has that discontinuity
    within one stride of its center, so its (failing) verdict lands on
    frames near the true boundary regardless of grid alignment, while
    windows safely inside a single phase still get their core marked from
    their own (passing) verdict. Maximal consistent runs of >= min_len are
    returned as (start, end) half-open ranges.

    A near-static 2D track (e.g. a held/still phase) is a separate
    degenerate case for a centroid-only fit: without size observations to
    anchor scale, the optimizer can "explain" zero apparent motion by moving
    the point along the camera's viewing ray in depth (where reprojection
    barely changes) fast enough to counteract the fixed gravity term, at
    absurd, physically implausible speed/depth. Such fits reproject with
    tiny residual despite not being real ballistic motion, so passing
    windows are additionally sanity-checked against loose physical bounds
    before being trusted -- this is what keeps a held/static phase from
    being folded into a neighboring real flight segment.
    """
    n = len(times)
    if n < window:
        return []
    consistent = np.zeros(n, dtype=bool)
    covered = np.zeros(n, dtype=bool)
    core_half = max(0, (window - stride) // 2)
    for s in range(0, n - window + 1, stride):
        e = s + window
        try:
            fit = fit_flight(times[s:e], uv[s:e], camera)
            ok = fit.residual_rms_px < resid_thresh_px
            if ok:
                depth = fit.positions(times[s:e] - times[s])[:, 2]
                if fit.launch_speed > MAX_PLAUSIBLE_SPEED_MPS:
                    ok = False
                elif depth.min() <= 0 or depth.max() > MAX_PLAUSIBLE_DEPTH_M:
                    ok = False
        except Exception:
            ok = False
        cs = s + core_half
        ce = min(e, cs + max(1, stride))
        covered[cs:ce] = True
        consistent[cs:ce] = ok

    segments: list[tuple[int, int]] = []
    start = None
    for i in range(n + 1):
        on = i < n and consistent[i] and covered[i]
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_len:
                segments.append((start, i))
            start = None
    return segments
