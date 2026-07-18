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
from velocv.core.measure import measure_mask, reject_size_outliers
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
    # fit_flight solves p0/v0 in a frame where t=0 is the FIRST timestamp it
    # was given (it internally computes t0 = times - times[0]); FlightFit's
    # positions()/velocities() don't re-derive that offset, they just apply
    # p0 + v0*t literally. So callers must re-zero the same way before
    # evaluating, or every sample gets shifted by g_vec * times[0] -- small
    # when the segment starts near frame 0, but wrong in general (e.g. a
    # flight segment found in the middle of a longer recording).
    abs_times = np.asarray(times, dtype=float)
    t_rel = abs_times - abs_times[0]
    vel = fit.velocities(t_rel)
    return Kinematics(t=abs_times, pos=fit.positions(t_rel), vel=vel,
                      acc=np.tile(fit.g_vec, (len(abs_times), 1)),
                      speed=np.linalg.norm(vel, axis=1),
                      frame_idx=np.asarray(frame_idx), mode="flight")


def _extend_segment(times, uv, camera: CameraModel, s: int, e: int, n: int,
                    resid_thresh_px: float = 2.0) -> tuple[int, int]:
    """Grow a `find_flight_segments` seed outward, one frame at a time,
    while a centroid-only fit over the wider span still reprojects cleanly.

    `find_flight_segments` only ever marks a window's CENTER third as
    "confirmed" (see its docstring), so a single continuous flight that
    starts at frame 0 of the recording structurally can never have its
    first ~window/2 frames included in the returned segment -- there is no
    window fully to their left to confirm them, even though they are
    genuinely part of the same arc. Left uncorrected, this systematically
    biases the fitted launch velocity (it becomes the velocity at the
    segment's trimmed start, sampled up to ~half a window late, not the
    true launch instant). Expanding while the fit quality holds recovers
    the true extent of the arc instead of just the algorithm's confirmed
    core.
    """
    def rms(a, b):
        try:
            return fit_flight(times[a:b], uv[a:b], camera).residual_rms_px
        except Exception:
            return None

    while s > 0:
        r = rms(s - 1, e)
        if r is not None and r < resid_thresh_px:
            s -= 1
        else:
            break
    while e < n:
        r = rms(s, e + 1)
        if r is not None and r < resid_thresh_px:
            e += 1
        else:
            break
    return s, e


def run_pipeline(video_path, box, prompt_frame_idx, capture_fps,
                 camera: CameraModel, dim_type: str, size_m: float | None,
                 mode: str, outdir, tracker=None, on_frame=None
                 ) -> PipelineResult:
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
    masks = tracker.track(frames, box, prompt_frame_idx, on_frame=on_frame)

    obs = reject_size_outliers([measure_mask(m, i, dim=dim_type)
                               for i, m in enumerate(masks)])
    good = [o for o in obs if o.ok]
    if any("size_glitch" in o.flags for o in obs):
        warnings.append("rejected frame(s) with an implausible abrupt size "
                        "change (likely a tracking artifact)")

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

    if mode in ("auto", "flight"):
        segments = find_flight_segments(times, uv, camera) if len(good) >= 12 else []
        if segments:
            s, e = max(segments, key=lambda se: se[1] - se[0])
            s, e = _extend_segment(times, uv, camera, s, e, len(good))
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
