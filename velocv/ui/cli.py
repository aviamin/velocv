"""CLI: python -m velocv run|calibrate|size-ref."""
from __future__ import annotations

import argparse
import sys

import cv2

from velocv.core.calibration import (CREDIT_CARD_WIDTH_M, QUARTER_DIAMETER_M,
                                     calibrate_from_video, size_from_reference)
from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline


def _make_tracker():
    from velocv.tracking.sam2_tracker import Sam2Tracker
    return Sam2Tracker()


def _video_size(path):
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _read_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} from {path}")
    return frame


def _cmd_run(a) -> int:
    if a.camera:
        cam = CameraModel.from_yaml(a.camera)
    else:
        w, h = _video_size(a.video)
        cam = CameraModel.estimated(w, h, a.hfov)
        print(f"[velocv] no camera.yaml: using ESTIMATED intrinsics "
              f"(hfov {a.hfov} deg) - accuracy reduced")

    if a.select:
        if a.box:
            print("[velocv] both --box and --select given; using --select "
                  "and ignoring --box", file=sys.stderr)
        frame = _read_frame(a.video, a.frame)
        x, y, w, h = cv2.selectROI("select object", frame)
        cv2.destroyAllWindows()
        box = (int(x), int(y), int(w), int(h))
    else:
        try:
            box = tuple(int(v) for v in a.box.split(","))
        except ValueError:
            print(f"[velocv] --box must be 'x,y,w,h' as integers, got "
                  f"{a.box!r}", file=sys.stderr)
            return 2
        if len(box) != 4:
            print(f"[velocv] --box must have exactly 4 values 'x,y,w,h', "
                  f"got {a.box!r}", file=sys.stderr)
            return 2

    dim, size = a.dim, a.size
    if dim is None or size is None:
        from velocv.tracking.classify import classify_box
        cat = classify_box(_read_frame(a.video, a.frame), box)
        print(f"[velocv] detected category: {cat.name} "
              f"(confidence {cat.confidence:.2f})")
        if dim is not None and dim != cat.dim_type and size is None:
            print(f"[velocv] --dim {dim} does not match detected category "
                  f"{cat.name!r}'s dimension ({cat.dim_type}); its default "
                  f"size ({cat.default_size_m} m) would be wrong for {dim}. "
                  f"Provide --size METERS explicitly.", file=sys.stderr)
            return 2
        dim = dim or cat.dim_type
        if size is None:
            if cat.default_size_m is None:
                print("[velocv] unknown category and no --size given; "
                      "provide --size METERS", file=sys.stderr)
                return 2
            size = cat.default_size_m
            print(f"[velocv] using category-average {dim} = {size} m "
                  f"(pass --size for the exact value: better accuracy)")

    res = run_pipeline(a.video, box, a.frame, a.fps, cam, dim, size,
                       a.mode, a.out, tracker=_make_tracker())
    print(f"[velocv] wrote {res.annotated_video}")
    for k, v in res.metrics.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_calibrate(a) -> int:
    pw, ph = (int(x) for x in a.pattern.split("x"))
    cam = calibrate_from_video(a.video, pattern=(pw, ph),
                               square_size_m=a.square_mm / 1000.0)
    cam.to_yaml(a.out)
    print(f"[velocv] wrote {a.out}: fx={cam.fx:.1f} fy={cam.fy:.1f}")
    return 0


def _cmd_size_ref(a) -> int:
    ref_m = {"card": CREDIT_CARD_WIDTH_M, "quarter": QUARTER_DIAMETER_M}.get(
        a.reference)
    if ref_m is None:
        try:
            ref_m = float(a.reference)
        except ValueError:
            print(f"[velocv] --reference must be 'card', 'quarter', or a "
                  f"number of meters, got {a.reference!r}", file=sys.stderr)
            return 2
    size = size_from_reference(a.object_px, a.reference_px, ref_m)
    print(f"object size: {size:.4f} m")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="velocv")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="track an object and overlay speed/accel")
    r.add_argument("--video", required=True)
    r.add_argument("--box", help="x,y,w,h on the prompt frame")
    r.add_argument("--select", action="store_true",
                   help="draw the box interactively instead of --box")
    r.add_argument("--frame", type=int, default=0)
    r.add_argument("--fps", type=float, required=True,
                   help="TRUE capture fps (slo-mo files lie; see README)")
    r.add_argument("--camera", help="camera.yaml from calibrate")
    r.add_argument("--hfov", type=float, default=68.0)
    r.add_argument("--dim", choices=["diameter", "height"])
    r.add_argument("--size", type=float, help="real size in meters")
    r.add_argument("--mode", choices=["auto", "flight", "general"],
                   default="auto")
    r.add_argument("--out", default="results")
    r.set_defaults(fn=_cmd_run)

    c = sub.add_parser("calibrate", help="checkerboard video -> camera.yaml")
    c.add_argument("--video", required=True)
    c.add_argument("--pattern", default="9x6")
    c.add_argument("--square-mm", type=float, default=24.0)
    c.add_argument("--out", default="camera.yaml")
    c.set_defaults(fn=_cmd_calibrate)

    s = sub.add_parser("size-ref", help="object size from reference photo pixels")
    s.add_argument("--object-px", type=float, required=True)
    s.add_argument("--reference-px", type=float, required=True)
    s.add_argument("--reference", required=True,
                   help="'card', 'quarter', or meters as a number")
    s.set_defaults(fn=_cmd_size_ref)

    a = p.parse_args(argv)
    if a.cmd == "run" and not a.select and not a.box:
        p.error("run needs --box or --select")
    return a.fn(a)
