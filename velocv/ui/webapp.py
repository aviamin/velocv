"""Gradio demo: upload a clip, get the annotated video + metrics back.
Runs at the 'estimated' calibration tier (visitors have no checkerboard)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

MAX_FRAMES = 300

SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "samples"

INTRO = """# VeloCV — speed & acceleration from a single camera
Drag a box around the object on the frame shown below. **Slow-motion
uploads:** enter the TRUE capture fps (iPhone slo-mo files claim 30 fps; the
real rate is 120/240). Results here use estimated camera intrinsics —
accuracy is reduced vs. a checkerboard-calibrated run (see README). Clips
are capped at 300 frames on this demo server."""


def extract_frame(video_file: str, frame_idx: int) -> np.ndarray:
    """Read one frame from a video file as an RGB array for the annotator."""
    cap = cv2.VideoCapture(video_file)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"could not read frame {frame_idx} from clip")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def box_from_annotation(annotation: dict | None) -> tuple[int, int, int, int]:
    """Convert the annotator's single drawn box to (x, y, w, h)."""
    if not annotation or not annotation.get("boxes"):
        raise ValueError("draw a box around the object on the frame first")
    box = annotation["boxes"][0]
    x, y = int(box["xmin"]), int(box["ymin"])
    w, h = int(box["xmax"]) - x, int(box["ymax"]) - y
    if w <= 0 or h <= 0:
        raise ValueError("drawn box has zero size - draw it again")
    return x, y, w, h


def process(video_file: str, x: int, y: int, w: int, h: int, frame: int,
            fps: float, dim: str, size_m: float | None, tracker=None):
    cap = cv2.VideoCapture(video_file)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n > MAX_FRAMES:
        raise ValueError(f"clip too long: {n} frames > {MAX_FRAMES} cap "
                         "on this demo server - trim and retry")
    cam = CameraModel.estimated(fw, fh)
    outdir = Path(tempfile.mkdtemp(prefix="velocv_"))
    res = run_pipeline(video_file, (int(x), int(y), int(w), int(h)),
                       int(frame), float(fps), cam, dim,
                       float(size_m) if size_m else None, "auto", outdir,
                       tracker=tracker)
    return str(res.annotated_video), res.metrics


def build_app():
    import gradio as gr
    from gradio_image_annotation import image_annotator

    with gr.Blocks(title="VeloCV") as demo:
        gr.Markdown(INTRO)
        sample_clips = sorted(SAMPLE_DIR.glob("*.mp4")) if SAMPLE_DIR.is_dir() else []
        if sample_clips:
            names = ", ".join(f"`{p.name}`" for p in sample_clips)
            gr.Markdown(f"Sample pre-calibrated clip(s) available in "
                        f"`samples/`: {names}")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="input clip")
                frame = gr.Number(label="prompt frame (which frame to draw "
                                   "the box on)", value=0, precision=0)
                annotator = image_annotator(
                    label="drag a box around the object",
                    single_box=True, disable_edit_boxes=True)
                fps = gr.Number(label="TRUE capture fps", value=30.0)
                dim = gr.Dropdown(["diameter", "height"], value="diameter",
                                  label="pose-stable dimension")
                size = gr.Number(label="real size (meters, blank = category "
                                 "average unavailable here)", value=0.22)
                run = gr.Button("Run")
            with gr.Column():
                out_video = gr.Video(label="annotated output")
                out_metrics = gr.JSON(label="metrics")

        def load_frame(video_file, frame_idx):
            if not video_file:
                return None
            return {"image": extract_frame(video_file, int(frame_idx)),
                    "boxes": []}

        video.change(load_frame, inputs=[video, frame], outputs=annotator)
        frame.change(load_frame, inputs=[video, frame], outputs=annotator)

        def run_click(video_file, annotation, frame_idx, fps_v, dim_v, size_v):
            x, y, w, h = box_from_annotation(annotation)
            return process(video_file, x, y, w, h, frame_idx, fps_v, dim_v,
                           size_v)

        run.click(fn=run_click,
                  inputs=[video, annotator, frame, fps, dim, size],
                  outputs=[out_video, out_metrics])
    return demo
