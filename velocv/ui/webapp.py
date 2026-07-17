"""Gradio demo: upload a clip, get the annotated video + metrics back.
Runs at the 'estimated' calibration tier (visitors have no checkerboard)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2

from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

MAX_FRAMES = 300

SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "samples"

INTRO = """# VeloCV — speed & acceleration from a single camera
Draw-a-box object tracking + physics fitting. **Slow-motion uploads:** enter
the TRUE capture fps (iPhone slo-mo files claim 30 fps; the real rate is
120/240). Results here use estimated camera intrinsics — accuracy is reduced
vs. a checkerboard-calibrated run (see README).
Clips are capped at 300 frames on this demo server."""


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
                with gr.Row():
                    x = gr.Number(label="box x", value=0, precision=0)
                    y = gr.Number(label="box y", value=0, precision=0)
                    w = gr.Number(label="box w", value=50, precision=0)
                    h = gr.Number(label="box h", value=50, precision=0)
                frame = gr.Number(label="prompt frame", value=0, precision=0)
                fps = gr.Number(label="TRUE capture fps", value=30.0)
                dim = gr.Dropdown(["diameter", "height"], value="diameter",
                                  label="pose-stable dimension")
                size = gr.Number(label="real size (meters, blank = category "
                                 "average unavailable here)", value=0.22)
                run = gr.Button("Run")
            with gr.Column():
                out_video = gr.Video(label="annotated output")
                out_metrics = gr.JSON(label="metrics")
        run.click(fn=lambda *a: process(*a),
                  inputs=[video, x, y, w, h, frame, fps, dim, size],
                  outputs=[out_video, out_metrics])
    return demo
