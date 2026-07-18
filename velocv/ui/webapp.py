"""Gradio demo: upload a clip, get the annotated video + metrics back.
Runs at the 'estimated' calibration tier (visitors have no checkerboard)."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from velocv.core.camera import CameraModel
from velocv.pipeline import run_pipeline

# SAM2-tiny is CPU-bound at ~2s/frame on a CPU-only server regardless of
# input resolution (it always resizes to a fixed 1024x1024 internally).
# Capped at 120 frames so a CPU deployment's worst case stays under ~5
# minutes instead of the ~10+ minutes a 300-frame clip would take (a GPU
# deployment finishes 120 frames in a few seconds either way).
MAX_FRAMES = 120

SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "samples"

_tracker = None


def _get_tracker():
    """Load the SAM2 model once and reuse it across requests. Loading it
    fresh on every Run click (the original bug here) wasted ~7-10s per run
    for no benefit since the model is stateless between calls."""
    global _tracker
    if _tracker is None:
        from velocv.tracking.sam2_tracker import Sam2Tracker
        _tracker = Sam2Tracker()
    return _tracker


_yolo_predict = None


def _get_yolo_predict():
    """Same caching reasoning as _get_tracker(), for the YOLO category
    classifier used by detect_category()."""
    global _yolo_predict
    if _yolo_predict is None:
        from velocv.tracking.classify import _yolo_predict_fn
        _yolo_predict = _yolo_predict_fn()
    return _yolo_predict

INTRO = """# 🎯 VeloCV
### Real-world speed & acceleration from a single camera — no calibration needed

Upload a clip of anything in motion, drag a box around it once, and VeloCV
tracks its exact outline frame-by-frame (via Meta's SAM2) and fits the
physics to report real speed and acceleration."""

NOTES = """
- **Uploading a `.mov`?** It's automatically re-encoded right after upload
  so the preview plays in-browser (iPhone clips use HEVC, which Chrome/Edge
  can't decode in a `<video>` tag) — this adds a couple of seconds before
  the preview appears, that's normal.
- **Processing time depends on the server this is running on** — on CPU,
  SAM2 takes roughly 2 seconds *per frame* independent of your video's
  resolution; on GPU it's closer to real-time. Clips are capped at 120
  frames (~4s at 30fps) to keep the worst case bounded. The annotated
  video below will autoplay once it's done.
- **Accuracy here is directional, not precise** by default — this demo
  uses estimated camera intrinsics (no checkerboard calibration) unless
  you attach a `camera.yaml` below. Ran `velocv calibrate` on this same
  phone/zoom before? Upload that file for the calibrated-tier accuracy
  documented in the README. It must be from the exact same lens/zoom
  setting as this clip, or the numbers come out wrong, not just less
  precise — a resolution mismatch is refused with an explanation rather
  than silently producing bad results.
"""

PROCESSING_MSG = ("### ⏳ Tracking the object and fitting the physics...\n"
                  "This runs on CPU and can take 1-3 minutes for a short clip.")


def ensure_browser_playable(video_file: str) -> str:
    """Re-encode to H.264 into a new temp file so the browser can actually
    preview it, regardless of source codec. iPhone .mov clips are HEVC,
    which Chrome/Edge won't decode in a <video> tag -- the upload itself is
    fine (OpenCV/ffmpeg read HEVC fine server-side, which is why tracking
    still worked even though the preview looked black), only the in-browser
    preview needs this."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_path = tempfile.mktemp(suffix=".mp4")
    subprocess.run([ffmpeg, "-y", "-i", str(video_file), "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-an", out_path],
                  check=True, capture_output=True)
    return out_path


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


def preview_mask(video_file: str, annotation: dict | None, frame_idx: int,
                 tracker=None) -> np.ndarray:
    """Run SAM2 on just the prompt frame (~2-3s, vs. minutes for the full
    clip) so the user can confirm it grabbed the right object before
    committing to the full multi-frame tracking run."""
    x, y, w, h = box_from_annotation(annotation)
    frame_rgb = extract_frame(video_file, frame_idx)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    mask = (tracker or _get_tracker()).track([frame_bgr], (x, y, w, h), 0)[0]
    if not mask.any():
        raise ValueError("SAM2 didn't find anything in that box - try "
                         "adjusting it or picking a different frame")
    overlay = frame_rgb.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 220, 0), 3)
    return overlay


def detect_category(video_file: str, annotation: dict | None, frame_idx: int,
                    predict_fn=None):
    """Guess the tracked object's category from the drawn box (YOLO, a
    single cheap forward pass) so the UI can show what it thinks you're
    tracking and suggest a real-world size instead of leaving it blank.
    Already existed for the CLI (tracking/classify.py) but was never wired
    into the web demo. Never invents a size for an unrecognized category --
    that's classify_box's existing contract, unchanged here."""
    from velocv.tracking.classify import classify_box
    x, y, w, h = box_from_annotation(annotation)
    frame_rgb = extract_frame(video_file, frame_idx)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return classify_box(frame_bgr, (x, y, w, h), predict_fn=predict_fn)


def format_summary(metrics: dict) -> str:
    """Human-readable Markdown summary of a metrics dict (raw JSON stays
    available separately for anyone who wants the exact numbers)."""
    lines = [f"### Results — {metrics['mode']} mode, {metrics['tier']} tier",
             f"Tracked **{metrics['n_frames_used']}** frames at "
             f"{metrics['capture_fps']:g} fps."]

    if "speed_mean_ms" in metrics:
        lines.append(f"- **Mean speed:** {metrics['speed_mean_ms']:.2f} m/s "
                     f"({metrics['speed_mean_kmh']:.1f} km/h)")
        lines.append(f"- **Max speed:** {metrics['speed_max_ms']:.2f} m/s")

    if "launch_speed_ms" in metrics:
        lines.append(f"- **Launch speed:** {metrics['launch_speed_ms']:.2f} m/s "
                     f"at {metrics['launch_angle_deg']:.1f}°")
    if "fitted_g_ms2" in metrics:
        lines.append(f"- **Fitted gravity:** {metrics['fitted_g_ms2']:.2f} m/s² "
                     f"({metrics['fitted_g_error_pct']:.1f}% from 9.81 m/s²)")

    if metrics.get("warnings"):
        lines.append("\n**Warnings:**")
        for warning in metrics["warnings"]:
            lines.append(f"- ⚠️ {warning}")

    return "\n".join(lines)


def process(video_file: str, x: int, y: int, w: int, h: int, frame: int,
            fps: float, dim: str, size_m: float | None, tracker=None,
            on_frame=None, camera_yaml: str | None = None):
    cap = cv2.VideoCapture(video_file)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n > MAX_FRAMES:
        raise ValueError(f"clip too long: {n} frames > {MAX_FRAMES} cap "
                         "on this demo server - trim and retry")
    if camera_yaml:
        cam = CameraModel.from_yaml(camera_yaml)
        if (cam.width, cam.height) != (fw, fh):
            raise ValueError(
                f"camera.yaml was calibrated at {cam.width}x{cam.height} but "
                f"this clip is {fw}x{fh} - record with the same zoom/lens "
                "settings as the calibration video, or remove camera.yaml to "
                "use estimated intrinsics for this clip")
    else:
        cam = CameraModel.estimated(fw, fh)
    outdir = Path(tempfile.mkdtemp(prefix="velocv_"))
    res = run_pipeline(video_file, (int(x), int(y), int(w), int(h)),
                       int(frame), float(fps), cam, dim,
                       float(size_m) if size_m else None, "auto", outdir,
                       tracker=tracker or _get_tracker(), on_frame=on_frame)
    return str(res.annotated_video), res.metrics


def build_app():
    import gradio as gr
    from gradio_image_annotation import image_annotator

    with gr.Blocks(title="VeloCV") as demo:
        gr.Markdown(INTRO)
        sample_clips = sorted(SAMPLE_DIR.glob("*.mp4")) if SAMPLE_DIR.is_dir() else []
        if sample_clips:
            names = ", ".join(f"`{p.name}`" for p in sample_clips)
            gr.Markdown(f"**Try a sample clip:** {names} (in the `samples/` "
                        f"folder, or drag your own below)")

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### 1. Upload a clip")
                video = gr.Video(label="input clip")
                frame = gr.Number(label="prompt frame (which frame to draw "
                                   "the box on — change this if the object "
                                   "isn't visible in frame 0)", value=0,
                                   precision=0)

                gr.Markdown("#### 2. Drag a box around the object")
                annotator = image_annotator(
                    label="SAM2 will track whatever you box here",
                    single_box=True, disable_edit_boxes=True)
                preview_btn = gr.Button("👁 Preview (check SAM2 got the "
                                       "right object — takes a few seconds)")
                preview_out = gr.Image(label="preview: SAM2's mask on this "
                                       "frame", visible=False, interactive=False)
                category_out = gr.Markdown()

                gr.Markdown("#### 3. Capture details")
                fps = gr.Number(label="TRUE capture fps", value=30.0)
                dim = gr.Dropdown(["diameter", "height"], value="diameter",
                                  label="pose-stable dimension")
                size = gr.Number(label="real size (meters, blank = category "
                                 "average unavailable here)", value=0.22)
                camera_yaml = gr.File(label="camera.yaml (optional — from "
                                     "`velocv calibrate`; must be the same "
                                     "phone/zoom as this clip. Leave blank "
                                     "for the estimated tier)",
                                     file_types=[".yaml", ".yml"])

                run = gr.Button("▶ Run", variant="primary")
                status = gr.Markdown(visible=False)

                with gr.Accordion("Notes / known quirks", open=False):
                    gr.Markdown(NOTES)

            with gr.Column():
                gr.Markdown("#### Results")
                out_video = gr.Video(label="annotated output", autoplay=True,
                                     loop=True)
                out_summary = gr.Markdown()
                with gr.Accordion("Raw metrics (JSON)", open=False):
                    out_metrics = gr.JSON(label="metrics")

        def load_frame(video_file, frame_idx):
            if not video_file:
                return None
            return {"image": extract_frame(video_file, int(frame_idx)),
                    "boxes": []}

        def transcode_and_load(video_file, frame_idx):
            # Bound to .upload() (fires only on a genuine user upload), not
            # .change() -- this handler replaces `video`'s own value with
            # the transcoded copy, and .change() alone would re-fire itself
            # on that update. .upload() only dispatches from real frontend
            # uploads, so updating video's value here can't loop.
            if not video_file:
                return None, None
            transcoded = ensure_browser_playable(video_file)
            return transcoded, {"image": extract_frame(transcoded, int(frame_idx)),
                                "boxes": []}

        video.change(lambda v: None if not v else gr.skip(), inputs=video,
                    outputs=annotator)
        video.upload(transcode_and_load, inputs=[video, frame],
                    outputs=[video, annotator])
        frame.change(load_frame, inputs=[video, frame], outputs=annotator)

        def preview_click(video_file, annotation, frame_idx):
            try:
                img = preview_mask(video_file, annotation, int(frame_idx))
                cat = detect_category(video_file, annotation, int(frame_idx),
                                      predict_fn=_get_yolo_predict())
                if cat.default_size_m is not None:
                    cat_msg = (f"🏷️ Looks like a **{cat.name}** "
                              f"({cat.confidence:.0%} confidence) — "
                              f"suggested **{cat.dim_type}**: "
                              f"**{cat.default_size_m} m** (edit below if wrong)")
                    dim_v, size_v = gr.update(value=cat.dim_type), \
                        gr.update(value=cat.default_size_m)
                else:
                    cat_msg = (f"🏷️ Looks like a **{cat.name}** "
                              f"({cat.confidence:.0%} confidence) — no known "
                              "default size for this category, set it "
                              "manually below")
                    dim_v, size_v = gr.update(), gr.update()
                return gr.update(value=img, visible=True), \
                    gr.update(visible=False), cat_msg, dim_v, size_v
            except Exception as e:
                return gr.update(visible=False), \
                    gr.update(value=f"### ⚠️ {e}", visible=True), "", \
                    gr.update(), gr.update()

        preview_btn.click(fn=preview_click, inputs=[video, annotator, frame],
                          outputs=[preview_out, status, category_out, dim, size])

        def run_click(video_file, annotation, frame_idx, fps_v, dim_v, size_v,
                     camera_yaml_v, progress=gr.Progress()):
            # Caught here (rather than left to raise) so the "processing..."
            # status always clears - a raised exception would stop this
            # chained event before the status-hiding step ran, leaving a
            # stale "still processing" message on screen after a failure.
            try:
                x, y, w, h = box_from_annotation(annotation)

                def on_frame(done, total):
                    progress((done, total), desc=f"Tracking frame {done}/{total}")

                out_path, metrics = process(video_file, x, y, w, h, frame_idx,
                                            fps_v, dim_v, size_v,
                                            on_frame=on_frame,
                                            camera_yaml=camera_yaml_v)
                return out_path, format_summary(metrics), metrics, \
                    gr.update(visible=False)
            except Exception as e:
                return None, f"### ⚠️ {e}", None, gr.update(visible=False)

        run.click(fn=lambda: gr.update(value=PROCESSING_MSG, visible=True),
                 outputs=status, queue=False
        ).then(fn=run_click,
               inputs=[video, annotator, frame, fps, dim, size, camera_yaml],
               outputs=[out_video, out_summary, out_metrics, status])
    return demo
