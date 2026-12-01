# VeloCV

Measure an object's real-world speed and acceleration from a single camera.

You select an object in one frame of a video. VeloCV tracks it through the clip, reconstructs its 3D motion, and overlays speed and acceleration on the video. For objects in free flight, such as a thrown or dropped ball, it fits a projectile model to the trajectory and compares the recovered gravity to 9.81 m/s², which gives a built-in accuracy check.

![demo](docs/media/demo.gif)

*A ball tossed in a hallway, filmed on an iPhone. The 9.81 m/s² shown on screen is the value assumed by the fit; the measured value for this clip is in the Results section.*

## Results

Four clips were recorded on an iPhone (camera calibrated with a checkerboard, 0.64 px reprojection error) and run through the same pipeline.

| Clip | Mode | Result | Error vs. 9.81 m/s² |
|---|---|---|---|
| semiarc_toss | Flight (projectile fit) | g = **8.95 m/s²**, launch speed 3.22 m/s, 1.42 px residual | **8.7%** |
| ball_drop | General (per-frame) | Mean acceleration **9.03 m/s²** (median 8.80) | **7.9%** mean / 10.3% median |
| straight_toss | General (per-frame) | Speed 5.03 → 0.31 → 4.51 m/s | no independent reference |
| arc_toss | General (per-frame) | Speed 4.75 → 0.74 → 4.17 m/s | no independent reference |

Both clips with a known reference land within about 9% of true gravity. The best-case estimate under ideal conditions was 2–5%. The gap comes mostly from motion blur, hand-thrown tosses, and an object size that was not measured precisely. The two clips without a reference still show the expected shape: speed falls to a minimum at the top of the arc and rises again on the way down.

**Projectile-fit residuals** (semiarc_toss): how closely the fitted 3D trajectory projects back onto the observed 2D track.

![residuals](docs/media/semiarc_residuals.png)

**Velocity over time**: semiarc_toss (flight mode) and ball_drop (general mode).

![velocity](docs/media/semiarc_velocity.png)
![ball drop velocity](docs/media/ball_drop_velocity.png)

### Issues found during testing

1. **Autofocus triggered the camera-motion check.** The pipeline refuses to report real-world units if the camera seems to move. The phone refocusing mid-clip on `ball_drop` set this off. I checked by tracking a fixed point on a doorframe, which returned to within 1 px of its start, so the camera had not moved. The override is recorded in that clip's warnings.
2. **SAM2 undersizes the mask on the last frame.** In 3 of the 4 clips, the final tracked frame before the object left the view or was caught had a mask that was too small. That made the object look farther away and produced impossible speed spikes (up to 104 m/s). Dropping that frame gives the clean curves above.

## How it works

```
video ──┬─> select the object with a box on one frame
        └─> YOLO suggests the category (person / car / ball / ...)
            and which dimension to measure
                    │
                    v
     SAM2 segments and tracks the object's mask in every frame
                    │
                    v
     per frame: sub-pixel centroid + a size that doesn't change
     as the object rotates (diameter for a ball, height for a person)
                    │
                    v
     calibrated pinhole camera model: 2D pixels → 3D position
                    │
          ┌─────────┴─────────┐
          v                   v
   free flight?          otherwise:
   fit a 6-parameter     smooth position (Savitzky-Golay)
   projectile model      → velocity, acceleration
   → launch velocity,
     fitted g
          └─────────┬─────────┘
                    v
        annotated video + metrics.json + plots
```

**Recovering depth.** A single camera loses depth, so VeloCV gets it back in one of two ways. In free flight, the known curvature caused by gravity sets the absolute scale, so no object size is needed. Otherwise, the object's real size compared with its size in the image gives its distance in every frame. This also handles objects moving toward or away from the camera.

**Why it doesn't estimate mass.** In ideal projectile motion, the path doesn't depend on mass: a bowling ball and a tennis ball thrown the same way follow the same arc.

## Calibration

There are two one-time steps:

1. **Camera.** Record a printed checkerboard in the same video mode and zoom you'll use for the real clip, since phones crop the sensor differently for photo and video. `cv2.calibrateCamera` recovers the focal length and lens distortion. In this run, the checkerboard was found in 135 of 136 frames, with 0.64 px reprojection error.
2. **Object size.** Photograph the object next to a coin or a credit card, or use a measured or published size. The full procedure is in [`docs/capture-protocol.md`](docs/capture-protocol.md).

Without camera calibration, VeloCV falls back to an assumed field of view and labels results as lower accuracy. When the object's size is known, sideways position is unaffected by a wrong focal length. Only the depth axis and the distortion correction suffer.

## Quick start

```bash
pip install -r requirements.txt

# Calibrate the camera once (record a checkerboard video first)
python -m velocv calibrate --video checkerboard.mov --pattern 9x6 --square-mm 20 --out camera.yaml

# Get the object's size from a reference photo
python -m velocv size-ref --object-px 300 --reference-px 428 --reference card

# Run
python -m velocv run --video clip.mov --select --frame 0 --fps 30 \
    --camera camera.yaml --dim diameter --size 0.0762 --mode auto --out results/
```

`python app.py` starts a browser demo (Gradio) at http://127.0.0.1:7860. It uses the estimated camera settings, so no calibration is needed.

## Limitations

- Rolling shutter on phone cameras is reduced by recording at a high frame rate, not eliminated.
- Flight mode assumes a level camera unless the clip is long enough to fit the direction of gravity.
- The calibration and the real clip must use the same zoom and lens.
- Objects with strong air effects, like frisbees, don't follow the projectile model. When residuals are large, VeloCV switches to general mode and says so.
- It runs on CPU: a few seconds of video takes a few minutes on a laptop.

## Next steps

1. Measure the reference object with calipers. Size error carries almost linearly into every result.
2. Lock focus and exposure before recording.
3. Detect and drop the undersized last-frame mask automatically.
4. Tune flight-segment detection for short clips. Only 1 of the 4 clips used the more accurate flight-mode fit.
5. Average several tosses for a tighter accuracy figure.

## Built with

Python · PyTorch · [SAM2](https://ai.meta.com/sam2/) · Ultralytics YOLO · OpenCV · NumPy / SciPy · Matplotlib · Gradio

## License

MIT. See [`LICENSE`](LICENSE).
