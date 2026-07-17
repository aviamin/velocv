# VeloCV — Design Spec

**Date:** 2026-07-16
**Status:** Approved pending final review

## What it is

VeloCV takes a video of any moving object — ball, human, car, dart — lets the
user select that object, tracks it precisely through the video, reconstructs
its real-world 3D trajectory from a single camera, and overlays live speed
(m/s / km/h) and acceleration on an annotated output video. For objects in
free flight it additionally fits a projectile-motion model and reports launch
velocity, launch angle, and a fitted gravitational constant as a built-in
accuracy check.

**Not ball-specific.** The pipeline is object-agnostic by design; the only
per-object input is which of its dimensions is pose-stable (see Calibration).

## Why

Portfolio project (college applications for an ECE major, resume, open
source). Every technique must be explainable in plain words by the author in
an interview: segmentation-based tracking, pinhole-camera geometry (similar
triangles), least-squares physics fitting, polynomial smoothing. No component
is included that can't be defended from first principles.

## Phases

- **Phase 1 — Core pipeline (this spec):** Python CLI. Video in → annotated
  video + physics report out. Validation against known physics.
- **Phase 2 — Web demo:** Gradio app on Hugging Face Spaces wrapping the same
  pipeline function. Usable from a phone browser (record clip → upload from
  camera roll → get annotated result). Shareable link for resume/README.
  Free tier is CPU-only: clips capped (~300 frames), small SAM2 variant by
  default, estimated-intrinsics calibration tier (see Error handling), and
  pre-calibrated sample clips provided so visitors get full-accuracy results
  without doing any calibration.
- **Phase 3 (stretch, documented only):** On-device mobile app (Google Play
  first; iOS possible later — MIT license keeps App Store publishing
  compatible with the repo being open source). Requires swapping SAM2 for a
  mobile-size tracker behind the existing tracker interface; the `core/` math
  is reused unchanged.

## Architecture

```
inputs                       one-time calibrations
──────                      ─────────────────────
video.mp4                    checkerboard video  → camera.yaml (fx fy cx cy + distortion)
                             reference photo     → object size (mm) via credit-card/coin scale
      │
      ▼
 1. selector    draw a box around the object on any frame (OpenCV UI / web UI);
                a YOLO classification pass on the box identifies the category
                (person/car/ball/…) → auto-picks the pose-stable dimension and
                pre-fills a category-average size, which the user confirms or
                replaces with an exact value (accuracy impact of using the
                average is displayed). Fine-grained model lookup (e.g. exact
                car model → published height) is a documented stretch goal.
 2. tracker     SAM2 video predictor: box prompt → per-frame segmentation mask
                (propagates forward and backward from the prompted frame)
 3. measure     mask → sub-pixel centroid + pose-stable-dimension size
                + per-frame quality flags (too small / blur / lost)
 4. undistort   apply lens correction to centroids and sizes
 5. kinematics  flight segment → 6-parameter ballistic fit (3D, metric)
                otherwise      → per-frame back-projection + Savitzky-Golay
 6. renderer    annotated .mp4: mask outline, speed/accel readout, trail
 7. report      plots (position/velocity/acceleration vs t, fit residuals)
                + metrics JSON (all numbers machine-readable, no hand-editing)
```

### Module layout (Phase-3-ready by construction)

- **`core/`** — calibration math, back-projection, ballistic fitting,
  smoothing, error propagation. Pure NumPy/SciPy. No model, no UI, no I/O
  side effects. Fully unit-testable and portable.
- **`tracking/`** — `Tracker` interface: `init(frame, box)` →
  `masks_per_frame`. SAM2 implementation behind it. A mobile model later is a
  second implementation; nothing downstream changes.
- **`ui/`** — thin callers: CLI (Phase 1) and Gradio web app (Phase 2), both
  invoking one shared `run_pipeline()` function.
- **`validate/`** — physics-validation harness and synthetic-data tests.

## Calibration

Two one-time steps, each explainable in a sentence:

1. **Camera geometry — printed checkerboard** (`cv2.calibrateCamera`),
   recorded **in the same video mode used for capture**. Phones crop the
   sensor differently in video vs. photo mode, so EXIF focal lengths from
   stills are systematically wrong for video; EXIF is a rough fallback only.
   Output: fx, fy, cx, cy, lens-distortion coefficients → `camera.yaml`.
2. **Object size — scale-appropriate source.** The reference must be within
   roughly the same size scale as the object, or its own pixel-measurement
   error dominates (a quarter in a photo wide enough to show a whole car is
   ~8 px across — ±1 px becomes ~12% error on everything downstream):
   - **Hand-sized objects (balls, darts):** reference photo next to a credit
     card (85.60 × 53.98 mm, ISO-standardized) or coin (US quarter
     24.26 mm), same plane; pixels-per-mm from the reference gives the
     object's real dimension.
   - **Large objects (cars, humans):** manual entry from published
     manufacturer specs (car height is spec'd to the mm) or a direct tape
     measurement. A meter stick or person of known height next to the
     object works as a scaled-up reference photo when neither is available.

**Pose-stable dimension:** depth-from-size requires a dimension that does not
change as the object rotates. Sphere → diameter (measured by least-squares
circle fit to the mask contour, sub-pixel). Human/car → height (mask extent
along world-vertical). Elongated tumbling objects (dart) have none — they are
supported in flight mode only (see below). The user selects the dimension
type at selection time; the tool measures it perpendicular to the motion
direction when possible to avoid motion-blur inflation.

## 3D reconstruction math

**Pinhole model.** Depth `Z = f·D/d` (f = focal length px, D = real size,
d = apparent size px). Back-projection: `X = (u−cx)·Z/f`, `Y = (v−cy)·Z/f`.

**Error budget (drives design decisions).** From Z = f·D/d:
`σ_Z/Z ≈ σ_d/d`. Lateral error `σ_X ≈ σ_u·Z/f` is far smaller — with a 1080p
phone (f ≈ 1500 px), object at 10 m appearing 40 px, ±0.5 px centroid noise,
±1 px size noise: σ_X ≈ 3 mm vs σ_Z ≈ 25 cm (~75× worse). Consequences:
- Warn when the tracked object drops below ~25 px apparent size.
- Never differentiate raw per-frame depth.
- Report lateral and depth accuracy separately, always.

**Flight mode (primary accuracy path).** When the object is in free flight,
fit the 6-parameter ballistic model (initial position p₀ ∈ ℝ³, initial
velocity v₀ ∈ ℝ³, g fixed at 9.81 m/s²) by least squares against the 2D
centroid observations across the whole flight, reprojected through the
calibrated camera. Gravity's known curvature in time provides absolute metric
scale, so **object size is not required in flight mode** — size observations,
when a pose-stable dimension exists, enter as an optional extra residual
term. Noise averages out ~1/√N over dozens of frames instead of amplifying
under differentiation. Outputs: launch speed, launch angle, full 3D velocity
at every instant. Refitting with g free gives the fitted-g validation number.
Gaps from lost tracking simply drop out of the least squares. Large fit
residuals (aerodynamic objects: frisbees, badminton shuttles) trigger
automatic fallback to general mode with an explicit notice.

**Mode selection:** `--mode flight|general|auto` (default `auto`): auto
attempts the ballistic fit and accepts it only if residuals pass the
threshold; otherwise general mode is used and the report says which mode
produced each number.

**Flight-segment detection:** real clips contain pre-release, flight, and
bounce/catch phases. Auto mode runs a sliding-window consistency search for
the longest contiguous frame span consistent with a single ballistic fit
(RANSAC-style); bounces terminate segments, and multiple flight segments in
one clip are fit independently.

**Gravity direction:** level camera is the default assumption, but when
enough frames exist the gravity direction is fit as a unit vector (2 extra
parameters — an 8-parameter fit against hundreds of equations remains
heavily over-determined), removing the tilt sensitivity.

**Frame timing (critical):** phone slow-motion exports are retimed (a
240 fps recording is stored as a 30 fps-playback file), so container fps
must never be trusted for dt. The user supplies the true capture fps; the
fitted-g check doubles as an automatic fps validator, since an fps error of
factor k (true/assumed) scales fitted g by 1/k² (assuming 30 when the truth
is 240 yields g ≈ 0.15 m/s²; assuming 240 when the truth is 30 yields
g ≈ 628 m/s² — absurd either way). When fitted g is absurd, the tool
reports the implied correct fps (assumed × √(9.81/fitted g)) instead of
silently producing wrong speeds. Caveat: this guard needs size
observations — centroid-only fits rescale silently under a wrong fps, so
size-free runs always carry a "speeds scale linearly with fps" warning.

**Geometry guidance:** side-on or diagonal arcs constrain the fit best; a
throw exactly along the camera axis is the least-informative geometry and
is flagged in the report when detected (near-stationary centroid with
large size change).

**General mode (fallback, honest-but-noisier).** Per-frame back-projection
using the pose-stable dimension. The size signal d(t) is Savitzky-Golay
smoothed *before* depth conversion (also handles non-rigid bobbing, e.g. a
walking person's stride). Velocity/acceleration from Savitzky-Golay
derivatives of the smoothed 3D track; window length chosen from the noise
level and reported. Toward-camera velocity is this mode's weakest output and
is labeled as such in every report.

**Capture protocol (README requirement):** stationary camera, 60–240 fps
(phone slo-mo preferred — reduces motion blur, shrinks inter-frame
displacement for the tracker, multiplies fit samples), good lighting, object
kept ≥ ~25 px. Camera stillness is verified automatically by tracking
background features; if the background moves, the tool warns and refuses to
output real-world units.

## Error handling

- **Lost/degraded mask:** per-frame quality flags; failing frames are
  excluded from fits; overlay shows "tracking uncertain," never a fabricated
  number.
- **Object too small:** warning with the σ_d/d error-budget math printed.
- **Ballistic fit mismatch:** residual threshold → automatic fallback to
  general mode, stated in the report.
- **Missing calibration:** three explicit tiers, each labeled in every
  output: (1) checkerboard-calibrated — full accuracy; (2) estimated
  intrinsics (EXIF focal or typical phone field-of-view) — real-world units
  with a stated accuracy downgrade, the default for web-demo users who have
  no checkerboard; (3) no information — pixel-only mode. Never silently
  guess without labeling the tier.
- **Moving camera detected:** warn and refuse real-world units.

## Validation (all numbers real, none hand-authored)

1. **Synthetic unit tests:** analytic trajectories (known v, a, parabola)
   through `core/`; assert recovered values within tolerance. Validates the
   math independent of tracking noise.
2. **Physics validation (headline README numbers):** self-recorded drop and
   toss clips; report fitted g vs 9.81 m/s² (target: within ±0.2–0.5 m/s²)
   and launch-speed repeatability. Tape-measure + stopwatch check for
   general mode (walking a measured distance).
3. **Regression clip:** one short committed clip run end-to-end by a script
   to catch pipeline breakage.

**Expected accuracy if executed well** (from published anchors: MonoLoco,
pedestrian height-depth ~3% distance error; 2025 monocular soccer-ball
localization):

| Scenario | Expected error |
|---|---|
| Lateral speed, close range, general mode | ~1–3% |
| Flight mode: launch speed / full 3D | ~2–5%; fitted g within ±0.2–0.5 m/s² |
| Toward-camera speed, general mode, ≥40 px object | ~5–15% |
| Toward-camera, <25 px object | 15%+, tool warns |

The README reports measured numbers per scenario, split by axis — never one
blended figure.

## Stack

- Python 3.11+, PyTorch + SAM2 (Apache-2.0), Ultralytics YOLO (category
  classification of the selected box), OpenCV, NumPy/SciPy, Matplotlib for
  report plots.
- No local GPU: SAM2 runs offline on CPU (no real-time deadline in Phase 1);
  anything heavier (e.g. future fine-tuning) uses Kaggle GPU kernels.
- Phase 2: Gradio + Hugging Face Spaces (free tier).
- License: MIT (keeps future iOS/Play Store publishing compatible with the
  open-source repo; SAM2's Apache-2.0 is compatible).

## Stated limitations (README section, verbatim honesty)

- Rolling shutter on phone sensors (mitigated, not eliminated, by high-fps
  capture).
- SAM2 on CPU runs at roughly 0.5–1 s/frame: a 480-frame slo-mo clip takes
  minutes offline. Acceptable for Phase 1; Phase 2 manages it with clip caps
  and the small model variant.
- Articulated objects (humans) have noisier mask centroids than rigid ones;
  per-run accuracy is reported, not assumed uniform across object types.
- Level-camera is the default gravity-axis assumption in flight mode
  (relaxed automatically by the gravity-direction fit when frames allow).
- Same zoom/lens setting required between calibration and capture.
- Aerodynamic flight (drag/lift) deviates from the ballistic model; detected
  via residuals and reported, not corrected.
- Mass estimation is intentionally excluded: trajectory alone cannot recover
  mass under ideal projectile motion (equivalence principle).

## Git hygiene (non-negotiable)

No "Claude" or "Anthropic" in commit messages, trailers, or author fields —
ever, in this repo.
