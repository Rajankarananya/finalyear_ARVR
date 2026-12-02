# AR-Assist: Output Information Report (MDM 16)

All facts below are extracted directly from the source code, configurations, model checkpoints, logs, and notes present in `/Users/ananya/finalyear_ARVR` on disk. Missing features or artifacts are marked `not found`, incomplete ones `partial`, and unstarted evaluations `not started`.

---

## 1. Project Structure

Directory tree (3 levels deep, excluding `venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`):

```text
finalyear_ARVR/
├── .gitignore
├── PROJECT_TECHNICAL_ANALYSIS.md
├── Ultralytics/
│   └── settings.json
├── ar_assist/
│   ├── __init__.py
│   ├── camera.py
│   ├── context.py
│   ├── detector.py
│   ├── gesture_model.py
│   ├── gestures.py
│   ├── hud.py
│   ├── logger.py
│   ├── main.py
│   ├── metrics.py
│   └── state.py
├── config.yaml
├── content/
│   ├── README.md
│   ├── forceps/                # 25 PNG axial MRI slices (slice_000.png .. slice_024.png)
│   ├── scissors/
│   │   └── checklist.txt       # 5-step surgical checklist
│   └── skull_model/            # 36 PNG 3D skull preview frames (skull_preview_000.png .. 035.png)
├── data/
│   ├── .gitkeep
│   └── surgical_dataset/       # Synthetic YOLO dataset (160 train, 35 val images + labels)
│       ├── dataset.yaml
│       ├── images/
│       └── labels/
├── docs/
│   └── SETUP_REPORT.md
├── logs/
│   ├── .gitkeep
│   ├── latency_*.csv           # 25 per-frame latency CSV logs
│   └── session_*.log           # 23 state/command session logs
├── models/
│   ├── .gitkeep
│   ├── best.pt                 # Custom YOLOv8n weights (6.2 MB)
│   └── gesture_mlp.pt          # PyTorch GestureMLP weights (82 KB)
├── pytest.ini
├── requirements.txt
├── runs/
│   └── detect/
│       └── train/              # YOLOv8 training args.yaml, results.csv, weights/
├── tests/
│   ├── test_context.py
│   ├── test_detector.py
│   ├── test_gestures.py
│   ├── test_hud.py
│   └── test_state.py
├── tools/
│   ├── benchmark_pipeline.py
│   ├── calibrate_gloves.py
│   ├── check_env.py
│   ├── make_placeholder_content.py
│   ├── record_gesture_data.py
│   ├── render_anatomical_skull.py
│   ├── train_detector.py
│   └── train_gesture_classifier.py
└── yolov8n.pt                  # Pretrained COCO YOLOv8n weights (6.2 MB)
```

Note: `README.md` is `not found` on disk in the working tree (deleted locally; tracked in git HEAD).

### Module Responsibilities

**Python side (`ar_assist/` and `tools/`):**
- `ar_assist/camera.py`: Non-blocking background-threaded OpenCV camera capture (`CameraStream`, using `cv2.CAP_AVFOUNDATION` on macOS).
- `ar_assist/detector.py`: YOLOv8 object detection + ByteTrack multi-object tracking (`ObjectDetector`), optional async worker thread, class aliasing, ignored-class filtering, and active-target selection (`pick_active`).
- `ar_assist/gestures.py`: MediaPipe Hands landmark extraction, wrist-to-middle-MCP scale normalization, rule-based pose/dynamic gesture recognizers, 4-way index pointing angle detection, and optional fusion with `GestureMLP`.
- `ar_assist/gesture_model.py`: 4-layer PyTorch `GestureMLP` definition (`63 -> 128 -> 64 -> 32 -> 7`) and `GestureClassifierInference` supporting PyTorch `.pt` and ONNX Runtime `.onnx` loading.
- `ar_assist/state.py`: 4-state interaction finite state machine (`IDLE`, `CLUTCH_ARMED`, `ACTIVE`, `SAFE_HIDE`) with clutch hold, dropout grace periods, and lost-tracking timeout.
- `ar_assist/context.py`: Loads asset folders/checklists (`ContextManager`), maps gestures to domain commands (`to_command`), and mutates per-object `ViewState`.
- `ar_assist/hud.py`: OpenCV 2D HUD renderer (`HUDOverlay`) drawing top telemetry bar, glowing 21-point hand wireframe, bounding box, jitter-smoothed anchored content panel, and `SAFE_HIDE` badge.
- `ar_assist/metrics.py`: Per-stage `perf_counter()` timers (`MetricsCollector`) and CSV latency/FPS exporter.
- `ar_assist/logger.py`: Writes timestamped `STATE_CHANGE` and `COMMAND` events to `logs/session_*.log` without images or PII.
- `ar_assist/main.py`: Main webcam loop integrating all stages plus keyboard controls (`q`, `d`, `s`).
- `tools/*.py`: Offline utilities for environment checks, synthetic placeholder content, 3D skull rendering, synthetic gesture/YOLO training, synthetic glove calibration, gesture CSV recording, and 60-frame headless pipeline benchmarking.

**Unity side:** `not found` (no Unity project, C# scripts, scenes, prefabs, or packages exist in the repository).

**Web / WebXR side:** `not found` (no HTML/JS/TS/WebXR files exist in the repository).

---

## 2. Perception and Object Detection

- **Model configured at runtime (`config.yaml`):** Pretrained COCO `yolov8n.pt` (`6.2 MB` at repo root; `config.yaml` line 6: `weights: yolov8n.pt`, `conf: 0.38`, `async_mode: true`).
- **Custom trained model on disk (`models/best.pt`):** Fine-tuned from `yolov8n.pt` via `tools/train_detector.py` (`6.2 MB`), **not** currently selected in `config.yaml`.
- **Tracking:** `ByteTrack` via Ultralytics `model.track(..., persist=True, tracker="bytetrack.yaml")` in `ar_assist/detector.py` lines 88-94 (`config.yaml` line 8). Falls back to `model.predict()` if tracking fails.
- **Classes detected:**
  - **Runtime (`config.yaml` with `yolov8n.pt`):** Standard 80 COCO classes, with `ignore_classes: [person]` and `class_aliases` mapping COCO objects to surgical labels: `toothbrush -> forceps`, `fork -> forceps`, `spoon -> forceps`, `remote -> forceps`, `knife -> scalpel`, `teddy bear -> skull`, `vase -> skull`, `bowl -> skull`, `sports ball -> skull`, `book -> skull`.
  - **Custom `models/best.pt`:** 5 classes verified from checkpoint metadata: `{0: 'forceps', 1: 'scissors', 2: 'scalpel', 3: 'retractor', 4: 'needle_driver'}`.
- **Dataset size and source (`data/surgical_dataset/`):**
  - Source: Synthetically generated in Python using OpenCV geometric primitives (`draw_forceps`, `draw_scissors`, `draw_scalpel`, `draw_retractor`, `draw_needle_driver`) overlaid on solid RGB clinical drape/tray colors with Gaussian noise (`tools/train_detector.py`).
  - Size on disk: **160 training images** (`data/surgical_dataset/images/train/`) and **35 validation images** (`data/surgical_dataset/images/val/`), 416x416 JPEG with 1-3 instruments per image.
- **Training configuration (`runs/detect/train/args.yaml`):**
  - Base model: `yolov8n.pt`, `epochs: 8`, `imgsz: 416`, `batch: 16`, `device: cpu`, `workers: 2`, `optimizer: auto`, `lr0: 0.01`, `lrf: 0.01`, `iou: 0.7`, `plots: false`.
  - Augmentations: `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.5`, `fliplr: 0.5`, `mosaic: 1.0`, `auto_augment: randaugment`, `erasing: 0.4` (`degrees`, `shear`, `perspective`, `flipud`, `mixup`, `cutmix`, `copy_paste` all `0.0`).
- **Measured results (`runs/detect/train/results.csv`, Epoch 8 final):**
  - `metrics/precision(B)`: **0.61486** (61.49%)
  - `metrics/recall(B)`: **0.79402** (79.40%)
  - `metrics/mAP50(B)`: **0.72216** (72.22%)
  - `metrics/mAP50-95(B)`: **0.58121** (58.12%)
  - Losses at Epoch 8: train `(box=0.7229, cls=1.18793, dfl=1.01073)`, val `(box=0.84022, cls=1.28008, dfl=1.04284)`.
  - Confusion matrix / per-class PR curves: `not found` (`plots: false` during training).

---

## 3. Gesture Recognition

- **Landmark source:** MediaPipe Hands (`mp.solutions.hands.Hands` in `ar_assist/gestures.py` lines 159-165), configured with `max_hands: 2`, `detection_conf: 0.55`, `tracking_conf: 0.6` (`config.yaml` lines 24-26). Extracts 21 `(x, y, z)` landmarks per hand.
- **Scale normalization:** Euclidean 2D distance between wrist landmark 0 and middle MCP landmark 9 (`compute_hand_scale`, clamped at `1e-5`).
- **Gestures actually implemented (`ar_assist/gestures.py`):**
  1. `FIST`: Rule-based (`count == 0` extended fingers) + optional MLP override; sets `fist_held` after `stable_frames` (4). Acts as clutch activation.
  2. `OPEN_PALM`: Rule-based (`count >= 4` and index+middle extended) + optional MLP override; dismisses HUD after `palm_hold_s`.
  3. `PINCH`: Rule-based (`pinch_dist < pinch_threshold`); static pose detection.
  4. `PINCH_ROTATE`: Rule/kinematic (`pinch_dist < pinch_threshold` and `|angle_diff| > 3.0` deg between frames using thumb-tip 4 to index-tip 8 angle). Value = `angle_diff`.
  5. `ZOOM` (two-hand): Rule/kinematic when `len(hands_pts) >= 2`; tracks 2D distance delta between primary and secondary index fingertips (`pts[8][:2]`), triggers when `|delta| > 0.015` with value `+1.0` or `-1.0`.
  6. `TAP`: Kinematic dip-and-return of index tip (`y`) across `index_history` (`>= 4` frames) when `0.08 <= dt <= tap_window_s`, `max_dip / hand_scale > 0.25`, and `|y_last - y_first| / hand_scale < 0.12`.
  7. `FLICK_LEFT` / `FLICK_RIGHT`: Kinematic wrist x-velocity across `wrist_history` (`>= 4` frames) when `0.05 < dt < 0.35` and `|norm_speed| > flick_velocity`.
  8. `INDEX_ROTATE_90`: Rule-based pointing orientation (`check_index_pointing_direction`) when index is extended (`tip_dist >= 1.15 * mcp_dist`) and at least 2 of middle/ring/pinky are curled (`tip_dist < 1.20 * mcp_dist`). Outputs `0`, `90`, `180`, or `270` degrees based on `pts[8] - pts[5]` vector.
- **Classifier type:** Hybrid rule-based + PyTorch MLP (`GestureMLP` in `ar_assist/gesture_model.py`).
  - `GestureMLP`: `Linear(63,128) -> BatchNorm1d -> ReLU -> Dropout(0.15) -> Linear(128,64) -> BatchNorm1d -> ReLU -> Dropout(0.10) -> Linear(64,32) -> ReLU -> Linear(32,7)` (19,529 parameters, saved at `models/gesture_mlp.pt`).
  - Fusion behavior (`ar_assist/gestures.py` lines 215-221): Used only when `ml_conf >= 0.85` and predicted class is in `("FIST", "OPEN_PALM", "PINCH")` (with a guard keeping rule `OPEN_PALM` if ML predicts `FIST`). `PINCH_ROTATE`, `TAP`, `FLICK_LEFT`, `FLICK_RIGHT`, `ZOOM`, and `INDEX_ROTATE_90` rely on geometric/kinematic rules at runtime.
- **Training data size:**
  - `tools/train_gesture_classifier.py` generates synthetic landmarks (`generate_dataset(samples_per_class=1200)` across 7 classes = **8,400 synthetic samples**, 85% train / 15% val split, 40 epochs, AdamW lr=0.003, CosineAnnealingLR).
  - Real recorded webcam dataset `data/gestures.csv` (from `tools/record_gesture_data.py`): `not found` (the script exists, but no `gestures.csv` file exists in `data/`).
- **Accuracy / F1 / Confusion matrix:**
  - `README.md` (deleted, prior note) claimed 100% validation accuracy on synthetic data, **however**: no saved training log, F1-score, or confusion matrix file for `GestureMLP` exists on disk (`not found`). Live gesture recognition accuracy/false-positive rate on webcam trials is `not found`.
- **Glove testing status:** `partial`.
  - `tools/calibrate_gloves.py` runs 100 **synthetic** simulated trials (applying `1.04-1.12x` uniform dilation and `0.015` Gaussian noise to synthetic pinch coordinates) and writes `profiles.surgical_gloves` (`pinch_threshold: 0.35`, `clutch_hold_s: 0.45`, `clutch_grace_s: 0.35`, `flick_velocity: 1.05`, `detection_conf: 0.55`) into `config.yaml`.
  - Note: `config.yaml` sets `profiles.active: surgical_gloves` and mirrors its values under `gestures:` and `state:`, though Python code in `ar_assist/` does not dynamically switch between `profiles.bare_hands` and `profiles.surgical_gloves`.
  - Real-world webcam trials wearing physical surgical gloves (accuracy, confusion matrix, trial logs): `not found` (no logged physical glove trial metrics exist).

---

## 4. Interaction Logic

- **Clutch / activation gesture:** `FIST` held continuously.
- **Configured thresholds & timings (`config.yaml` and `ar_assist/state.py` / `gestures.py`):**
  - `gesture_conf_min`: `0.6` (`config.yaml` line 37)
  - `ml_conf` fusion gate: `0.85` (`ar_assist/gestures.py` line 218)
  - `pinch_threshold`: `0.35` (`config.yaml` line 27; default `0.25` in code)
  - `clutch_hold_s`: `0.45 s` (`config.yaml` line 33; default `0.5 s` in `state.py`)
  - `clutch_grace_s`: `0.35 s` (`config.yaml` line 34; default `0.3 s` in `state.py`)
  - `palm_hold_s`: `0.3 s` (`config.yaml` line 35)
  - `palm_grace_s`: `0.20 s` (hardcoded default in `ar_assist/state.py` line 36, not in `config.yaml`)
  - `lost_timeout_s`: `1.5 s` (`config.yaml` line 36; default `0.5 s` in `state.py`)
  - `stable_frames` (debounce): `4` frames (`config.yaml` line 28)
  - `cooldown_s`: `0.5 s` (`config.yaml` line 29)
  - `flick_velocity`: `1.05` hand-scales/sec (`config.yaml` line 30)
  - `tap_window_s`: `0.3 s` (`config.yaml` line 31)

- **State machine states and transitions (`ar_assist/state.py`):**
  1. `IDLE` -> `CLUTCH_ARMED`: When `has_object == True` and `is_fist_now == True`.
  2. `CLUTCH_ARMED` -> `IDLE`: When `not has_object`, OR fist absent longer than `clutch_grace_s` (`0.35 s`).
  3. `CLUTCH_ARMED` -> `ACTIVE`: When `has_object == True` and elapsed clutch timer `>= clutch_hold_s` (`0.45 s`) without exceeding `clutch_grace_s`.
  4. `ACTIVE` -> `SAFE_HIDE`: When `not has_object or not has_hand` for longer than `lost_timeout_s` (`1.5 s`); immediately returns `[]` commands.
  5. `ACTIVE` -> `IDLE`: When `"OPEN_PALM"` (confidence `>= gesture_conf_min`) is held for `>= palm_hold_s` (`0.3 s`), allowing `palm_grace_s` (`0.20 s`) brief dropouts; returns `[GestureEvent("OPEN_PALM")]` which triggers `"DISMISS"`.
  6. `SAFE_HIDE` -> `IDLE`: When `has_object and has_hand and not is_fist_now`. Commands are always empty `[]` in `IDLE`, `CLUTCH_ARMED`, and `SAFE_HIDE`.

- **Gesture-to-command mapping (`ar_assist/context.py` lines 100-143):**

| Gesture Event | `slice_series` | `model_frames` | `checklist` | `generic` |
|---|---|---|---|---|
| `OPEN_PALM` | `DISMISS` | `DISMISS` | `DISMISS` | `DISMISS` |
| `INDEX_ROTATE_90` | `SET_ROTATION_90` | `SET_ROTATION_90` | `SET_ROTATION_90` | `SET_ROTATION_90` |
| `FLICK_RIGHT` | `NEXT_SLICE` | `ROTATE_CW` | `NEXT_STEP` | `CYCLE_INFO` |
| `FLICK_LEFT` | `PREV_SLICE` | `ROTATE_CCW` | `PREV_STEP` | `CYCLE_INFO` |
| `PINCH_ROTATE` | `SCROLL_SLICES` | `ROTATE_SMOOTH` | `None` | `None` |
| `ZOOM` | `ZOOM` | `ZOOM` | `None` | `None` |
| `TAP` | `None` | `None` | `CONFIRM_STEP` | `None` |

---

## 5. Context Engine

- **Object-to-content binding (`ar_assist/context.py` + `config.yaml`):**
  - `ContextManager.get_content(class_name)` normalizes `class_name.lower().strip()` and looks up `content.mapping` in `config.yaml`, caching loaded assets by class name (`_cache`) and preserving per-class `ViewState(index, zoom, confirmed_steps, rotation_angle, accumulated_angle, last_step_time)`.
  - Configured bindings in `config.yaml` lines 45-87:
    - `scissors`, `needle_driver` -> `checklist` (`content/scissors/checklist.txt`, 5 lines)
    - `forceps`, `tweezers`, `cell phone`, `scalpel`, `knife`, `fallback` -> `slice_series` (`content/forceps/`, 25 PNG axial MRI slices from 3D Slicer MRHead)
    - `retractor`, `skull`, `teddy bear`, `vase`, `bowl`, `book` -> `model_frames` (`content/skull_model/`, 36 PNG frames rendered at 10-degree intervals by `tools/render_anatomical_skull.py`)
  - Unknown classes fall back to `mapping["fallback"]` (`slice_series` in `config.yaml`; `generic` if no fallback configured).
- **Determining "object being looked at" (`pick_active` in `ar_assist/detector.py` lines 155-189):**
  1. If a hand is detected (`raw_landmarks` non-empty in `main.py` line 97-100), `hand_center` is set to the pixel coordinates of landmark `9` (middle MCP) of the first hand, and `pick_active` selects the detection whose bounding-box center `(cx, cy)` minimizes squared Euclidean distance to `hand_center`.
  2. If no hand is present (`hand_center is None`), `pick_active` defaults to the frame center `(w/2, h/2)` as a proxy for head-gaze ("approximating head-gaze until an eye/head tracking XR headset is integrated").
  - True eye-tracking or 6-DoF head-gaze raycasting: `not found`.

---

## 6. HUD / XR Front-End

- **Unity version:** `not found`
- **XR packages and versions:** `not found`
- **Scenes / Prefabs / Unity Scripts:** `not found`
- **Headset / platform target:** Desktop PC / laptop webcam (`macOS`, `Windows`, `Linux`) rendering via OpenCV GUI (`cv2.imshow("AR-Assist HUD", out_frame)` in `ar_assist/main.py` line 166). Physical AR/VR headset deployment is `not found`.
- **Implemented Python OpenCV HUD (`ar_assist/hud.py`):**
  - **Status Bar (`_draw_status_bar`):** Top 32 px strip showing `STATE`, `GESTURE`, `FPS`, and clutch prompt in `IDLE`.
  - **Hand Wireframe (`_draw_creative_hand_landmarks`):** Draws 21-point hand skeleton with dual-layer lines, fingertip rings, wrist anchor, knuckle dots, and palm center dot, color-coded by `AppState` (cyan in `IDLE`, amber in `CLUTCH_ARMED`, green in `ACTIVE`).
  - **Target Box (`_draw_target_box`):** Draws bbox and `class_name #track_id (conf)`.
  - **HUD Panels (`_draw_content_panel`):** 260 x 250 px semi-transparent blended panel (`panel_opacity: 0.65` via `cv2.addWeighted`), shown even in `IDLE` when `preview_in_idle: true` until dismissed (`hud_dismissed`).
    - Image / 3D Viewer (`_render_image_content`): Renders `slice_series` and `model_frames` inside a `240 x 185` region, applying 90-degree rotation (`cv2.rotate`), digital center-crop zoom (`0.5x`–`3.0x`), `cv2.resize`, and footer metadata (`Frame i/N | Rot: angle deg | Zoom: Xx`).
    - Checklist Viewer (`_render_checklist_content`): Displays up to 6 checklist lines with `[x]` / `[>]` / `[ ]` markers.
    - Generic Viewer (`_render_generic_content`): Displays up to 5 status text lines.
  - **How the HUD is anchored to the object (`ar_assist/hud.py` lines 198-209):** 2D screen-space anchoring using a 5-frame moving-average of `det.bbox` (`box_history`). Panel is positioned at `px = x2 + 15` (to the right of the averaged box), flipped to the left (`max(10, x1 - pw - 15)`) if overflowing the right edge, and clamped vertically (`py = max(40, min(y1, fh - ph - 10))`).

---

## 7. AR Capabilities Check

| AR Capability | Status | Evidence / Notes |
|---|---|---|
| Marker / image tracking (fiducial/AprilTag/ArUco) | `not found` | No `aruco`, marker dictionary, or reference-image tracker in codebase; uses YOLOv8 bounding boxes (`ar_assist/detector.py`). |
| Plane detection or other markerless AR | `not found` | No SLAM, VIO, depth estimation, or plane segmentation in `ar_assist/` or `requirements.txt`. |
| AR Foundation | `not found` | No Unity project or AR Foundation packages. |
| ARCore | `not found` | No Android/ARCore SDK references. |
| ARKit | `not found` | No iOS/ARKit SDK references (macOS uses `cv2.CAP_AVFOUNDATION` only for 2D webcam frames in `ar_assist/camera.py:34`). |
| Vuforia | `not found` | No Vuforia references anywhere in codebase. |
| Spatial anchors | `not found` | Panel anchoring is purely 2D pixel coordinates relative to `det.bbox` (`ar_assist/hud.py:198-209`), not 3D world-space anchors. |
| Passthrough camera | `partial` (2D desktop webcam mirror, XR headset passthrough `not found`) | `ar_assist/main.py:86` flips a 2D webcam frame (`cv2.flip(frame, 1)`) and draws OpenCV 2D overlays on top; no XR/headset stereo passthrough API exists. |

---

## 8. VR / WebXR Check

- **VR scene:** `not found`
- **WebXR code (`three.js`, `A-Frame`, `WebXR Device API`, `Babylon.js`):** `not found`
- **Desktop / simulator mode:** `present`
  - Live desktop webcam GUI mode: `ar_assist/main.py` (`python -m ar_assist.main`) opens an OpenCV window `"AR-Assist HUD"` (`ar_assist/main.py:166`).
  - Headless synthetic benchmark simulator: `tools/benchmark_pipeline.py` feeds a synthetic 640x480 OpenCV BGR frame through all 6 stages for 60 frames without a webcam or GUI window.

---

## 9. Inference and Integration

- **ONNX Runtime usage:** `partial`. `onnxruntime==1.31.0` is pinned in `requirements.txt` line 5, and `ar_assist/gesture_model.py` lines 66-77, 103-112 implement `.onnx` session loading and inference for `GestureMLP`. However, **no `.onnx` model file exists in `models/`** (`tools/train_gesture_classifier.py` lines 250-265 wraps ONNX export in `try/except`, and ONNX export failed/skipped due to missing `onnxscript`), so runtime uses PyTorch (`models/gesture_mlp.pt`) instead. YOLOv8 runs via PyTorch/Ultralytics `.pt`, not ONNX.
- **DeepStream usage:** `not found`
- **Python-to-Unity communication (socket, REST, UDP, Barracuda, Sentis):** `not found`
- **Edge compute setup:** Runs locally on CPU (`device="cpu"` in `ar_assist/gesture_model.py:62` and `tools/train_detector.py:272`) inside Python 3.11.16 on macOS Apple Silicon (`Darwin 25.6.0` arm64 per `docs/SETUP_REPORT.md:6`), using multithreaded frame capture (`CameraStream`) and optional background thread inference (`ObjectDetector.async_mode`).

---

## 10. Performance

Performance numbers exist in `logs/latency_*.csv` (25 CSV files recorded between `2026-10-22` and `2026-11-27`) and `tools/benchmark_pipeline.py`.

| Run Mode & Source Log(s) | Frames (`n`) | Capture (ms) | Detection (ms) | Gestures (ms) | Logic (ms) | HUD (ms) | Display (ms) | End-to-End Mean (ms) | Throughput Mean (FPS) | Targets (`<=150 ms`, `>=30 FPS`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Live webcam, sync YOLO** (`latency_20261022_163755` to `20261126_131848`, 11 sessions) | 669 - 10,845 | 0.06 - 0.07 | 21.45 - 22.57 | 16.94 - 19.79 | 0.00 - 0.08 | 0.07 - 0.24 | 12.08 - 12.23 | **50.80 - 53.91** | **18.79 - 19.92** | Latency PASS, FPS **FAIL** |
| **Live webcam, async YOLO** (`20261126_135925`, `140104`, `140854`, `152820`, `153855`, `154450`, `20261127_233923`, `234341`) | 918 - 12,690 | 0.05 - 0.07 | 0.01 (cache lock) | 18.70 - 22.35 | 0.02 - 0.40 | 0.13 - 0.55 | 12.13 - 12.70 | **31.52 - 35.15** | **28.74 - 32.91** | Latency PASS, FPS **BORDERLINE / PASS** (7/8 >= 30 FPS; `140104` at 28.74) |
| **Synthetic 60-frame benchmark, async YOLO** (`tools/benchmark_pipeline.py`, e.g. `latency_20261126_153215.csv`) | 60 | 0.04 | 0.00 (cache lock) | 12.05 | 0.00 | 0.26 | 0.14 | **12.50** | **85.96** | Latency PASS, FPS PASS (no hands, no GUI `imshow`) |

Notes on measurement methodology (`ar_assist/metrics.py` & `main.py`):
- In `async_mode: true`, `Detection (ms)` measures only copying the frame reference, signaling the worker thread event, and copying `_cached_detections` (`0.01 ms`), **not** background YOLOv8 inference time (~21.5-22.6 ms measured during sync sessions).
- In live webcam sessions, `Display (ms)` includes `cv2.imshow` + `cv2.waitKey(1)` (~12.1-12.7 ms), whereas the synthetic benchmark substitutes `cv2.cvtColor(..., BGR2RGB)` (~0.03-0.14 ms) and processes an empty frame with no detected hands.
- Peak memory / CPU% / GPU utilization logs: `not found`.

---

## 11. Requirement Status

Note: Explicit numbered requirement IDs `FR1` through `FR9` are `not found` in the repository files; the table below maps standard FR1-FR9 functional capabilities alongside the requested non-functional requirements against actual code evidence.

| Requirement | Status | One-Line Evidence |
|---|---|---|
| **FR1**: Real-time camera video acquisition | **Done** | Threaded `CameraStream` captures frames via `cv2.CAP_AVFOUNDATION`/VideoCapture (`ar_assist/camera.py:15-115`). |
| **FR2**: Surgical tool / object detection & tracking | **Partial** | YOLOv8 + ByteTrack implemented (`ar_assist/detector.py:88-94`); `config.yaml:6` uses COCO `yolov8n.pt` aliases rather than real clinical surgical weights. |
| **FR3**: Gaze / hand-proximity active object selection | **Partial** | `pick_active()` prioritizes hand landmark 9 proximity and falls back to frame center (`ar_assist/detector.py:155-189`); no hardware head/eye gaze tracking. |
| **FR4**: Hand landmark extraction & micro-gesture recognition | **Partial** | MediaPipe 21-point landmarks + 9 gesture classes (`ar_assist/gestures.py:200-311`); MLP weights & glove calibration use synthetic data only (`tools/train_gesture_classifier.py`, `tools/calibrate_gloves.py`). |
| **FR5**: Clutch activation & interaction state machine | **Done** | 4-state FSM (`IDLE`, `CLUTCH_ARMED`, `ACTIVE`, `SAFE_HIDE`) verified by 5 tests (`ar_assist/state.py:23-154`, `tests/test_state.py`). |
| **FR6**: Context-aware medical asset loading & command dispatch | **Done** | `ContextManager` binds tools to 25 MRI slices, 36 skull frames, or 5 checklist steps (`ar_assist/context.py:33-183`, `config.yaml:45-87`). |
| **FR7**: Object-anchored AR HUD visualization | **Partial** | 2D OpenCV semi-transparent panel anchored to smoothed bbox (`ar_assist/hud.py:185-320`); 3D spatial AR / Unity XR HUD `not found`. |
| **FR8**: Session telemetry & latency profiling | **Done** | `SessionLogger` writes `logs/session_*.log` (`ar_assist/logger.py`) and `MetricsCollector` writes `logs/latency_*.csv` (`ar_assist/metrics.py`). |
| **FR9**: XR headset client / clinical PACS integration | **Not started** | No Unity/OpenXR client, spatial anchors, or DICOM/PACS connector exists in the repository. |
| **NFR - Performance (`<=150 ms`, `>=30 FPS`)** | **Partial** | End-to-end latency is `31.5-35.2 ms` live async (`12.5 ms` synthetic), passing `<=150 ms`; live async FPS (`28.7-32.9 FPS`) fluctuates around `30 FPS` (`logs/latency_*.csv`). |
| **NFR - Accuracy** | **Partial** | `models/best.pt` achieves `72.22%` mAP@50 on synthetic primitives (`runs/detect/train/results.csv`); live real-instrument accuracy and live gesture confusion matrices are `not found`. |
| **NFR - Robustness** | **Partial** | Includes `box_history` smoothing (`hud.py:198`), `stable_frames` debounce, grace windows (`state.py`), and `try/except` panel rendering (`hud.py:73-77`); no OR lighting/occlusion trial logs. |
| **NFR - Usability** | **Partial** | Added 25 deg scroll dampening (`context.py:168-174`) and 4-way 90 deg rotation (`gestures.py:81-119`), but zero SUS/NASA-TLX user studies performed. |
| **NFR - Safety fail-safe** | **Done** | `SAFE_HIDE` locks all commands after `lost_timeout_s` and clutch gates `IDLE`/`CLUTCH_ARMED` (`ar_assist/state.py:118-154`, `tests/test_state.py:120-140`). |
| **NFR - Privacy** | **Done** | `SessionLogger` records only state/gesture/command strings (`ar_assist/logger.py:27-35`), with no video/PII persistence and zero cloud API calls. |
| **NFR - Sterility** | **Partial** | Interaction in `main.py` is camera/gesture-based (touchless except keyboard `q`/`d`/`s`), and synthetic glove profile exists (`tools/calibrate_gloves.py`), but real sterile OR validation is `not found`. |
| **NFR - Maintainability** | **Done** | Modular 10-file package, YAML config (`config.yaml`), and `24/24` passing unit tests in `tests/` (`pytest -v` in 2.10s). |

---

## 12. Evaluation and User Study

- System Usability Scale (SUS): `not started`
- NASA-TLX cognitive workload assessment: `not started`
- Task completion time (TCT) study: `not started`
- Controller / touchscreen / verbal baseline comparison data: `not started`

No user study scripts, survey spreadsheets, or participant evaluation logs exist in the repository.

---

## 13. Screenshots

Search across the repository found **zero** runtime screenshots (`logs/snapshot_*.png` = `not found`), demo videos (`*.mp4`/`*.mov`/`*.avi` = `not found`), or training plot images (`runs/detect/train/*.png` = `not found`, because `plots: false`).

An empty directory `/Users/ananya/finalyear_ARVR/Report_Screenshots` has been created for you to store captures. When running `python -m ar_assist.main` (press `s` to save into `logs/`, or `d` to toggle debug telemetry), capture the following exact screens into `Report_Screenshots/`:

1. `01_idle_hud_detection.png`: Live frame in `IDLE` state showing object bounding box (`track_id`, confidence) and `[STANDBY]` HUD anchored beside detected object.
2. `02_hand_landmarks_wireframe.png`: Glowing 21-point hand skeleton overlay with debug telemetry (`d` pressed).
3. `03_clutch_armed_amber.png`: Hand in `FIST` pose turning hand wireframe amber (`STATE: CLUTCH_ARMED`).
4. `04_active_fist_engaged.png`: Transition to `STATE: ACTIVE` with neon green hand wireframe.
5. `05_gesture_pinch_rotate_slices.png`: `PINCH_ROTATE` gesture advancing axial MRI slices in `content/forceps/` HUD panel.
6. `06_gesture_index_rotate_90.png`: `INDEX_ROTATE_90` pose showing MRI slice rotated at `90 deg` / `180 deg` / `270 deg`.
7. `07_gesture_two_hand_zoom.png`: Two-hand `ZOOM` gesture enlarging MRI view (`Zoom: 1.5x+`).
8. `08_gesture_flick_and_3d_skull.png`: `book`/`vase`/`skull` detection displaying 36-frame 3D anatomical skull (`skull_preview_*.png`) responding to `FLICK_LEFT`/`FLICK_RIGHT`.
9. `09_gesture_tap_checklist.png`: `scissors` detection displaying 5-step checklist with `TAP` confirming a step (`[x]`).
10. `10_gesture_open_palm_dismiss.png`: `OPEN_PALM` dismissal hiding the content panel back to `IDLE`.
11. `11_safe_hide_timeout.png`: `TRACKING LOST (SAFE-HIDE)` red warning badge triggered after >1.5s target/hand loss.
12. `12_console_latency_and_pytest.png`: Terminal output of `./venv/bin/pytest -v` (24 passed) and quit/benchmark latency summary from `tools/benchmark_pipeline.py`.
13. `13_training_curves_and_confusion.png`: Generated after re-running `tools/train_detector.py` with `plots=True` (`runs/detect/train/results.png`, `confusion_matrix.png`) and plotting `GestureMLP` confusion matrix.

---

## 14. How to Run

Note: `README.md` is currently `not found` on disk; commands below are verified from `docs/SETUP_REPORT.md`, `requirements.txt`, `pytest.ini`, and script entrypoints.

### Environment Setup (Python 3.10 / 3.11)
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./venv/bin/python tools/check_env.py
```

### Run Main Interactive Application
```bash
./venv/bin/python -m ar_assist.main
```
Keyboard controls inside the `"AR-Assist HUD"` window (`ar_assist/main.py:170-178`):
- `q`: Quit and export session latency CSV to `logs/`.
- `d`: Toggle on-screen debug info (`has_obj`, `fist_held`, `events`, `clutch_timer`, `Detections`).
- `s`: Save frame screenshot to `logs/snapshot_<timestamp>.png`.

### Run Automated Tests and Benchmark
```bash
./venv/bin/pytest -v
./venv/bin/python tools/benchmark_pipeline.py
```

### Run Offline Content & Training Utilities
```bash
./venv/bin/python tools/make_placeholder_content.py     # Generate placeholder slices/checklist
./venv/bin/python tools/render_anatomical_skull.py      # Render 36 skull frames to content/skull_model/
./venv/bin/python tools/calibrate_gloves.py             # Synthetic glove trial calibration -> config.yaml
./venv/bin/python tools/record_gesture_data.py          # Webcam gesture CSV recorder -> data/gestures.csv
./venv/bin/python tools/train_gesture_classifier.py     # Train GestureMLP -> models/gesture_mlp.pt
./venv/bin/python tools/train_detector.py               # Generate synthetic dataset & train YOLOv8 -> models/best.pt
```

---

## 15. Known Issues, Limitations, and TODO/FIXME Comments

- **TODO / FIXME / XXX / HACK comments:** `not found` (0 matches across `ar_assist/`, `tools/`, `tests/`, `config.yaml`, `docs/`).
- **Known code & architecture limitations found during inspection:**
  1. **COCO surrogate weights active instead of surgical detector:** `config.yaml` line 6 sets `detector.weights: yolov8n.pt` with COCO class aliases (`toothbrush -> forceps`, `book -> skull`, etc.), leaving the custom `models/best.pt` unused unless `config.yaml` is manually changed.
  2. **Synthetic training data gap (detector & gesture MLP):** `models/best.pt` was trained on 160 train / 35 val OpenCV geometric line drawings (`tools/train_detector.py`), and `models/gesture_mlp.pt` was trained solely on augmented canonical hand vectors (`tools/train_gesture_classifier.py`) because `data/gestures.csv` (`not found`) was never collected.
  3. **Missing ONNX artifact:** `ar_assist/gesture_model.py` implements ONNX Runtime loading, but `models/gesture_mlp.onnx` does not exist on disk because ONNX export is skipped when `onnxscript` is absent.
  4. **Unused profile selector in `config.yaml`:** `config.yaml` defines `profiles.active: surgical_gloves` and `profiles.bare_hands`, but `ar_assist/` modules only read top-level `gestures:` and `state:` keys directly rather than resolving `profiles.active`.
  5. **`README.md` deleted from working tree:** `git status` shows `D README.md` locally.
  6. **2D OpenCV window bottleneck & lack of XR front-end:** `cv2.imshow` + `cv2.waitKey(1)` consumes ~12.1-12.7 ms per frame in live logs (capping async live runs near ~29-33 FPS), and there is no 3D stereo Unity/OpenXR headset client or spatial tracking.
  7. **Static threshold checks in `gestures.py`:** `count_extended_fingers` uses `abs(thumb_tip[0] - index_mcp[0])` along image X only (`gestures.py:43`), which varies with hand rotation/yaw, and `check_index_pointing_direction` runs even in `IDLE` (emits `INDEX_ROTATE_90`, though `state.py` drops commands outside `ACTIVE`).
