# AR-Assist: Setup & First Build Verification Report

**Date**: 2026-10-22  
**Target Milestone**: 60% Core Implementation Demo  
**Repository**: [https://github.com/Rajankarananya/finalyear_ARVR.git](https://github.com/Rajankarananya/finalyear_ARVR.git)  
**System Environment**: macOS (Darwin 25.6.0, Apple Silicon arm64)

---

## 1. Environment & Installed Dependencies

Python 3.11.16 was installed via Homebrew to guarantee compatibility with MediaPipe (avoiding newer Python versions that lack prebuilt MediaPipe wheels). A clean virtual environment `venv` was created inside the project directory.

### Key Installed Package Versions
| Package | Pinned Version | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Python** | `3.11.16` | PASS | Homebrew arm64 build |
| **mediapipe** | `0.10.14` | PASS | Confirmed `mp.solutions.hands` is present and functional |
| **opencv-python** | `5.0.0.93` | PASS | Video capture, GUI and image transformations |
| **ultralytics** | `8.4.183` | PASS | YOLOv8 object tracking with ByteTrack |
| **onnxruntime** | `1.31.0` | PASS | Accelerated runtime support |
| **numpy** | `2.4.6` | PASS | Array operations & Euclidean landmark computations |
| **PyYAML** | `6.0.3` | PASS | Configuration parsing |
| **pytest** | `9.1.1` | PASS | Test automation framework |
| **torch** | `2.14.1` | PASS | PyTorch backend for YOLOv8 |

Full pinned dependencies are documented in [`requirements.txt`](../requirements.txt).

---

## 2. Core Architecture & Modules Built

All modules are written, modular, and kept strictly under 250 lines with comprehensive documentation:

1. **`ar_assist/gestures.py` (243 lines)**:
   - Scale-invariant hand landmark normalization using the wrist-to-middle-MCP distance as the scale denominator.
   - Micro-gesture classifiers: `FIST` (clutch), `OPEN_PALM` (dismiss), `PINCH` (select), `PINCH_ROTATE` (continuous angle delta), `TAP` (index depth stroke), `FLICK_LEFT` / `FLICK_RIGHT` (wrist velocity vector), and `ZOOM` (two-handed distance delta).
   - Temporal debounce mechanism (`stable_frames`) and cooldown guards.
   - Emits standardized `GestureEvent` dataclass objects.

2. **`ar_assist/detector.py` (130 lines)**:
   - YOLOv8 wrapper with persistent ByteTrack tracking.
   - Automatic fallback to pretrained `yolov8n.pt` when `models/best.pt` is not yet present.
   - `pick_active`: Proximity selector targeting the object closest to the hand center (or frame center as a surrogate for head-gaze).

3. **`ar_assist/state.py` (120 lines)**:
   - 4-state deterministic state machine: `IDLE`, `CLUTCH_ARMED`, `ACTIVE`, `SAFE_HIDE`.
   - Timed clutch arming (`clutch_hold_s: 0.5s`) and palm dismissal (`palm_hold_s: 0.3s`).
   - Tracking timeout fail-safe (`lost_timeout_s: 0.5s`) transitioning to `SAFE_HIDE`, where all commands are suppressed.
   - Injectable clock architecture for unit testing without wall-clock sleeps.

4. **`ar_assist/context.py` (164 lines)**:
   - Config-driven mapping from detected classes to content assets.
   - Dynamic asset loaders for `slice_series` (CT/MRI images), `model_frames` (360-degree rotation previews), `checklist` (procedure items), and generic fallbacks.
   - Command matrix mapping gestures into context actions and maintaining `ViewState` (slice index, zoom level, checklist confirmations).

5. **`ar_assist/hud.py` (197 lines)**:
   - Semi-transparent overlay panel with configurable opacity using `cv2.addWeighted`.
   - Moving-average bounding box smoothing across frames to eliminate spatial jitter.
   - Dynamic visual renderers for images, checklists, and status telemetry.
   - Transient action flashes on command dispatch and `SAFE_HIDE` tracking loss warning badge.

6. **`ar_assist/metrics.py` (131 lines)**:
   - Stage-level timing context managers for `detection`, `gestures`, `logic`, and `hud`.
   - Computes rolling end-to-end latency and FPS.
   - Generates formatted terminal benchmark reports and exports timestamped CSV logs in `logs/latency_*.csv` with PASS/FAIL criteria against targets (<= 150 ms, >= 30 FPS).

7. **`ar_assist/logger.py` (42 lines)**:
   - Structured audit logger recording state changes and executed commands into `logs/session_*.log` without personal or patient data.

8. **`ar_assist/main.py` (180 lines)**:
   - Complete interactive per-frame pipeline with mirrored camera feed.
   - Keyboard bindings (`q` to quit, `d` to toggle debug landmark overlay, `s` to save screenshot).
   - Graceful handling of missing camera or models without crashing.

9. **`tools/make_placeholder_content.py` (120 lines)**:
   - Created 20 synthetic CT/MRI slices (`content/forceps/slice_001.png` - `020.png`).
   - Created 36 synthetic rotating 3D preview frames (`content/skull_model/skull_preview_000.png` - `035.png`).
   - Created surgical safety checklist (`content/scissors/checklist.txt`).

10. **`tools/record_gesture_data.py` (151 lines)**:
    - Data collection stub logging 21x3 normalized landmarks with keyboard labeling (0-6) into `data/gestures.csv` for training future MLP/GRU classifiers.

---

## 3. Test Results

Unit tests were executed using `pytest` without requiring a physical camera or live MediaPipe sensor feed:

```
tests/test_context.py::test_known_mapping_lookups PASSED                 [  5%]
tests/test_context.py::test_unknown_class_fallback PASSED                [ 10%]
tests/test_context.py::test_gesture_to_command_mapping PASSED            [ 15%]
tests/test_context.py::test_apply_command_view_state PASSED              [ 21%]
tests/test_detector.py::test_pick_active_hand_priority PASSED            [ 26%]
tests/test_detector.py::test_pick_active_center_fallback_when_no_hand PASSED [ 31%]
tests/test_detector.py::test_detector_ignore_classes_configuration PASSED [ 36%]
tests/test_gestures.py::test_hand_scale_computation PASSED               [ 42%]
tests/test_gestures.py::test_classify_open_palm PASSED                   [ 47%]
tests/test_gestures.py::test_classify_fist PASSED                        [ 52%]
tests/test_gestures.py::test_classify_pinch PASSED                       [ 57%]
tests/test_gestures.py::test_pinch_angle_change PASSED                   [ 63%]
tests/test_gestures.py::test_flick_direction_tracking PASSED             [ 68%]
tests/test_gestures.py::test_fist_held_boolean_persistent_across_cooldown PASSED [ 73%]
tests/test_state.py::test_clutch_activation_and_hold PASSED              [ 78%]
tests/test_state.py::test_clutch_early_release_aborts_to_idle PASSED     [ 84%]
tests/test_state.py::test_clutch_hold_with_short_dropout PASSED          [ 89%]
tests/test_state.py::test_open_palm_dismissal PASSED                     [ 94%]
tests/test_state.py::test_safe_hide_when_target_lost_and_no_commands PASSED [100%]

============================== 19 passed in 1.43s ==============================
```

**Result: 19 / 19 tests PASSED (100% pass rate).**

---

## 4. Git Connection Status

- Repository initialized on default branch: `main`.
- Remote origin configured: `https://github.com/Rajankarananya/finalyear_ARVR.git`.
- `git fetch origin` completed: remote repository is currently empty (0 commits, no conflicting branches).
- **No commits or pushes were performed** in accordance with project pair-programming rules.

---

## 5. Verification Limitations & Environment Specifics

- **Webcam Authorization**: On macOS, opening the camera inside a sandboxed terminal process requires granting macOS camera access permissions under `System Settings > Privacy & Security > Camera`. When run from your terminal window directly (`python -m ar_assist.main`), macOS will prompt for camera access.
- **Model Weights**: Custom weights (`models/best.pt`) are not present yet; the system automatically falls back to `yolov8n.pt`.

---

## 6. Things You Must Do By Hand (Next Steps)

1. **Dataset Capture**:
   - Capture 30 to 50 webcam photos per instrument/anatomical class (e.g., scissors, forceps, scalpel, anatomical skull).
   - Annotate in Roboflow and combine with an open-access surgical instrument dataset (YOLOv8 format). Keep classes to 4–6 total.
2. **Model Training in Google Colab**:
   - Train `yolov8n.pt` for ~50 epochs on Google Colab GPU.
   - Download the trained `best.pt` and place it at `models/best.pt`.
3. **Anatomical 3D Model Frames**:
   - Render 36 frame previews of an anatomical STL/OBJ model (in 10-degree increments) into `content/skull_model/`.
4. **Tune Gesture Thresholds in `config.yaml`**:
   - Perform 20 trials per gesture wearing surgical gloves to calibrate `pinch_threshold`, `clutch_hold_s`, and `flick_velocity`.
5. **Update Mapping in `config.yaml`**:
   - Match the class names in `config.yaml` under `content.mapping` with your trained detector classes.
