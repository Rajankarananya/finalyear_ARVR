# AR-Assist: Touchless Augmented Reality HUD for Sterile Medical Environments

AR-Assist is a Python-based touchless augmented reality heads-up display (HUD) prototype designed for sterile clinical and surgical environments. Using a standard webcam, the system detects and tracks objects with YOLOv8 + ByteTrack, extracts 21-point hand landmarks with MediaPipe Hands, gates interaction behind an intentional fist clutch state machine to prevent accidental triggers, and renders an object-anchored OpenCV HUD displaying axial brain MRI slices, 3D anatomical skull rotation previews, and surgical checklists.

---

## Folder Structure

```text
finalyear_ARVR/
├── README.md                        # Project overview, setup, controls, and status
├── config.yaml                      # Runtime thresholds, timings, aliases, and content mappings
├── requirements.txt                 # Pinned Python 3.11 dependencies
├── pytest.ini                       # Pytest configuration
├── .gitignore                       # Git exclusions (venv, caches, weights, logs, datasets)
├── ar_assist/
│   ├── __init__.py
│   ├── camera.py                    # Threaded non-blocking OpenCV camera stream
│   ├── detector.py                  # YOLOv8 + ByteTrack tracking, aliasing, and pick_active()
│   ├── gestures.py                  # MediaPipe landmarks, scale normalization, rules & MLP fusion
│   ├── gesture_model.py             # 4-layer GestureMLP (PyTorch / ONNX Runtime wrapper)
│   ├── state.py                     # 4-state clutch & SAFE_HIDE finite state machine
│   ├── context.py                   # Asset loader, gesture-to-command dispatch, and ViewState
│   ├── hud.py                       # 2D OpenCV semi-transparent HUD & hand wireframe overlay
│   ├── metrics.py                   # Per-stage latency & FPS profiler (logs/latency_*.csv)
│   ├── logger.py                    # Event-only session logger (logs/session_*.log)
│   └── main.py                      # Main interactive webcam application loop
├── content/
│   ├── forceps/                     # 25 axial brain MRI slices (3D Slicer MRHead sample)
│   ├── skull_model/                 # 36 rendered 3D anatomical skull frames (10 deg steps)
│   ├── scissors/checklist.txt       # 5-step surgical safety checklist
│   └── README.md                    # Asset format and replacement notes
├── models/                          # Saved weights (best.pt, gesture_mlp.pt)
├── data/                            # Gesture / synthetic YOLO dataset directory
├── logs/                            # Session event logs and latency CSVs
├── tools/
│   ├── check_env.py                 # Python version, package, and camera verification
│   ├── benchmark_pipeline.py        # 60-frame synthetic pipeline latency/FPS benchmark
│   ├── make_placeholder_content.py  # Generates synthetic slices, wireframe frames, checklist
│   ├── render_anatomical_skull.py   # Renders 36 Phong-shaded 3D skull preview frames
│   ├── calibrate_gloves.py          # Synthetic glove dilation calibration -> config.yaml
│   ├── record_gesture_data.py       # Webcam landmark CSV recorder -> data/gestures.csv
│   ├── train_gesture_classifier.py  # Trains GestureMLP on augmented canonical hands
│   └── train_detector.py            # Generates synthetic instrument images & trains YOLOv8
├── tests/
│   ├── test_context.py              # Content lookup, fallback, command & scroll-dampening tests
│   ├── test_detector.py             # Active target selection & ignored-class tests
│   ├── test_gestures.py             # Scale invariance, static/dynamic gestures, 4-way pointing
│   ├── test_hud.py                  # Rotation/zoom image blitting & SAFE_HIDE rendering tests
│   └── test_state.py                # Clutch arming, grace window, palm dismiss & SAFE_HIDE tests
└── docs/
    └── SETUP_REPORT.md              # Initial setup verification report
```

---

## Environment & Setup

### Prerequisites
- **Python**: `3.10` or `3.11` (`3.11` recommended for `mediapipe==0.10.14` compatibility).
- **Hardware**: Laptop webcam or USB RGB camera.
- **OS**: macOS (`cv2.CAP_AVFOUNDATION`), Linux, or Windows.

### Installation (macOS / Linux)
```bash
git clone https://github.com/Rajankarananya/finalyear_ARVR.git
cd finalyear_ARVR

python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
python tools/check_env.py
```

### Installation (Windows)
```cmd
cd finalyear_ARVR
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python tools\check_env.py
```

---

## How to Run

### Launch the Live HUD Application
```bash
python -m ar_assist.main
```
*(If your shell does not activate the venv, run `./venv/bin/python -m ar_assist.main`.)*

### Run Unit Tests
```bash
pytest -v
```

### Run Offline Tools & Benchmarks
```bash
python tools/benchmark_pipeline.py          # 60-frame headless synthetic benchmark
python tools/render_anatomical_skull.py     # Re-render 36 skull preview frames
python tools/calibrate_gloves.py            # Run synthetic glove calibration & update config.yaml
python tools/record_gesture_data.py         # Record labeled hand landmarks to data/gestures.csv
python tools/train_gesture_classifier.py    # Train GestureMLP -> models/gesture_mlp.pt
python tools/train_detector.py              # Train YOLOv8 on synthetic surgical drawings -> models/best.pt
```

---

## Controls & Interaction Flow

### Interaction State Machine (`ar_assist/state.py`)
1. **`IDLE`**: Tracks objects and hands; shows `[STANDBY]` HUD if `hud.preview_in_idle: true` until dismissed. No navigation commands are executed.
2. **`CLUTCH_ARMED`**: Entered when an object is tracked and a **`FIST`** is held; tolerates up to `0.35 s` brief dropouts (`clutch_grace_s`).
3. **`ACTIVE`**: Engaged after holding `FIST` for `0.45 s` (`clutch_hold_s`). Dispatches gesture commands to the active object's HUD.
4. **`SAFE_HIDE`**: Entered if the target object or hand is lost for longer than `1.5 s` (`lost_timeout_s`). All commands are locked until tracking resumes without a fist.

### Micro-Gestures (`ar_assist/gestures.py`)
- **`FIST` (Clutch)**: Clench all fingers and hold for `0.45 s` to arm and activate the HUD.
- **`OPEN_PALM` (Dismiss)**: Hold open hand for `0.30 s` to dismiss the HUD and return to `IDLE`.
- **`INDEX_ROTATE_90`**: Close fist with only the index finger extended to orient image slices in `90°` increments:
  - Up = `0°` (straight), Right = `90°`, Down = `180°`, Left = `270°`.
- **`PINCH_ROTATE`**: Touch thumb and index tips and rotate wrist to smoothly scroll slices or 3D skull frames (`25°` accumulation threshold, `0.18 s` rate limit).
- **`FLICK_LEFT` / `FLICK_RIGHT`**: Horizontal wrist flick to step backward/forward through slices, 3D frames, or checklist items.
- **`ZOOM` (Two Hands)**: Spread or pinch index fingertips across two hands to adjust image zoom (`0.5x`–`3.0x`).
- **`TAP`**: Quick index finger dip to confirm the active checklist step.

### Keyboard Shortcuts (`ar_assist/main.py`)
- `q`: Quit and export session latency summary to `logs/latency_*.csv`.
- `d`: Toggle on-screen debug telemetry (`has_obj`, `fist_held`, `events`, `clutch_timer`, `Detections`).
- `s`: Save a screenshot to `logs/snapshot_<timestamp>.png`.

---

## Current Project Status & Honest Limitations

- **Detector (`config.yaml` & `ar_assist/detector.py`)**: Currently configured to run pretrained COCO `yolov8n.pt` with surgical `class_aliases` (e.g., `toothbrush`/`fork`/`spoon`/`remote` -> `forceps`, `knife` -> `scalpel`, `book`/`vase`/`bowl`/`teddy bear` -> `skull`). Custom fine-tuned weights (`models/best.pt`) also exist, trained on 160 train / 35 val synthetic OpenCV-rendered surgical tool images (reaching `72.22%` mAP@50, `61.49%` precision, `79.40%` recall on that synthetic validation split), not yet validated on real surgical video.
- **Gesture Recognition**: Hybrid rule-based geometry + `GestureMLP` (`models/gesture_mlp.pt`, trained on 8,400 synthetic augmented hand samples; real webcam `data/gestures.csv` and live confusion matrices have not yet been collected). Surgical glove settings in `config.yaml` (`surgical_gloves` profile) are tuned from synthetic dilation trials (`tools/calibrate_gloves.py`).
- **Performance (measured in `logs/latency_*.csv`)**:
  - **Live webcam (`async_mode: true`)**: ~`31.5–35.2 ms` mean end-to-end latency (`<= 150 ms` target met) and ~`28.7–32.9 FPS` (`>= 30 FPS` borderline/met across 7 of 8 async live runs).
  - **Headless synthetic benchmark (`tools/benchmark_pipeline.py`)**: ~`12.5 ms` end-to-end latency and ~`86.0 FPS` (without GUI display overhead or hand landmarks).
- **Automated Tests**: `24 / 24` unit tests passing in `pytest`.
- **Not Yet Implemented**: Unity / OpenXR 3D headset front-end, spatial anchors, real DICOM/PACS connectivity, and formal user studies (SUS / NASA-TLX).

---

## Credits & Attributions

- MRI sample data: `MRHead` from 3D Slicer (`slicer.org`)
