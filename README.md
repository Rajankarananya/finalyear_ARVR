# AR-Assist: Touchless Augmented Reality HUD for Sterile Medical Environments

AR-Assist is a real-time, touchless augmented reality heads-up display (HUD) interface designed for clinicians in sterile surgical environments. The system detects medical instruments and anatomical models in the visual field using YOLOv8, detects bare or gloved hand micro-gestures using MediaPipe hand landmarks with geometric scale-invariant rules, and renders an anchored HUD overlay positioned next to the detected object. The interaction is protected by an intentional fist clutch to prevent accidental activation, allowing clinicians to inspect imaging slices, preview 3D anatomical models, and verify safety checklists completely hands-free.

---

## Folder Layout

```
finalyear_ARVR/
  README.md                     # Project documentation & setup instructions
  requirements.txt              # Pinned Python package dependencies
  .gitignore                    # Git exclusions (venv, weights, data, caches)
  config.yaml                   # Tunable thresholds, timings & content mappings
  pytest.ini                    # Test runner configuration
  ar_assist/
    __init__.py
    gestures.py                 # MediaPipe landmarks -> gesture recognition (pure rules)
    detector.py                 # YOLOv8 + ByteTrack object tracking & gaze selection
    context.py                  # Object-to-HUD content mapping & command dispatch
    state.py                    # Interaction state machine (IDLE, CLUTCH_ARMED, ACTIVE, SAFE_HIDE)
    hud.py                      # OpenCV semi-transparent overlay rendering & status strip
    metrics.py                  # Profiling timer for FPS and latency benchmarking
    logger.py                   # Anonymized session telemetry logger
    main.py                     # Main interactive application loop
  content/                      # Interactive asset content
    forceps/                    # CT/MRI slice series images
    skull_model/                # 360-degree 3D rotation preview frames
    scissors/                   # Surgical safety checklist
    README.md                   # Asset replacement guidelines
  models/                       # Custom trained YOLO weights (e.g., best.pt)
  data/                         # Gesture dataset CSVs & image captures
  logs/                         # Session event logs and latency benchmarks
  tools/
    check_env.py                # Environment verification & camera diagnostics
    make_placeholder_content.py # Generates synthetic slices, 3D frames & checklists
    record_gesture_data.py      # Webcam tool to log landmark CSV data for ML training
  tests/
    test_gestures.py            # Unit tests for landmark rules, scale & gestures
    test_state.py               # Unit tests for clutch hold, dismissal & SAFE_HIDE
    test_context.py             # Unit tests for content mapping & command dispatch
  docs/
    SETUP_REPORT.md             # Environment, test reports & student hand-off guide
```

---

## Environment & Setup

### Requirements
- **Python**: 3.10 or 3.11 (Python 3.11 recommended for MediaPipe stability).
- **OS**: macOS (Apple Silicon / Intel), Windows 10/11, or Linux.
- **Hardware**: Standard laptop webcam or USB camera.

### macOS & Linux Setup
```bash
# 1. Clone repository and navigate to folder
git clone https://github.com/Rajankarananya/finalyear_ARVR.git
cd finalyear_ARVR

# 2. Create Python 3.11 virtual environment
python3.11 -m venv venv
source venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Verify environment and camera access
python tools/check_env.py
```

### Windows Setup
```cmd
:: 1. Navigate to directory
cd finalyear_ARVR

:: 2. Create virtual environment with Python 3.11
py -3.11 -m venv venv
venv\Scripts\activate

:: 3. Install pinned dependencies
pip install -r requirements.txt

:: 4. Verify environment
python tools/check_env.py
```

---

## How to Run

1. Generate or refresh placeholder content:
   ```bash
   python tools/make_placeholder_content.py
   ```
2. Launch the AR-Assist main application:
   ```bash
   python -m ar_assist.main
   ```
3. Run the unit test suite:
   ```bash
   pytest
   ```

---

## Interactive Controls

### Micro-Gestures
- **FIST (Clutch)**: Clench fist and hold for 0.5s to arm the HUD (`CLUTCH_ARMED` -> `ACTIVE`).
- **OPEN_PALM**: Hold open hand for 0.3s to dismiss HUD back to `IDLE`.
- **FLICK_RIGHT / FLICK_LEFT**: Step forward or backward through slices / checklist items.
- **PINCH_ROTATE**: Continuously scroll slices or rotate 3D preview model.
- **ZOOM (Two Hands)**: Adjust slice zoom factor.
- **TAP**: Confirm active checklist item.

### Keyboard Shortcuts
- `q`: Quit the application and print latency/FPS benchmark report.
- `d`: Toggle debug landmark overlay on screen.
- `s`: Save a snapshot frame into `logs/`.

---

## Project Status

- [x] Python 3.11 virtual environment with pinned packages (`opencv-python`, `mediapipe`, `ultralytics`, `onnxruntime`, `numpy`, `pyyaml`, `pytest`).
- [x] Scale-invariant hand landmark normalization and rule-based micro-gesture recognizer (gestures are implemented as rules; live accuracy trials are still to be done).
- [x] YOLOv8 tracker integration with automatic fallback: the detector currently uses the pretrained COCO `yolov8n.pt` model as a placeholder (`scissors` and `cell phone` stand in for instruments); a custom surgical detector is NOT yet trained.
- [x] Deterministic 4-state interaction state machine with clutch hold and timeout safety (`SAFE_HIDE`).
- [x] Object-to-HUD context mapping with view state preservation.
- [x] OpenCV HUD renderer with moving-average jitter smoothing and semi-transparent overlay.
- [x] Real-time latency instrumentation logging to CSV: processing latency is about 52 ms (target of 150 ms met); live frame rate is about 19 FPS on a laptop webcam (target of 30 FPS not yet met).
- [x] Anonymized session telemetry logger.
- [x] Asset content: `content/forceps` holds 25 real slices exported from the 3D Slicer `MRHead` sample dataset, and the `skull_model` frames are still synthetic placeholders (36 frames).
- [x] 100% passing unit test suite (19/19 tests in pytest).
- [ ] Custom trained surgical instrument detector (`best.pt` in `models/`).
- [ ] Trained MLP/GRU gesture classifier (data collection stub prepared in `tools/record_gesture_data.py`).
- [ ] Volunteer usability study with surgical gloves.
- [ ] Unity XR headset client integration.

---

## Credits & Attributions

- MRI sample data: MRHead from 3D Slicer (slicer.org)
