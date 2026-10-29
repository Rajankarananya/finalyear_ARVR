"""Dataset recording tool for training future gesture classifiers (MLP / GRU).

Streams webcam input, tracks hand landmarks with MediaPipe, normalises
coordinates by wrist-to-middle-MCP hand scale, and logs 63 landmark coordinates
(21 points x [x, y, z]) along with the pressed numeric gesture label into
`data/gestures.csv`.

Keyboard controls:
  0: FIST
  1: OPEN_PALM
  2: PINCH
  3: PINCH_ROTATE
  4: TAP
  5: FLICK_LEFT
  6: FLICK_RIGHT
  q: Quit recording
"""

import os
import sys
import csv
import time
import cv2
import yaml
import numpy as np


def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def main() -> None:
    try:
        import mediapipe as mp
    except ImportError:
        print("Error: MediaPipe is required to record gesture data.")
        sys.exit(1)

    cfg = load_config()
    cam_cfg = cfg.get("camera", {})
    gest_cfg = cfg.get("gestures", {})

    cam_idx = cam_cfg.get("index", 0)
    width = cam_cfg.get("width", 640)
    height = cam_cfg.get("height", 480)

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "gestures.csv")

    header = []
    for i in range(21):
        header.extend([f"lm_{i}_x", f"lm_{i}_y", f"lm_{i}_z"])
    header.append("label")

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    cap = cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        print(f"Error: Could not open camera {cam_idx}")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=gest_cfg.get("detection_conf", 0.6),
        min_tracking_confidence=gest_cfg.get("tracking_conf", 0.6),
    )

    print("=" * 60)
    print("AR-Assist: Gesture Data Recorder")
    print("Press 0-6 to log the current hand frame:")
    print("  0: FIST, 1: OPEN_PALM, 2: PINCH, 3: PINCH_ROTATE, 4: TAP, 5: FLICK_L, 6: FLICK_R")
    print("Press 'q' to quit.")
    print(f"Saving samples to: {csv_path}")
    print("=" * 60)

    current_label = -1
    label_names = {
        0: "FIST", 1: "OPEN_PALM", 2: "PINCH", 3: "PINCH_ROTATE",
        4: "TAP", 5: "FLICK_L", 6: "FLICK_R"
    }
    sample_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        normalized_row = None

        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

            # Landmarks: wrist=0, middle_mcp=9
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)
            wrist = pts[0]
            middle_mcp = pts[9]
            hand_scale = float(np.linalg.norm(middle_mcp[:2] - wrist[:2]))
            if hand_scale < 1e-4:
                hand_scale = 1.0

            # Center relative to wrist and scale by hand size
            norm_pts = (pts - wrist) / hand_scale
            normalized_row = norm_pts.flatten().tolist()

        # Display info
        status_text = f"Samples: {sample_count} | Active: {label_names.get(current_label, 'None')}"
        cv2.putText(frame, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 0-6 to record sample, 'q' to quit", (20, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Record Gesture Data", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord(str(i)) for i in range(7)]:
            label_val = int(chr(key))
            current_label = label_val
            if normalized_row is not None:
                row_to_write = normalized_row + [label_val]
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(row_to_write)
                sample_count += 1
                print(f"Logged sample #{sample_count} for label {label_val} ({label_names[label_val]})")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Session finished. Total samples recorded: {sample_count}")


if __name__ == "__main__":
    main()
