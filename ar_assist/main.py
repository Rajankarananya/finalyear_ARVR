"""Main runtime loop integrating detector, gestures, state machine, and HUD.

Provides interactive camera loop with keyboard controls:
  'q': Quit application & export metrics summary
  'd': Toggle debug landmark overlay
  's': Capture screenshot into logs/
"""

import os
import sys
import time
import yaml
import cv2
import numpy as np

from ar_assist.camera import CameraStream
from ar_assist.detector import ObjectDetector, pick_active
from ar_assist.gestures import GestureRecognizer
from ar_assist.state import InteractionStateMachine, AppState
from ar_assist.context import ContextManager
from ar_assist.hud import HUDOverlay
from ar_assist.metrics import MetricsCollector
from ar_assist.logger import SessionLogger


def load_config(path: str = "config.yaml") -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    print(f"[Main] Warning: {path} not found, using default configuration.")
    return {}


def run(config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    cam_cfg = config.get("camera", {})
    cam_idx = cam_cfg.get("index", 0)
    width = cam_cfg.get("width", 640)
    height = cam_cfg.get("height", 480)

    print("=" * 65)
    print("AR-Assist: Sterile Touchless HUD System Initializing...")
    print("=" * 65)

    # Initialize submodules
    detector = ObjectDetector(config)
    gesture_rec = GestureRecognizer(config)
    state_machine = InteractionStateMachine(config)
    context_mgr = ContextManager(config)
    hud = HUDOverlay(config)
    metrics = MetricsCollector()
    logger = SessionLogger()

    # Initialize Camera with native backend and threaded buffer
    cam = CameraStream(index=cam_idx, width=width, height=height, target_fps=30)

    if not cam.isOpened():
        print(f"\n[ERROR] Could not open camera {cam_idx}.")
        print("  - Check that a webcam is connected.")
        print("  - On macOS, ensure Camera permissions are granted to the terminal.")
        print("  - You can still run pytest unit tests: `pytest`")
        metrics.save_summary_and_report()
        return

    show_debug = False
    last_state = AppState.IDLE
    last_gesture_name = "NONE"

    print("\nSystem running. Controls:")
    print("  'q': Quit & print performance report")
    print("  'd': Toggle debug landmark metrics")
    print("  's': Save screenshot to logs/\n")

    try:
        while True:
            # 1. Stage: Capture
            with metrics.time_stage("capture"):
                ret, frame = cam.read()

            if not ret or frame is None:
                # In threaded mode, give a short moment if starting up
                time.sleep(0.01)
                continue

            # Mirror horizontally for natural mirror interaction
            frame = cv2.flip(frame, 1)
            now = time.time()

            # 2. Stage: Detection
            with metrics.time_stage("detection"):
                detections = detector.track(frame)

            # 3. Stage: Gestures
            with metrics.time_stage("gestures"):
                gesture_events, raw_landmarks = gesture_rec.process_frame(frame, now)
                hand_center = None
                if raw_landmarks:
                    pts = raw_landmarks[0].landmark
                    h_px, w_px = frame.shape[:2]
                    hand_center = (pts[9].x * w_px, pts[9].y * h_px)

            # 4. Pick active object
            with metrics.time_stage("logic"):
                active_det = pick_active(detections, frame.shape, hand_center)
                has_obj = (active_det is not None)
                has_hand = (len(raw_landmarks) > 0)
                fist_held = gesture_rec.fist_held

                # 5. State machine update
                current_state, commands = state_machine.update(
                    now, has_obj, has_hand, gesture_events, fist_held=fist_held
                )

                if current_state != last_state:
                    logger.log_state_change(last_state, current_state)
                    last_state = current_state

                # 6. Command conversion & dispatch
                content = None
                view_state = None
                if active_det is not None:
                    content = context_mgr.get_content(active_det.class_name)
                    view_state = context_mgr.get_view_state(active_det.class_name)

                    for cmd_event in commands:
                        last_gesture_name = cmd_event.name
                        cmd = context_mgr.to_command(content.content_type, cmd_event)
                        if cmd is not None:
                            context_mgr.apply_command(cmd, content, view_state, cmd_event)
                            hud.trigger_flash(cmd.replace("_", " "))
                            logger.log_command(current_state, cmd_event.name, cmd)

                if gesture_events:
                    last_gesture_name = gesture_events[-1].name

            # 7. Stage: HUD Overlay & Debug
            with metrics.time_stage("hud"):
                debug_info = []
                if show_debug:
                    ev_names = [e.name for e in gesture_events]
                    debug_info.append(
                        f"has_obj: {has_obj} | fist_held: {fist_held} | state: {current_state.value}"
                    )
                    debug_info.append(
                        f"events: {ev_names} | clutch_timer: {state_machine.clutch_timer:.2f}s"
                    )
                    debug_info.append(f"Detections: {len(detections)} | Target: {active_det.class_name if active_det else 'None'}")
                    if raw_landmarks:
                        import mediapipe as mp
                        for lms in raw_landmarks:
                            mp.solutions.drawing_utils.draw_landmarks(
                                frame, lms, mp.solutions.hands.HAND_CONNECTIONS
                            )

                fps = metrics.end_frame()
                out_frame = hud.render(
                    frame=frame,
                    app_state=current_state,
                    active_det=active_det,
                    content=content,
                    view_state=view_state,
                    fps=fps,
                    last_gesture_name=last_gesture_name,
                    debug_info=debug_info if show_debug else None,
                )

            # 8. Stage: Display & Window Event Polling
            with metrics.time_stage("display"):
                cv2.imshow("AR-Assist HUD", out_frame)
                key = cv2.waitKey(1) & 0xFF

            # Keyboard controls
            if key == ord("q"):
                break
            elif key == ord("d"):
                show_debug = not show_debug
                print(f"[Main] Debug overlay: {'ON' if show_debug else 'OFF'}")
            elif key == ord("s"):
                snap_path = os.path.join("logs", f"snapshot_{int(time.time())}.png")
                cv2.imwrite(snap_path, out_frame)
                print(f"[Main] Screenshot saved: {snap_path}")

    finally:
        cam.release()
        cv2.destroyAllWindows()
        gesture_rec.close()
        print("\n[Main] Session terminated cleanly.")
        metrics.save_summary_and_report()


if __name__ == "__main__":
    run()
