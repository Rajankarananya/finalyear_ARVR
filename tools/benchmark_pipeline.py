"""Synthetic benchmark to evaluate all 6 pipeline stages and throughput FPS.

Tests the complete pipeline (Capture, Detection, Gestures, Logic, HUD, Display)
across 60 frames and prints the detailed stage latency table and end-to-end FPS.
"""

import os
import sys
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ar_assist.detector import ObjectDetector, pick_active
from ar_assist.gestures import GestureRecognizer
from ar_assist.state import InteractionStateMachine, AppState
from ar_assist.context import ContextManager
from ar_assist.hud import HUDOverlay
from ar_assist.metrics import MetricsCollector


def run_benchmark(num_frames: int = 60) -> str:
    print("=" * 65)
    print(f"Running AR-Assist Pipeline Benchmark ({num_frames} frames)...")
    print("=" * 65)

    config = {
        "detector": {"ignore_classes": ["person"], "conf": 0.4, "async_mode": True},
        "gestures": {"detection_conf": 0.5, "tracking_conf": 0.5},
        "hud": {"panel_width": 260, "panel_opacity": 0.65},
        "content": {"root": "content", "mapping": {"scissors": {"type": "checklist", "path": "content/scissors/checklist.txt"}}},
    }

    detector = ObjectDetector(config)
    gestures = GestureRecognizer(config)
    sm = InteractionStateMachine(config)
    cm = ContextManager(config)
    hud = HUDOverlay(config)
    metrics = MetricsCollector(history_len=num_frames)

    # Synthetic 640x480 frame with simulated scissors / instrument shape
    base_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(base_frame, (200, 180), (320, 300), (40, 40, 200), -1)
    cv2.putText(base_frame, "SURGICAL TEST SCISSORS", (150, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Warmup inference
    detector.track(base_frame)

    for i in range(num_frames):
        # 1. Capture stage (thread buffer read or frame clone)
        with metrics.time_stage("capture"):
            frame = base_frame.copy()

        now = time.time()

        # 2. Detection stage
        with metrics.time_stage("detection"):
            detections = detector.track(frame)

        # 3. Gestures stage
        with metrics.time_stage("gestures"):
            gesture_events, raw_landmarks = gestures.process_frame(frame, now)

        # 4. Logic stage
        with metrics.time_stage("logic"):
            active_det = pick_active(detections, frame.shape)
            state, cmds = sm.update(now, active_det is not None, len(raw_landmarks) > 0, gesture_events)
            content = cm.get_content(active_det.class_name) if active_det else None
            view_state = cm.get_view_state(active_det.class_name) if active_det else None

        # 5. HUD stage
        with metrics.time_stage("hud"):
            fps = metrics.end_frame()
            out_frame = hud.render(
                frame=frame,
                app_state=state,
                active_det=active_det,
                content=content,
                view_state=view_state,
                fps=fps,
            )

        # 6. Display stage (rendering/buffer synchronization)
        with metrics.time_stage("display"):
            # Simulate display window buffer flush without opening desktop GUI window
            _ = cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB)

    detector.close()
    report = metrics.save_summary_and_report()
    return report


if __name__ == "__main__":
    run_benchmark(60)
