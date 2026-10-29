"""Object detector and tracker wrapping YOLOv8 with ByteTrack.

Detects instruments or anatomical models, maintains persistent track IDs,
and selects the active object using hand-proximity or simulated head-gaze center.
"""

from dataclasses import dataclass
import os
import math
import numpy as np


@dataclass
class Detection:
    track_id: int
    class_name: str
    conf: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


class ObjectDetector:
    """YOLOv8 tracking wrapper with automatic weights fallback."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        det_cfg = cfg.get("detector", {})
        custom_weights = det_cfg.get("weights", "models/best.pt")
        self.conf_thresh = det_cfg.get("conf", 0.5)
        self.tracker_config = det_cfg.get("tracker", "bytetrack.yaml")
        ignore_list = det_cfg.get("ignore_classes", [])
        self.ignore_classes = {str(c).lower().strip() for c in ignore_list if c}

        # Resolve weights path
        if os.path.exists(custom_weights):
            self.weights_path = custom_weights
            print(f"[Detector] Loading custom weights: {self.weights_path}")
        else:
            self.weights_path = "yolov8n.pt"
            print(f"[Detector] Custom weights '{custom_weights}' not found. Falling back to: {self.weights_path}")

        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.weights_path)
        except Exception as e:
            print(f"[Detector] Warning: Could not initialize YOLO model: {e}")

    def track(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run tracking on a single frame and return standardized Detections."""
        if self.model is None or frame_bgr is None:
            return []

        try:
            results = self.model.track(
                frame_bgr,
                persist=True,
                tracker=self.tracker_config,
                conf=self.conf_thresh,
                verbose=False,
            )
        except Exception as e:
            # Fallback to standard predict if tracker yaml fails or single frame
            try:
                results = self.model.predict(frame_bgr, conf=self.conf_thresh, verbose=False)
            except Exception as e_pred:
                print(f"[Detector] Inference error: {e_pred}")
                return []

        detections: list[Detection] = []
        if not results or len(results) == 0:
            return detections

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        names = res.names
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        track_ids = None
        if hasattr(boxes, "id") and boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)

        for i in range(len(boxes)):
            c_id = int(cls_ids[i])
            c_name = names.get(c_id, str(c_id)) if names else str(c_id)
            if c_name.lower() in self.ignore_classes:
                continue
            t_id = int(track_ids[i]) if track_ids is not None else (i + 1)
            c_conf = float(confs[i])
            x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
            detections.append(Detection(track_id=t_id, class_name=c_name, conf=c_conf, bbox=(x1, y1, x2, y2)))

        return detections


def pick_active(
    detections: list[Detection],
    frame_shape: tuple[int, int] | tuple[int, int, int],
    hand_center: tuple[float, float] | None = None,
) -> Detection | None:
    """Select active object from detections.
    
    Priority rule:
    1. If a hand is present, pick the detection closest to hand center.
    2. Otherwise, pick the detection closest to the frame center (approximating
       head-gaze until an eye/head tracking XR headset is integrated).
    """
    if not detections:
        return None

    h, w = frame_shape[:2]
    if hand_center is not None:
        target_x, target_y = hand_center
    else:
        # Default to frame center as proxy for surgeon head-gaze
        target_x, target_y = (w / 2.0, h / 2.0)

    best_det = None
    min_dist_sq = float("inf")

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        box_cx = (x1 + x2) / 2.0
        box_cy = (y1 + y2) / 2.0
        dist_sq = (box_cx - target_x) ** 2 + (box_cy - target_y) ** 2
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_det = det

    return best_det
