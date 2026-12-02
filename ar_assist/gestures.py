"""MediaPipe hand landmark processing and rule-based gesture recognition.

Extracts normalized hand landmarks, classifies canonical micro-gestures:
- FIST (clutch trigger)
- OPEN_PALM (dismiss)
- PINCH / PINCH_ROTATE (selection & continuous parameter dial)
- TAP (confirm)
- FLICK_LEFT / FLICK_RIGHT (discrete stepping)
- ZOOM (two-handed scale)
"""

from dataclasses import dataclass
from collections import deque
import math
import time
import numpy as np


@dataclass
class GestureEvent:
    name: str
    value: float = 0.0
    confidence: float = 1.0
    timestamp: float = 0.0


def compute_hand_scale(pts: np.ndarray) -> float:
    """Compute hand scale as Euclidean distance between wrist (0) and middle MCP (9)."""
    wrist = pts[0][:2]
    middle_mcp = pts[9][:2]
    dist = float(np.linalg.norm(wrist - middle_mcp))
    return max(dist, 1e-5)


def count_extended_fingers(pts: np.ndarray, hand_scale: float) -> tuple[int, list[bool]]:
    """Determine extended status for 5 fingers (indices: wrist 0, thumb 4, index 8, middle 12, ring 16, pinky 20)."""
    wrist = pts[0][:2]
    fingers = []

    # Thumb: x-distance from index MCP (landmark 5) normalized by hand scale
    thumb_tip = pts[4][:2]
    index_mcp = pts[5][:2]
    thumb_ext = abs(thumb_tip[0] - index_mcp[0]) / hand_scale > 0.45
    fingers.append(thumb_ext)

    # 4 fingers: tip distance to wrist > MCP distance to wrist
    pairs = [(8, 5), (12, 9), (16, 13), (20, 17)]
    for tip_idx, mcp_idx in pairs:
        tip_dist = float(np.linalg.norm(pts[tip_idx][:2] - wrist))
        mcp_dist = float(np.linalg.norm(pts[mcp_idx][:2] - wrist))
        fingers.append(tip_dist > mcp_dist * 1.1)

    return sum(fingers), fingers


def compute_pinch_metric(pts: np.ndarray, hand_scale: float) -> tuple[float, float]:
    """Compute normalized thumb-index distance and thumb-index angle (degrees)."""
    t_tip = pts[4][:2]
    i_tip = pts[8][:2]
    dist = float(np.linalg.norm(t_tip - i_tip)) / hand_scale
    angle = math.degrees(math.atan2(i_tip[1] - t_tip[1], i_tip[0] - t_tip[0]))
    return dist, angle


def classify_static_pose(pts: np.ndarray, pinch_thresh: float = 0.25) -> str:
    """Classify instantaneous static pose into FIST, OPEN_PALM, PINCH, or NONE."""
    hand_scale = compute_hand_scale(pts)
    count, fingers = count_extended_fingers(pts, hand_scale)
    pinch_dist, _ = compute_pinch_metric(pts, hand_scale)

    # 0 fingers extended is definitionally FIST (the clutch)
    if count == 0:
        return "FIST"
    if pinch_dist < pinch_thresh:
        return "PINCH"
    if count >= 4 and fingers[1] and fingers[2]:  # at least index + middle extended
        return "OPEN_PALM"
    return "NONE"


def check_index_pointing_direction(pts: np.ndarray, hand_scale: float) -> int | None:
    """Detect if hand is in pointing pose (fist closed with index finger extended).
    
    Returns 90-degree increment orientation angle:
      - 0 deg   : Index pointing UP (straight along Y axis)
      - 90 deg  : Index pointing RIGHT (+X)
      - 180 deg : Index pointing DOWN (+Y)
      - 270 deg : Index pointing LEFT (-X)
    """
    wrist = pts[0][:2]
    index_tip = pts[8][:2]
    index_mcp = pts[5][:2]
    
    # Check index extended
    tip_dist = float(np.linalg.norm(index_tip - wrist))
    mcp_dist = float(np.linalg.norm(index_mcp - wrist))
    if tip_dist < mcp_dist * 1.15:
        return None

    # Check that middle, ring, pinky are curled inward
    curled = []
    for tip_idx, mcp_idx in [(12, 9), (16, 13), (20, 17)]:
        t_d = float(np.linalg.norm(pts[tip_idx][:2] - wrist))
        m_d = float(np.linalg.norm(pts[mcp_idx][:2] - wrist))
        curled.append(t_d < m_d * 1.20)
    if sum(curled) < 2:
        return None

    # Direction vector from index MCP to index TIP
    dx = float(index_tip[0] - index_mcp[0])
    dy = float(index_tip[1] - index_mcp[1])

    # In image coordinates, Y increases downward:
    if abs(dx) > abs(dy):
        # Horizontal: right (dx > 0) or left (dx < 0)
        return 90 if dx > 0 else 270
    else:
        # Vertical: up (dy < 0) -> straight (0 deg); down (dy > 0) -> 180 deg
        return 0 if dy < 0 else 180


class GestureRecognizer:
    """MediaPipe wrapper with temporal debounce, velocity, and dynamic gesture tracking."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        g_cfg = cfg.get("gestures", {})
        self.pinch_thresh = g_cfg.get("pinch_threshold", 0.25)
        self.stable_frames_req = g_cfg.get("stable_frames", 4)
        self.cooldown_s = g_cfg.get("cooldown_s", 0.5)
        self.flick_velocity = g_cfg.get("flick_velocity", 1.2)
        self.tap_window_s = g_cfg.get("tap_window_s", 0.3)

        self.last_fired_time = 0.0
        self.candidate_pose = "NONE"
        self.candidate_count = 0
        self.active_held_pose = "NONE"
        self.fist_held: bool = False

        self.wrist_history = deque(maxlen=6)   # (timestamp, wrist_x, hand_scale)
        self.index_history = deque(maxlen=8)   # (timestamp, index_y, index_z)
        self.last_pinch_angle: float | None = None
        self.prev_two_hand_dist: float | None = None

        # ML classifier instance (optional neural network model)
        model_path = g_cfg.get("model_path", "models/gesture_mlp.pt")
        self.ml_classifier = None
        try:
            from ar_assist.gesture_model import GestureClassifierInference
            clf = GestureClassifierInference(model_path)
            if clf.is_available():
                self.ml_classifier = clf
        except Exception:
            self.ml_classifier = None

        # MediaPipe instance (initialized lazily or if available)
        self.hands_solution = None
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands_solution = self.mp_hands.Hands(
                max_num_hands=g_cfg.get("max_hands", 2),
                min_detection_confidence=g_cfg.get("detection_conf", 0.6),
                min_tracking_confidence=g_cfg.get("tracking_conf", 0.6),
            )
        except Exception:
            self.hands_solution = None

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> tuple[list[GestureEvent], list]:
        """Process RGB frame via MediaPipe and return gesture events + raw landmarks."""
        now = time.time() if timestamp is None else timestamp
        if self.hands_solution is None:
            return [], []

        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands_solution.process(rgb)
        if not results.multi_hand_landmarks:
            self.reset_tracking()
            return [], []

        hands_pts = []
        for lms in results.multi_hand_landmarks:
            pts = np.array([[lm.x, lm.y, lm.z] for lm in lms.landmark], dtype=np.float32)
            hands_pts.append(pts)

        events = self.update_with_landmarks(hands_pts, now)
        return events, results.multi_hand_landmarks

    def reset_tracking(self) -> None:
        self.candidate_pose = "NONE"
        self.candidate_count = 0
        self.active_held_pose = "NONE"
        self.fist_held = False
        self.last_pinch_angle = None
        self.prev_two_hand_dist = None
        self.wrist_history.clear()
        self.index_history.clear()

    def update_with_landmarks(self, hands_pts: list[np.ndarray], now: float) -> list[GestureEvent]:
        """Pure-logic update driven by landmark arrays (callable from unit tests)."""
        events: list[GestureEvent] = []
        if not hands_pts:
            self.reset_tracking()
            return events

        primary = hands_pts[0]
        hand_scale = compute_hand_scale(primary)
        wrist_pos = primary[0]
        index_tip = primary[8]
        rule_pose = classify_static_pose(primary, self.pinch_thresh)
        raw_pose = rule_pose

        # Optional ML Neural Network fusion
        if self.ml_classifier is not None:
            norm_pts = (primary - wrist_pos) / hand_scale
            ml_pose, ml_conf = self.ml_classifier.predict(norm_pts.flatten())
            if ml_conf >= 0.85 and ml_pose in ("FIST", "OPEN_PALM", "PINCH"):
                # Preserve rule-verified OPEN_PALM to prevent artificial distortion during rapid flicks
                if not (rule_pose == "OPEN_PALM" and ml_pose == "FIST"):
                    raw_pose = ml_pose

        # 1. Update temporal queues
        self.wrist_history.append((now, float(wrist_pos[0]), hand_scale))
        self.index_history.append((now, float(index_tip[1]), float(index_tip[2])))

        # 2. Check Index Pointing 4-way 90-degree Rotation
        index_dir = check_index_pointing_direction(primary, hand_scale)
        if index_dir is not None:
            events.append(GestureEvent("INDEX_ROTATE_90", value=float(index_dir), confidence=0.95, timestamp=now))

        # 3. Check Two-Hand ZOOM
        if len(hands_pts) >= 2:
            tip1 = hands_pts[0][8][:2]
            tip2 = hands_pts[1][8][:2]
            dist = float(np.linalg.norm(tip1 - tip2))
            if self.prev_two_hand_dist is not None:
                delta = dist - self.prev_two_hand_dist
                if abs(delta) > 0.015:
                    direction = 1.0 if delta > 0 else -1.0
                    events.append(GestureEvent("ZOOM", value=direction, confidence=0.9, timestamp=now))
            self.prev_two_hand_dist = dist
        else:
            self.prev_two_hand_dist = None

        # 3. Check PINCH_ROTATE
        pinch_dist, current_angle = compute_pinch_metric(primary, hand_scale)
        if pinch_dist < self.pinch_thresh:
            if self.last_pinch_angle is not None:
                angle_diff = current_angle - self.last_pinch_angle
                # Normalize wrap-around (-180, 180)
                if angle_diff > 180:
                    angle_diff -= 360
                elif angle_diff < -180:
                    angle_diff += 360
                if abs(angle_diff) > 3.0:
                    events.append(GestureEvent("PINCH_ROTATE", value=angle_diff, confidence=0.85, timestamp=now))
            self.last_pinch_angle = current_angle
        else:
            self.last_pinch_angle = None

        # 4. Check TAP (rapid dip and return of index tip)
        if len(self.index_history) >= 4 and raw_pose in ("NONE", "OPEN_PALM"):
            t_first, y_first, _ = self.index_history[0]
            t_last, y_last, _ = self.index_history[-1]
            dt = t_last - t_first
            if 0.08 <= dt <= self.tap_window_s:
                y_vals = [h[1] for h in self.index_history]
                max_dip = max(y_vals) - min(y_vals)
                if max_dip / hand_scale > 0.25 and abs(y_last - y_first) / hand_scale < 0.12:
                    if now - self.last_fired_time > self.cooldown_s:
                        events.append(GestureEvent("TAP", value=1.0, confidence=0.85, timestamp=now))
                        self.last_fired_time = now
                        self.index_history.clear()

        # 5. Check FLICK_LEFT / FLICK_RIGHT (wrist x velocity)
        if len(self.wrist_history) >= 4 and raw_pose in ("NONE", "OPEN_PALM"):
            t0, x0, scale0 = self.wrist_history[0]
            t1, x1, _ = self.wrist_history[-1]
            dt = t1 - t0
            if 0.05 < dt < 0.35:
                norm_speed = ((x1 - x0) / scale0) / dt
                if abs(norm_speed) > self.flick_velocity:
                    if now - self.last_fired_time > self.cooldown_s:
                        name = "FLICK_RIGHT" if norm_speed > 0 else "FLICK_LEFT"
                        events.append(GestureEvent(name, value=float(norm_speed), confidence=0.9, timestamp=now))
                        self.last_fired_time = now
                        self.wrist_history.clear()

        # 6. Debounced Static Gestures (FIST, OPEN_PALM, PINCH)
        if raw_pose == self.candidate_pose:
            self.candidate_count += 1
        else:
            self.candidate_pose = raw_pose
            self.candidate_count = 1

        is_stable = (self.candidate_count >= self.stable_frames_req)
        self.fist_held = bool(is_stable and self.candidate_pose == "FIST")

        if is_stable:
            stable_name = self.candidate_pose
            if stable_name != "NONE":
                # Report event
                if stable_name != self.active_held_pose or (now - self.last_fired_time > self.cooldown_s):
                    events.append(GestureEvent(stable_name, value=1.0, confidence=0.95, timestamp=now))
                    self.last_fired_time = now
                self.active_held_pose = stable_name
        elif raw_pose == "NONE":
            self.active_held_pose = "NONE"

        return events

    def close(self) -> None:
        if self.hands_solution:
            self.hands_solution.close()
