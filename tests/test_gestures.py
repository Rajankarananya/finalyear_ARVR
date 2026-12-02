"""Unit tests for gesture recognition pure logic functions and tracking."""

import numpy as np
import pytest
import torch

from ar_assist.gestures import (
    compute_hand_scale,
    count_extended_fingers,
    compute_pinch_metric,
    classify_static_pose,
    check_index_pointing_direction,
    GestureRecognizer,
    GestureEvent,
)


def make_landmarks_skeleton() -> np.ndarray:
    """Create a default 21-point hand skeleton oriented upwards."""
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist
    pts[0] = [0.0, 0.0, 0.0]
    # Thumb (1-4)
    pts[1] = [0.05, 0.05, 0.0]
    pts[2] = [0.10, 0.10, 0.0]
    pts[3] = [0.15, 0.14, 0.0]
    pts[4] = [0.20, 0.18, 0.0]
    # Index (5-8)
    pts[5] = [0.05, 0.20, 0.0]
    pts[6] = [0.05, 0.26, 0.0]
    pts[7] = [0.05, 0.32, 0.0]
    pts[8] = [0.05, 0.38, 0.0]
    # Middle (9-12)
    pts[9] = [0.00, 0.22, 0.0]
    pts[10] = [0.00, 0.28, 0.0]
    pts[11] = [0.00, 0.34, 0.0]
    pts[12] = [0.00, 0.40, 0.0]
    # Ring (13-16)
    pts[13] = [-0.05, 0.20, 0.0]
    pts[14] = [-0.05, 0.26, 0.0]
    pts[15] = [-0.05, 0.31, 0.0]
    pts[16] = [-0.05, 0.36, 0.0]
    # Pinky (17-20)
    pts[17] = [-0.10, 0.17, 0.0]
    pts[18] = [-0.10, 0.22, 0.0]
    pts[19] = [-0.10, 0.27, 0.0]
    pts[20] = [-0.10, 0.32, 0.0]
    return pts


def test_hand_scale_computation():
    pts = make_landmarks_skeleton()
    scale = compute_hand_scale(pts)
    assert scale == pytest.approx(0.22, rel=1e-2)


def test_classify_open_palm():
    pts = make_landmarks_skeleton()
    pose = classify_static_pose(pts, pinch_thresh=0.25)
    assert pose == "OPEN_PALM"


def test_classify_fist():
    pts = make_landmarks_skeleton()
    # Curl all fingers inwards towards wrist
    pts[4] = [0.04, 0.05, 0.0]   # thumb tip close to index MCP
    pts[8] = [0.05, 0.10, 0.0]   # index tip lower than MCP (0.20)
    pts[12] = [0.00, 0.10, 0.0]  # middle tip lower than MCP (0.22)
    pts[13] = [-0.05, 0.20, 0.0]
    pts[16] = [-0.05, 0.08, 0.0] # ring tip lower than MCP (0.20)
    pts[20] = [-0.10, 0.07, 0.0] # pinky tip lower than MCP (0.17)

    scale = compute_hand_scale(pts)
    count, _ = count_extended_fingers(pts, scale)
    assert count == 0
    pose = classify_static_pose(pts, pinch_thresh=0.25)
    assert pose == "FIST"


def test_classify_pinch():
    pts = make_landmarks_skeleton()
    # Bring thumb tip (4) and index tip (8) very close
    pts[4] = [0.05, 0.30, 0.0]
    pts[8] = [0.051, 0.301, 0.0]

    scale = compute_hand_scale(pts)
    dist, _ = compute_pinch_metric(pts, scale)
    assert dist < 0.25
    pose = classify_static_pose(pts, pinch_thresh=0.25)
    assert pose == "PINCH"


def test_pinch_angle_change():
    pts = make_landmarks_skeleton()
    # Thumb at (0, 0), Index at (1, 0) -> angle 0 deg
    pts[4][:2] = [0.0, 0.0]
    pts[8][:2] = [1.0, 0.0]
    _, angle1 = compute_pinch_metric(pts, 1.0)
    assert angle1 == pytest.approx(0.0, abs=1.0)

    # Rotate index to (0, 1) -> angle 90 deg
    pts[8][:2] = [0.0, 1.0]
    _, angle2 = compute_pinch_metric(pts, 1.0)
    assert angle2 == pytest.approx(90.0, abs=1.0)


def test_flick_direction_tracking():
    rec = GestureRecognizer({"gestures": {"flick_velocity": 0.8, "cooldown_s": 0.0}})
    pts = make_landmarks_skeleton()

    # Synthetic rapid movement to the right over 5 frames
    now = 100.0
    events = []
    for step in range(5):
        frame_pts = pts.copy()
        frame_pts[0][0] = step * 0.15  # moving right rapidly
        now += 0.04
        ev = rec.update_with_landmarks([frame_pts], now=now)
        events.extend(ev)

    flick_names = [e.name for e in events]
    assert "FLICK_RIGHT" in flick_names


def test_fist_held_boolean_persistent_across_cooldown():
    """Verify fist_held stays True on every frame during hold, even when cooldown blocks events."""
    rec = GestureRecognizer({"gestures": {"stable_frames": 3, "cooldown_s": 0.5}})
    pts = make_landmarks_skeleton()
    # Curl into fist
    pts[4] = [0.04, 0.05, 0.0]
    pts[8] = [0.05, 0.10, 0.0]
    pts[12] = [0.00, 0.10, 0.0]
    pts[16] = [-0.05, 0.08, 0.0]
    pts[20] = [-0.10, 0.07, 0.0]

    now = 1000.0
    # Frames 1-2: not stable yet
    rec.update_with_landmarks([pts], now=now)
    assert not rec.fist_held
    now += 0.033
    rec.update_with_landmarks([pts], now=now)
    assert not rec.fist_held

    # Frame 3: stable frames reached -> event fired, fist_held is True
    now += 0.033
    events = rec.update_with_landmarks([pts], now=now)
    assert any(e.name == "FIST" for e in events)
    assert rec.fist_held

    # Frame 4 (t + 33ms, well inside 0.5s cooldown): NO event fired, but fist_held STAYS True!
    now += 0.033
    events2 = rec.update_with_landmarks([pts], now=now)
    assert not any(e.name == "FIST" for e in events2)
    assert rec.fist_held  # CRITICAL: fist_held stays True continuously!

    # When hand opens, fist_held immediately becomes False
    open_pts = make_landmarks_skeleton()
    now += 0.033
    rec.update_with_landmarks([open_pts], now=now)
    assert not rec.fist_held


def test_gesture_mlp_inference():
    from ar_assist.gesture_model import GestureClassifierInference, GestureMLP
    # 1. Model init & forward shape
    model = GestureMLP(input_dim=63, num_classes=7)
    dummy_input = torch.randn(2, 63)
    out = model(dummy_input)
    assert out.shape == (2, 7)

    # 2. Classifier inference if weights present
    clf = GestureClassifierInference("models/gesture_mlp.pt")
    if clf.is_available():
        pts = make_landmarks_skeleton()
        pred, conf = clf.predict(pts.flatten())
        assert pred in ("OPEN_PALM", "FIST", "PINCH", "PINCH_ROTATE", "TAP", "FLICK_LEFT", "FLICK_RIGHT")
        assert 0.0 <= conf <= 1.0


def test_check_index_pointing_direction_four_ways():
    """Verify 4-way index finger orientation detection (0, 90, 180, 270 deg)."""
    # Create hand base with wrist at (0.5, 0.6)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.6, 0.0]  # wrist

    # Thumb curled
    pts[4] = [0.45, 0.58, 0.0]

    # Index MCP at (0.5, 0.5)
    pts[5] = [0.5, 0.5, 0.0]

    # Middle, Ring, Pinky curled close to wrist
    pts[9] = [0.53, 0.52, 0.0]
    pts[12] = [0.52, 0.58, 0.0]  # tip curled
    pts[13] = [0.56, 0.54, 0.0]
    pts[16] = [0.55, 0.59, 0.0]  # tip curled
    pts[17] = [0.59, 0.56, 0.0]
    pts[20] = [0.58, 0.60, 0.0]  # tip curled

    scale = 0.2

    # 1. Pointing UP (dy < 0): tip at (0.5, 0.25) -> 0 deg
    pts[8] = [0.5, 0.25, 0.0]
    assert check_index_pointing_direction(pts, scale) == 0

    # 2. Pointing RIGHT (dx > 0): tip at (0.75, 0.5) -> 90 deg
    pts[8] = [0.75, 0.5, 0.0]
    assert check_index_pointing_direction(pts, scale) == 90

    # 3. Pointing DOWN (dy > 0): tip at (0.5, 0.85) -> 180 deg
    # Move wrist to (0.35, 0.5) so tip is further from wrist than MCP
    pts[0] = [0.35, 0.5, 0.0]
    pts[8] = [0.5, 0.85, 0.0]
    assert check_index_pointing_direction(pts, scale) == 180

    # 4. Pointing LEFT (dx < 0): tip at (0.2, 0.5) -> 270 deg
    pts[0] = [0.5, 0.6, 0.0]
    pts[8] = [0.2, 0.5, 0.0]
    assert check_index_pointing_direction(pts, scale) == 270

    # 5. Non-pointing cases: open palm returns None
    open_hand = make_landmarks_skeleton()
    assert check_index_pointing_direction(open_hand, compute_hand_scale(open_hand)) is None

