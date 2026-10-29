"""Unit tests for detector tracking filtering and active target selection."""

import pytest
from ar_assist.detector import Detection, pick_active, ObjectDetector


def test_pick_active_hand_priority():
    det1 = Detection(track_id=1, class_name="scissors", conf=0.85, bbox=(10, 10, 50, 50))  # center (30, 30)
    det2 = Detection(track_id=2, class_name="forceps", conf=0.90, bbox=(200, 200, 260, 260))  # center (230, 230)

    # Hand is at (25, 25) -> nearest is det1
    active = pick_active([det1, det2], (480, 640), hand_center=(25, 25))
    assert active is not None
    assert active.track_id == 1

    # Hand is at (240, 240) -> nearest is det2
    active2 = pick_active([det1, det2], (480, 640), hand_center=(240, 240))
    assert active2 is not None
    assert active2.track_id == 2


def test_pick_active_center_fallback_when_no_hand():
    # Frame center for (480, 640) is (320, 240)
    det_corner = Detection(track_id=1, class_name="scissors", conf=0.8, bbox=(0, 0, 40, 40))
    det_center = Detection(track_id=2, class_name="forceps", conf=0.8, bbox=(300, 220, 340, 260))

    active = pick_active([det_corner, det_center], (480, 640), hand_center=None)
    assert active is not None
    assert active.track_id == 2


def test_detector_ignore_classes_configuration():
    detector = ObjectDetector({"detector": {"ignore_classes": ["Person", "Bench"]}})
    assert "person" in detector.ignore_classes
    assert "bench" in detector.ignore_classes

    # Empty configuration
    empty_det = ObjectDetector({"detector": {"ignore_classes": []}})
    assert len(empty_det.ignore_classes) == 0
