"""Unit tests for context mapping, fallback logic, and gesture translation."""

import os
import pytest
from ar_assist.context import ContextManager, ViewState
from ar_assist.gestures import GestureEvent


@pytest.fixture
def sample_config():
    return {
        "content": {
            "root": "content",
            "mapping": {
                "scissors": {"type": "checklist", "path": "content/scissors/checklist.txt"},
                "forceps": {"type": "slice_series", "path": "content/forceps"},
                "skull": {"type": "model_frames", "path": "content/skull_model"},
                "fallback": {"type": "generic", "path": ""},
            },
        }
    }


def test_known_mapping_lookups(sample_config):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cm = ContextManager(sample_config, base_path=base_dir)

    scissors_content = cm.get_content("scissors")
    assert scissors_content.content_type == "checklist"

    forceps_content = cm.get_content("forceps")
    assert forceps_content.content_type == "slice_series"

    skull_content = cm.get_content("skull")
    assert skull_content.content_type == "model_frames"


def test_unknown_class_fallback(sample_config):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cm = ContextManager(sample_config, base_path=base_dir)

    unknown_content = cm.get_content("unknown_retractor_xyz")
    assert unknown_content.content_type == "generic"
    assert "UNKNOWN_RETRACTOR_XYZ" in unknown_content.title


def test_gesture_to_command_mapping(sample_config):
    cm = ContextManager(sample_config)

    # Slice series commands
    flick_r = GestureEvent("FLICK_RIGHT")
    flick_l = GestureEvent("FLICK_LEFT")
    pinch_rot = GestureEvent("PINCH_ROTATE", value=20.0)
    zoom = GestureEvent("ZOOM", value=1.0)
    tap = GestureEvent("TAP")
    palm = GestureEvent("OPEN_PALM")
    idx_rot = GestureEvent("INDEX_ROTATE_90", value=90.0)

    assert cm.to_command("slice_series", flick_r) == "NEXT_SLICE"
    assert cm.to_command("slice_series", flick_l) == "PREV_SLICE"
    assert cm.to_command("slice_series", pinch_rot) == "SCROLL_SLICES"
    assert cm.to_command("slice_series", zoom) == "ZOOM"
    assert cm.to_command("slice_series", tap) is None
    assert cm.to_command("slice_series", palm) == "DISMISS"
    assert cm.to_command("slice_series", idx_rot) == "SET_ROTATION_90"

    # Model frames commands
    assert cm.to_command("model_frames", flick_r) == "ROTATE_CW"
    assert cm.to_command("model_frames", flick_l) == "ROTATE_CCW"
    assert cm.to_command("model_frames", pinch_rot) == "ROTATE_SMOOTH"
    assert cm.to_command("model_frames", idx_rot) == "SET_ROTATION_90"

    # Checklist commands
    assert cm.to_command("checklist", flick_r) == "NEXT_STEP"
    assert cm.to_command("checklist", flick_l) == "PREV_STEP"
    assert cm.to_command("checklist", tap) == "CONFIRM_STEP"
    assert cm.to_command("checklist", zoom) is None
    assert cm.to_command("checklist", palm) == "DISMISS"


def test_apply_command_view_state(sample_config):
    cm = ContextManager(sample_config)
    content = cm.get_content("scissors")
    state = ViewState(index=0)

    # Next step
    flick = GestureEvent("FLICK_RIGHT", timestamp=1.0)
    cm.apply_command("NEXT_STEP", content, state, flick)
    assert state.index == 1

    # Confirm step
    tap = GestureEvent("TAP", timestamp=2.0)
    cm.apply_command("CONFIRM_STEP", content, state, tap)
    assert 1 in state.confirmed_steps
    assert state.index == 2


def test_apply_command_rotation_and_scroll_dampening(sample_config):
    cm = ContextManager(sample_config)
    content = cm.get_content("forceps")
    state = ViewState(index=0)

    # 1. 90-degree 4-way rotation
    rot_ev = GestureEvent("INDEX_ROTATE_90", value=90.0)
    cm.apply_command("SET_ROTATION_90", content, state, rot_ev)
    assert state.rotation_angle == 90

    rot_ev180 = GestureEvent("INDEX_ROTATE_90", value=180.0)
    cm.apply_command("SET_ROTATION_90", content, state, rot_ev180)
    assert state.rotation_angle == 180

    # 2. Smooth slice scrolling dampening
    # Small angular change under threshold (25 deg) should NOT advance slice
    small_rot = GestureEvent("PINCH_ROTATE", value=10.0, timestamp=10.0)
    cm.apply_command("SCROLL_SLICES", content, state, small_rot)
    assert state.index == 0
    assert state.accumulated_angle == 10.0

    # Additional rotation crossing 25 deg should advance slice by 1
    more_rot = GestureEvent("PINCH_ROTATE", value=16.0, timestamp=10.25)
    cm.apply_command("SCROLL_SLICES", content, state, more_rot)
    assert state.index == 1
    assert state.accumulated_angle == 0.0

