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

    assert cm.to_command("slice_series", flick_r) == "NEXT_SLICE"
    assert cm.to_command("slice_series", flick_l) == "PREV_SLICE"
    assert cm.to_command("slice_series", pinch_rot) == "SCROLL_SLICES"
    assert cm.to_command("slice_series", zoom) == "ZOOM"
    assert cm.to_command("slice_series", tap) is None
    assert cm.to_command("slice_series", palm) == "DISMISS"

    # Model frames commands
    assert cm.to_command("model_frames", flick_r) == "ROTATE_CW"
    assert cm.to_command("model_frames", flick_l) == "ROTATE_CCW"
    assert cm.to_command("model_frames", pinch_rot) == "ROTATE_SMOOTH"

    # Checklist commands
    assert cm.to_command("checklist", flick_r) == "NEXT_STEP"
    assert cm.to_command("checklist", flick_l) == "PREV_STEP"
    assert cm.to_command("checklist", tap) == "CONFIRM_STEP"
    assert cm.to_command("checklist", zoom) is None


def test_apply_command_view_state(sample_config):
    cm = ContextManager(sample_config)
    content = cm.get_content("scissors")
    state = ViewState(index=0)

    # Next step
    flick = GestureEvent("FLICK_RIGHT")
    cm.apply_command("NEXT_STEP", content, state, flick)
    assert state.index == 1

    # Confirm step
    tap = GestureEvent("TAP")
    cm.apply_command("CONFIRM_STEP", content, state, tap)
    assert 1 in state.confirmed_steps
    assert state.index == 2
