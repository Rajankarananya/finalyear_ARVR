"""Unit tests for HUD overlay rendering, content panel, and image rotation safety."""

import numpy as np
import pytest
from ar_assist.hud import HUDOverlay
from ar_assist.context import LoadedContent, ViewState
from ar_assist.detector import Detection
from ar_assist.state import AppState


def test_hud_image_rotation_and_zoom_safety():
    """Verify that rendering images with 0, 90, 180, and 270 deg rotation never throws shape broadcast errors."""
    hud = HUDOverlay({"hud": {"panel_width": 260, "panel_opacity": 0.65}})
    
    # 720p frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # Synthetic MRI slice (256x256)
    slice_img = np.full((256, 256, 3), 128, dtype=np.uint8)
    content = LoadedContent(
        content_type="slice_series",
        items=[slice_img],
        title="FORCEPS: MRI BRAIN"
    )
    
    det = Detection(
        track_id=1,
        class_name="forceps",
        conf=0.92,
        bbox=(400, 200, 550, 350),
    )
    
    for angle in (0, 90, 180, 270):
        for zoom in (0.8, 1.0, 1.5, 2.5):
            view_state = ViewState(index=0, zoom=zoom, rotation_angle=angle)
            out = hud.render(
                frame=frame,
                app_state=AppState.ACTIVE,
                active_det=det,
                content=content,
                view_state=view_state,
                fps=30.0,
                last_gesture_name="INDEX_ROTATE_90",
            )
            assert out.shape == (720, 1280, 3)
            # Verify frame was actually modified (not blank)
            assert np.any(out > 0)


def test_hud_dismiss_and_safe_hide():
    """Verify HUD hiding behavior on SAFE_HIDE and hud_dismissed."""
    hud = HUDOverlay()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Safe hide badge
    out_safe = hud.render(
        frame=frame,
        app_state=AppState.SAFE_HIDE,
        active_det=None,
        content=None,
        view_state=None,
        fps=25.0,
    )
    assert out_safe.shape == (480, 640, 3)
    assert np.any(out_safe > 0)
