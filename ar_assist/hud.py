"""OpenCV-based AR Heads-Up Display (HUD) overlay renderer.

Renders:
- Active object bounding box and target label
- Jitter-smoothed semi-transparent anchored content panel
- Dynamic content views (slice series, 3D rotating model preview, checklist)
- Sterile status telemetry strip (state, last gesture, FPS)
- Transient action flash indicators on command trigger
"""

from collections import deque
import time
import cv2
import numpy as np
from ar_assist.detector import Detection
from ar_assist.context import LoadedContent, ViewState
from ar_assist.state import AppState


class HUDOverlay:
    """Draws responsive HUD panels and overlays onto OpenCV BGR frames."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        h_cfg = cfg.get("hud", {})
        self.opacity = h_cfg.get("panel_opacity", 0.65)
        self.panel_width = h_cfg.get("panel_width", 260)
        self.smoothing_win = h_cfg.get("smoothing_window", 5)

        self.box_history = deque(maxlen=self.smoothing_win)
        self.last_flash_text: str | None = None
        self.flash_until: float = 0.0

    def trigger_flash(self, action_text: str, duration_s: float = 0.6) -> None:
        self.last_flash_text = action_text
        self.flash_until = time.time() + duration_s

    def render(
        self,
        frame: np.ndarray,
        app_state: AppState,
        active_det: Detection | None,
        content: LoadedContent | None,
        view_state: ViewState | None,
        fps: float,
        last_gesture_name: str = "NONE",
        debug_info: list[str] | None = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        out = frame.copy()

        # 1. Top status telemetry strip
        self._draw_status_bar(out, app_state, last_gesture_name, fps)

        # 2. Render state-dependent elements
        if app_state == AppState.SAFE_HIDE:
            self._draw_safe_hide_badge(out, w, h)
            return out

        if active_det is not None:
            self._draw_target_box(out, active_det)
            if app_state in (AppState.CLUTCH_ARMED, AppState.ACTIVE):
                self._draw_content_panel(out, active_det, content, view_state, w, h, app_state)

        # 3. Optional debug overlay
        if debug_info:
            for idx, text in enumerate(debug_info):
                cv2.putText(out, text, (15, 60 + idx * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        return out

    def _draw_status_bar(self, frame: np.ndarray, state: AppState, gesture: str, fps: float) -> None:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (20, 20, 20), -1)
        state_color = {
            AppState.IDLE: (180, 180, 180),
            AppState.CLUTCH_ARMED: (0, 220, 255),
            AppState.ACTIVE: (50, 230, 50),
            AppState.SAFE_HIDE: (50, 50, 255),
        }.get(state, (200, 200, 200))

        status_text = f"STATE: {state.value} | GESTURE: {gesture} | FPS: {fps:4.1f}"
        cv2.putText(frame, status_text, (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 2, cv2.LINE_AA)

    def _draw_safe_hide_badge(self, frame: np.ndarray, w: int, h: int) -> None:
        badge_w, badge_h = 240, 44
        bx = (w - badge_w) // 2
        by = 50
        cv2.rectangle(frame, (bx, by), (bx + badge_w, by + badge_h), (30, 30, 180), -1)
        cv2.rectangle(frame, (bx, by), (bx + badge_w, by + badge_h), (0, 0, 255), 2)
        cv2.putText(frame, "TRACKING LOST (SAFE-HIDE)", (bx + 12, by + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_target_box(self, frame: np.ndarray, det: Detection) -> None:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
        label = f"{det.class_name} #{det.track_id} ({det.conf:.2f})"
        cv2.putText(frame, label, (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2, cv2.LINE_AA)

    def _draw_content_panel(
        self,
        frame: np.ndarray,
        det: Detection,
        content: LoadedContent | None,
        view_state: ViewState | None,
        fw: int,
        fh: int,
        state: AppState,
    ) -> None:
        if content is None or view_state is None:
            return

        self.box_history.append(det.bbox)
        avg_box = np.mean(self.box_history, axis=0).astype(int)
        x1, y1, x2, y2 = avg_box

        pw = self.panel_width
        ph = 250

        # Anchor to right of object, or flip to left if edge overflow
        px = x2 + 15
        if px + pw > fw - 10:
            px = max(10, x1 - pw - 15)
        py = max(40, min(y1, fh - ph - 10))

        # Create blended semi-transparent panel background
        roi = frame[py:py + ph, px:px + pw]
        if roi.shape[0] < ph or roi.shape[1] < pw:
            return

        overlay_panel = roi.copy()
        bg_col = (25, 30, 45) if state == AppState.ACTIVE else (45, 35, 20)
        cv2.rectangle(overlay_panel, (0, 0), (pw, ph), bg_col, -1)
        cv2.addWeighted(overlay_panel, self.opacity, roi, 1 - self.opacity, 0, roi)

        # Border color & flash handling
        now = time.time()
        is_flashing = (now < self.flash_until)
        border_col = (0, 255, 0) if is_flashing else ((0, 200, 255) if state == AppState.ACTIVE else (180, 180, 180))
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), border_col, 2)

        # Header title
        cv2.putText(frame, content.title[:24], (px + 10, py + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 1, cv2.LINE_AA)

        # Content body
        if content.content_type in ("slice_series", "model_frames"):
            self._render_image_content(frame, content, view_state, px, py, pw, ph)
        elif content.content_type == "checklist":
            self._render_checklist_content(frame, content, view_state, px, py, pw)
        else:
            self._render_generic_content(frame, content, px, py, pw)

        # Action flash banner
        if is_flashing and self.last_flash_text:
            cv2.rectangle(frame, (px, py + ph - 24), (px + pw, py + ph), (0, 200, 0), -1)
            cv2.putText(frame, self.last_flash_text, (px + 12, py + ph - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)

    def _render_image_content(
        self, frame: np.ndarray, content: LoadedContent, state: ViewState, px: int, py: int, pw: int, ph: int
    ) -> None:
        idx = state.index % len(content.items)
        img = content.items[idx]
        if isinstance(img, np.ndarray):
            target_w = pw - 20
            target_h = ph - 65
            resized = cv2.resize(img, (target_w, target_h))
            frame[py + 32: py + 32 + target_h, px + 10: px + 10 + target_w] = resized

        info = f"Frame {idx + 1}/{len(content.items)} | Zoom: {state.zoom:.1f}x"
        cv2.putText(frame, info, (px + 10, py + ph - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

    def _render_checklist_content(
        self, frame: np.ndarray, content: LoadedContent, state: ViewState, px: int, py: int, pw: int
    ) -> None:
        items = content.items
        for i, item in enumerate(items[:6]):
            iy = py + 48 + i * 26
            is_active = (i == state.index)
            is_done = (i in state.confirmed_steps)
            prefix = "[x] " if is_done else ("[>] " if is_active else "[ ] ")
            color = (0, 255, 100) if is_done else ((0, 255, 255) if is_active else (180, 180, 180))
            if is_active:
                cv2.rectangle(frame, (px + 6, iy - 16), (px + pw - 6, iy + 6), (50, 50, 60), -1)
            cv2.putText(frame, f"{prefix}{str(item)[:22]}", (px + 10, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _render_generic_content(
        self, frame: np.ndarray, content: LoadedContent, px: int, py: int, pw: int
    ) -> None:
        for i, line in enumerate(content.items[:5]):
            iy = py + 55 + i * 28
            cv2.putText(frame, str(line)[:28], (px + 10, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
