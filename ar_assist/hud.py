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
        self.preview_in_idle = h_cfg.get("preview_in_idle", True)
        self.hud_dismissed = False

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
        raw_landmarks: list | None = None,
        debug_info: list[str] | None = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        out = frame.copy()

        # 1. Top status telemetry strip
        self._draw_status_bar(out, app_state, last_gesture_name, fps)

        # 2. Render creative AR glowing hand landmarks & connected lines
        if raw_landmarks:
            self._draw_creative_hand_landmarks(out, raw_landmarks, app_state, last_gesture_name)

        # 3. Render state-dependent elements
        if app_state == AppState.SAFE_HIDE:
            self._draw_safe_hide_badge(out, w, h)
            return out

        if app_state in (AppState.CLUTCH_ARMED, AppState.ACTIVE):
            self.hud_dismissed = False

        if active_det is not None:
            self._draw_target_box(out, active_det)
            if not self.hud_dismissed and (self.preview_in_idle or app_state in (AppState.CLUTCH_ARMED, AppState.ACTIVE)):
                try:
                    self._draw_content_panel(out, active_det, content, view_state, w, h, app_state)
                except Exception as err:
                    cv2.putText(out, f"Panel Error: {err}", (15, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

        # 4. Optional debug overlay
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
        if state == AppState.IDLE:
            status_text += " | Clench FIST (0.5s) to interact"
        cv2.putText(frame, status_text, (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, state_color, 2, cv2.LINE_AA)

    def _draw_creative_hand_landmarks(
        self,
        frame: np.ndarray,
        raw_landmarks: list,
        app_state: AppState,
        last_gesture: str,
    ) -> None:
        """Render futuristic glowing skeleton and connected holographic nodes for hands."""
        h, w = frame.shape[:2]
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),        # Index
            (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
            (0, 13), (13, 14), (14, 15), (15, 16), # Ring
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
            (5, 9), (9, 13), (13, 17),             # Knuckle arch
        ]

        if app_state == AppState.ACTIVE:
            bone_col = (0, 235, 120)     # Neon emerald green
            joint_col = (180, 255, 210)
            tip_col = (0, 255, 180)
        elif app_state == AppState.CLUTCH_ARMED:
            bone_col = (0, 210, 255)     # Glowing amber / gold
            joint_col = (180, 235, 255)
            tip_col = (0, 230, 255)
        else:
            bone_col = (240, 215, 45)    # Futuristic medical cyan
            joint_col = (255, 240, 180)
            tip_col = (255, 220, 80)

        for lms in raw_landmarks:
            coords = []
            for lm in lms.landmark:
                px = int(np.clip(lm.x * w, 0, w - 1))
                py = int(np.clip(lm.y * h, 0, h - 1))
                coords.append((px, py))

            # 1. Connected holographic bone lines
            for i1, i2 in connections:
                pt1, pt2 = coords[i1], coords[i2]
                # Outer glow line
                cv2.line(frame, pt1, pt2, (bone_col[0] // 2, bone_col[1] // 2, bone_col[2] // 2), 4, cv2.LINE_AA)
                # Inner sharp beam
                cv2.line(frame, pt1, pt2, bone_col, 2, cv2.LINE_AA)

            # 2. Joint and fingertip nodes
            for idx, pt in enumerate(coords):
                if idx in (4, 8, 12, 16, 20):
                    # Fingertip double ring
                    cv2.circle(frame, pt, 7, tip_col, 2, cv2.LINE_AA)
                    cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                elif idx == 0:
                    # Wrist anchor
                    cv2.circle(frame, pt, 8, bone_col, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    # Knuckle / joint dot
                    cv2.circle(frame, pt, 3, joint_col, -1, cv2.LINE_AA)

            # 3. Palm center hologram dot
            wrist_pt = coords[0]
            middle_mcp = coords[9]
            palm_cx = (wrist_pt[0] + middle_mcp[0]) // 2
            palm_cy = (wrist_pt[1] + middle_mcp[1]) // 2
            cv2.circle(frame, (palm_cx, palm_cy), 5, bone_col, 1, cv2.LINE_AA)
            cv2.circle(frame, (palm_cx, palm_cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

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
        title_suffix = " [STANDBY]" if state == AppState.IDLE else ""
        cv2.putText(frame, (content.title[:18] + title_suffix), (px + 10, py + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255) if state != AppState.IDLE else (180, 210, 220), 1, cv2.LINE_AA)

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
        if isinstance(img, np.ndarray) and img.size > 0:
            target_w = max(10, pw - 20)
            target_h = max(10, ph - 65)

            # 1. Apply 90-degree index-pointing orientation (0, 90, 180, 270 deg) FIRST
            rot_img = img
            if state.rotation_angle == 90:
                rot_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif state.rotation_angle == 180:
                rot_img = cv2.rotate(img, cv2.ROTATE_180)
            elif state.rotation_angle == 270:
                rot_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # 2. Digital zoom if zoom > 1.05
            if state.zoom > 1.05:
                zh, zw = rot_img.shape[:2]
                crop_h = max(10, int(zh / state.zoom))
                crop_w = max(10, int(zw / state.zoom))
                cy, cx = zh // 2, zw // 2
                y1 = max(0, cy - crop_h // 2)
                y2 = min(zh, y1 + crop_h)
                x1 = max(0, cx - crop_w // 2)
                x2 = min(zw, x1 + crop_w)
                if y2 > y1 and x2 > x1:
                    rot_img = rot_img[y1:y2, x1:x2]

            # 3. Resize to fit the designated panel box (guarantees exact target_w x target_h)
            resized = cv2.resize(rot_img, (target_w, target_h))

            # 4. Safely blit into frame with boundary protection
            dest_y1 = py + 32
            dest_y2 = dest_y1 + target_h
            dest_x1 = px + 10
            dest_x2 = dest_x1 + target_w

            if (
                dest_y2 <= frame.shape[0]
                and dest_x2 <= frame.shape[1]
                and dest_y1 >= 0
                and dest_x1 >= 0
                and resized.shape[:2] == (target_h, target_w)
            ):
                frame[dest_y1:dest_y2, dest_x1:dest_x2] = resized

        info = f"Frame {idx + 1}/{len(content.items)} | Rot: {state.rotation_angle} deg | Zoom: {state.zoom:.1f}x"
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
