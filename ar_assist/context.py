"""Context mapping between detected objects and interactive HUD content.

Loads content assets (slice series, 3D model frames, surgical checklists)
and translates abstract gesture events into domain-specific view commands.
"""

from dataclasses import dataclass, field
import os
import time
import glob
import cv2
import numpy as np
from ar_assist.gestures import GestureEvent


@dataclass
class ViewState:
    index: int = 0
    zoom: float = 1.0
    confirmed_steps: set[int] = field(default_factory=set)
    rotation_angle: int = 0          # 0, 90, 180, 270 degrees
    accumulated_angle: float = 0.0   # Accumulated scroll delta for smooth slice stepping
    last_step_time: float = 0.0      # Timestamp of last slice/frame change


@dataclass
class LoadedContent:
    content_type: str  # 'slice_series', 'model_frames', 'checklist', 'generic'
    items: list[np.ndarray] | list[str]
    title: str


class ContextManager:
    """Manages asset loading and gesture-to-command dispatch based on active object."""

    def __init__(self, config: dict | None = None, base_path: str = ".") -> None:
        cfg = config or {}
        c_cfg = cfg.get("content", {})
        self.root_dir = os.path.join(base_path, c_cfg.get("root", "content"))
        self.mapping = c_cfg.get("mapping", {})
        self._cache: dict[str, LoadedContent] = {}
        self.view_states: dict[str, ViewState] = {}

    def get_view_state(self, key: str) -> ViewState:
        if key not in self.view_states:
            self.view_states[key] = ViewState()
        return self.view_states[key]

    def get_content(self, class_name: str) -> LoadedContent:
        class_key = class_name.lower().strip()
        if class_key in self._cache:
            return self._cache[class_key]

        entry = self.mapping.get(class_key)
        if entry is None:
            entry = self.mapping.get("fallback", {"type": "generic", "path": ""})

        c_type = entry.get("type", "generic")
        rel_path = entry.get("path", "")
        full_path = os.path.join(self.root_dir, "..", rel_path) if rel_path else ""
        full_path = os.path.normpath(full_path)

        loaded = self._load_asset(c_type, full_path, class_name)
        self._cache[class_key] = loaded
        return loaded

    def _load_asset(self, c_type: str, path: str, class_name: str) -> LoadedContent:
        if c_type in ("slice_series", "model_frames") and os.path.isdir(path):
            img_files = sorted(glob.glob(os.path.join(path, "*.png")) + glob.glob(os.path.join(path, "*.jpg")))
            images = []
            for f in img_files:
                img = cv2.imread(f)
                if img is not None:
                    images.append(img)
            if not images:
                # Synthetic placeholder fallback if empty
                images = [np.full((256, 256, 3), 50, dtype=np.uint8)]
            return LoadedContent(content_type=c_type, items=images, title=class_name.upper())

        elif c_type == "checklist" and os.path.isfile(path):
            lines = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        lines.append(stripped)
            if not lines:
                lines = ["Verify instrument sterility", "Check lighting setup", "Ready for procedure"]
            return LoadedContent(content_type="checklist", items=lines, title=f"{class_name.upper()} CHECKLIST")

        # Fallback / Generic
        generic_lines = [
            f"Object: {class_name}",
            "Touchless HUD tracking active",
            "Hold FIST to re-arm clutch",
            "OPEN_PALM to dismiss panel",
        ]
        return LoadedContent(content_type="generic", items=generic_lines, title=f"INFO: {class_name.upper()}")

    def to_command(self, content_type: str, gesture: GestureEvent) -> str | None:
        """Translate gesture into a domain command string according to context matrix."""
        g_name = gesture.name

        if g_name == "OPEN_PALM":
            return "DISMISS"

        if g_name == "INDEX_ROTATE_90":
            return "SET_ROTATION_90"

        if content_type == "slice_series":
            if g_name == "FLICK_RIGHT":
                return "NEXT_SLICE"
            if g_name == "FLICK_LEFT":
                return "PREV_SLICE"
            if g_name == "PINCH_ROTATE":
                return "SCROLL_SLICES"
            if g_name == "ZOOM":
                return "ZOOM"

        elif content_type == "model_frames":
            if g_name == "FLICK_RIGHT":
                return "ROTATE_CW"
            if g_name == "FLICK_LEFT":
                return "ROTATE_CCW"
            if g_name == "PINCH_ROTATE":
                return "ROTATE_SMOOTH"
            if g_name == "ZOOM":
                return "ZOOM"

        elif content_type == "checklist":
            if g_name == "FLICK_RIGHT":
                return "NEXT_STEP"
            if g_name == "FLICK_LEFT":
                return "PREV_STEP"
            if g_name == "TAP":
                return "CONFIRM_STEP"

        elif content_type == "generic":
            if g_name in ("FLICK_RIGHT", "FLICK_LEFT"):
                return "CYCLE_INFO"

        return None

    def apply_command(
        self,
        command: str,
        content: LoadedContent,
        state: ViewState,
        gesture: GestureEvent,
    ) -> None:
        """Apply the command directly to the ViewState."""
        total = len(content.items)
        if total == 0:
            return

        now = gesture.timestamp if gesture.timestamp > 0 else time.time()

        if command in ("NEXT_SLICE", "ROTATE_CW", "NEXT_STEP"):
            if (now - state.last_step_time) >= 0.20:
                state.index = (state.index + 1) % total
                state.last_step_time = now
        elif command in ("PREV_SLICE", "ROTATE_CCW", "PREV_STEP"):
            if (now - state.last_step_time) >= 0.20:
                state.index = (state.index - 1 + total) % total
                state.last_step_time = now
        elif command in ("SCROLL_SLICES", "ROTATE_SMOOTH"):
            # Smooth controlled slice stepping: accumulate rotation angle and rate-limit
            state.accumulated_angle += gesture.value
            scroll_thresh = 25.0  # require deliberate rotation before advancing
            if abs(state.accumulated_angle) >= scroll_thresh and (now - state.last_step_time) >= 0.18:
                step = 1 if state.accumulated_angle > 0 else -1
                state.index = (state.index + step) % total
                state.accumulated_angle = 0.0
                state.last_step_time = now
        elif command == "SET_ROTATION_90":
            state.rotation_angle = int(gesture.value)
        elif command == "ZOOM":
            scale_step = 0.15 if gesture.value > 0 else -0.15
            state.zoom = float(np.clip(state.zoom + scale_step, 0.5, 3.0))
        elif command == "CONFIRM_STEP":
            if content.content_type == "checklist":
                state.confirmed_steps.add(state.index)
                state.index = min(state.index + 1, total - 1)
