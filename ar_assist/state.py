"""Clutch and interaction state machine for sterile AR-HUD control.

States:
- IDLE: Object visible or searching; no HUD active.
- CLUTCH_ARMED: Fist gesture held to arm the HUD clutch.
- ACTIVE: Clutch engaged; gesture commands are processed.
- SAFE_HIDE: Hand or object lost beyond timeout threshold; commands locked.
"""

from enum import Enum
from typing import Callable
import time
from ar_assist.gestures import GestureEvent


class AppState(str, Enum):
    IDLE = "IDLE"
    CLUTCH_ARMED = "CLUTCH_ARMED"
    ACTIVE = "ACTIVE"
    SAFE_HIDE = "SAFE_HIDE"


class InteractionStateMachine:
    """Deterministic, pure-logic state machine with injectable clock."""

    def __init__(
        self,
        config: dict | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        cfg = config or {}
        s_cfg = cfg.get("state", {})
        self.clutch_hold_s = s_cfg.get("clutch_hold_s", 0.5)
        self.clutch_grace_s = s_cfg.get("clutch_grace_s", 0.3)
        self.palm_hold_s = s_cfg.get("palm_hold_s", 0.3)
        self.palm_grace_s = s_cfg.get("palm_grace_s", 0.20)
        self.lost_timeout_s = s_cfg.get("lost_timeout_s", 0.5)
        self.gesture_conf_min = s_cfg.get("gesture_conf_min", 0.6)

        self.clock = clock_fn if clock_fn is not None else time.time

        self.current_state = AppState.IDLE
        self.clutch_start_time: float | None = None
        self.last_fist_time: float | None = None
        self.palm_start_time: float | None = None
        self.last_palm_time: float | None = None
        self.last_valid_detection_time: float = 0.0

    @property
    def clutch_timer(self) -> float:
        """Elapsed time in seconds since clutch hold started (0.0 if not armed)."""
        if self.clutch_start_time is None:
            return 0.0
        return max(0.0, self.clock() - self.clutch_start_time)

    def update(
        self,
        now: float | None,
        has_object: bool,
        has_hand: bool,
        gesture_events: list[GestureEvent],
        fist_held: bool = False,
    ) -> tuple[AppState, list[GestureEvent]]:
        """Update state machine and filter allowed commands.
        
        Returns:
            (new_state, actionable_events)
        """
        current_time = self.clock() if now is None else now

        # Filter gestures meeting confidence threshold
        valid_events = [
            e for e in gesture_events if e.confidence >= self.gesture_conf_min
        ]
        active_names = {e.name for e in valid_events}
        is_fist_now = bool(fist_held or ("FIST" in active_names))

        if has_object and has_hand:
            self.last_valid_detection_time = current_time

        actionable_commands: list[GestureEvent] = []

        if self.current_state == AppState.IDLE:
            if has_object and is_fist_now:
                self.current_state = AppState.CLUTCH_ARMED
                self.clutch_start_time = current_time
                self.last_fist_time = current_time
            else:
                self.clutch_start_time = None
                self.last_fist_time = None

        elif self.current_state == AppState.CLUTCH_ARMED:
            if not has_object:
                # Target lost returns to IDLE
                self.current_state = AppState.IDLE
                self.clutch_start_time = None
                self.last_fist_time = None
            else:
                if is_fist_now:
                    self.last_fist_time = current_time

                # Check if fist dropped out longer than grace period
                time_since_fist = current_time - (self.last_fist_time if self.last_fist_time is not None else current_time)
                if time_since_fist > self.clutch_grace_s:
                    # Released past grace period -> return to IDLE
                    self.current_state = AppState.IDLE
                    self.clutch_start_time = None
                    self.last_fist_time = None
                else:
                    # Within grace period: clutch hold timer continues running
                    elapsed = current_time - (self.clutch_start_time if self.clutch_start_time is not None else current_time)
                    if elapsed >= self.clutch_hold_s:
                        self.current_state = AppState.ACTIVE
                        self.clutch_start_time = None
                        self.last_fist_time = None
                        self.palm_start_time = None

        elif self.current_state == AppState.ACTIVE:
            # Check fail-safe tracking loss
            if not has_object or not has_hand:
                elapsed_lost = current_time - self.last_valid_detection_time
                if elapsed_lost > self.lost_timeout_s:
                    self.current_state = AppState.SAFE_HIDE
                    return self.current_state, []

            # Check OPEN_PALM dismissal
            if "OPEN_PALM" in active_names:
                self.last_palm_time = current_time
                if self.palm_start_time is None:
                    self.palm_start_time = current_time
                elif (current_time - self.palm_start_time) >= self.palm_hold_s:
                    self.current_state = AppState.IDLE
                    self.palm_start_time = None
                    self.last_palm_time = None
                    return self.current_state, [GestureEvent("OPEN_PALM", 1.0, 1.0, current_time)]
            else:
                if self.last_palm_time is not None and (current_time - self.last_palm_time) > self.palm_grace_s:
                    self.palm_start_time = None
                    self.last_palm_time = None

            # Only in ACTIVE state are commands forwarded
            actionable_commands = [
                e for e in valid_events if e.name not in ("FIST", "OPEN_PALM")
            ]

        elif self.current_state == AppState.SAFE_HIDE:
            # Fail-safe: No commands can execute in SAFE_HIDE
            if has_object and has_hand and not is_fist_now:
                self.current_state = AppState.IDLE
                self.palm_start_time = None
                self.clutch_start_time = None
                self.last_fist_time = None

        return self.current_state, actionable_commands
