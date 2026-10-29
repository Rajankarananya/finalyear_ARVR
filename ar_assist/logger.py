"""Session telemetry logger for sterile AR interaction events.

Records state changes, gesture inputs, and dispatched view commands
to disk without capturing images or personal identifier data.
"""

import os
import time
from ar_assist.state import AppState


class SessionLogger:
    """Appends timestamped event logs to logs/session_<timestamp>.log."""

    def __init__(self, logs_dir: str = "logs") -> None:
        self.logs_dir = logs_dir
        os.makedirs(self.logs_dir, exist_ok=True)
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(self.logs_dir, f"session_{ts_str}.log")
        self._write_header()

    def _write_header(self) -> None:
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("# AR-Assist Session Event Log\n")
            f.write("# Format: ISO_TIMESTAMP | EVENT_TYPE | STATE | GESTURE | COMMAND | DETAILS\n")

    def log_state_change(self, old_state: AppState, new_state: AppState) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        line = f"{ts} | STATE_CHANGE | {new_state.value} | - | - | from={old_state.value}\n"
        self._append(line)

    def log_command(self, state: AppState, gesture_name: str, command: str, details: str = "") -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        line = f"{ts} | COMMAND | {state.value} | {gesture_name} | {command} | {details}\n"
        self._append(line)

    def _append(self, line: str) -> None:
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            print(f"[Logger] Warning: Failed to write session log: {e}")
