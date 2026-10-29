"""Per-stage latency profiling, FPS calculation, and benchmark export.

Evaluates system against project performance targets:
- End-to-end latency <= 150 ms
- Realtime throughput >= 30 FPS
"""

from collections import deque
import csv
import os
import time


class StageTimer:
    """Context manager for timing individual pipeline stages."""

    def __init__(self, stage_name: str, collector: "MetricsCollector") -> None:
        self.stage_name = stage_name
        self.collector = collector
        self.start_time = 0.0

    def __enter__(self) -> "StageTimer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000.0
        self.collector.record_stage(self.stage_name, elapsed_ms)


class MetricsCollector:
    """Collects per-frame stage times, rolling averages, and saves benchmark CSV."""

    STAGES = ["capture", "detection", "gestures", "logic", "hud", "display"]

    def __init__(self, history_len: int = 60, logs_dir: str = "logs") -> None:
        self.logs_dir = logs_dir
        self.history: dict[str, deque[float]] = {s: deque(maxlen=history_len) for s in self.STAGES}
        self.e2e_history: deque[float] = deque(maxlen=history_len)
        self.fps_history: deque[float] = deque(maxlen=history_len)
        self.last_frame_time = time.perf_counter()
        self.frame_records: list[dict[str, float]] = []

    def time_stage(self, stage_name: str) -> StageTimer:
        return StageTimer(stage_name, self)

    def record_stage(self, stage_name: str, elapsed_ms: float) -> None:
        if stage_name in self.history:
            self.history[stage_name].append(elapsed_ms)

    def end_frame(self) -> float:
        """Call at end of frame loop; returns current rolling FPS."""
        now = time.perf_counter()
        dt = now - self.last_frame_time
        self.last_frame_time = now

        current_fps = (1.0 / dt) if dt > 0 else 0.0
        self.fps_history.append(current_fps)

        # Sum latest stage values for this frame
        current_stages = {s: (self.history[s][-1] if self.history[s] else 0.0) for s in self.STAGES}
        total_e2e = sum(current_stages.values())
        self.e2e_history.append(total_e2e)

        record = dict(current_stages)
        record["total_e2e_ms"] = total_e2e
        record["fps"] = current_fps
        record["timestamp"] = now
        self.frame_records.append(record)

        return self.get_rolling_fps()

    def get_rolling_fps(self) -> float:
        if not self.fps_history:
            return 0.0
        return float(sum(self.fps_history) / len(self.fps_history))

    def get_rolling_e2e_ms(self) -> float:
        if not self.e2e_history:
            return 0.0
        return float(sum(self.e2e_history) / len(self.e2e_history))

    def get_stage_mean(self, stage_name: str) -> float:
        q = self.history.get(stage_name)
        if not q:
            return 0.0
        return float(sum(q) / len(q))

    def save_summary_and_report(self) -> str:
        """Export CSV and print target validation table."""
        os.makedirs(self.logs_dir, exist_ok=True)
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        csv_filename = os.path.join(self.logs_dir, f"latency_{ts_str}.csv")

        if self.frame_records:
            fieldnames = ["timestamp", "capture", "detection", "gestures", "logic", "hud", "display", "total_e2e_ms", "fps"]
            with open(csv_filename, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.frame_records)

        avg_fps = self.get_rolling_fps()
        avg_e2e = self.get_rolling_e2e_ms()

        cap_mean = self.get_stage_mean("capture")
        det_mean = self.get_stage_mean("detection")
        ges_mean = self.get_stage_mean("gestures")
        log_mean = self.get_stage_mean("logic")
        hud_mean = self.get_stage_mean("hud")
        dis_mean = self.get_stage_mean("display")

        fps_pass = (avg_fps >= 30.0)
        lat_pass = (avg_e2e <= 150.0)

        report = [
            "=" * 65,
            "AR-Assist Latency & Performance Summary",
            "=" * 65,
            f"Frames recorded : {len(self.frame_records)}",
            f"Capture Stage   : {cap_mean:6.2f} ms",
            f"Detection Stage : {det_mean:6.2f} ms",
            f"Gestures Stage  : {ges_mean:6.2f} ms",
            f"Logic Stage     : {log_mean:6.2f} ms",
            f"HUD Stage       : {hud_mean:6.2f} ms",
            f"Display Stage   : {dis_mean:6.2f} ms",
            "-" * 65,
            f"End-to-End Mean : {avg_e2e:6.2f} ms  (Target <= 150.0 ms) -> [{'PASS' if lat_pass else 'FAIL'}]",
            f"Throughput Mean : {avg_fps:6.2f} FPS (Target >=  30.0 FPS) -> [{'PASS' if fps_pass else 'FAIL'}]",
            "-" * 65,
            f"Log saved to    : {csv_filename}",
            "=" * 65,
        ]
        report_str = "\n".join(report)
        print(report_str)
        return report_str
