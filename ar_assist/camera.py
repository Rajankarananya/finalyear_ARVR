"""Camera capture device wrapper with threaded non-blocking frame buffer.

Opens the capture device using native platform backends (cv2.CAP_AVFOUNDATION on macOS)
and runs frame capture in a dedicated background daemon thread to eliminate I/O blocking
from the main processing and rendering loop.
"""

import sys
import threading
import time
import cv2
import numpy as np


class CameraStream:
    """Threaded camera reader that continuously polls and keeps only the latest frame."""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        threaded: bool = True,
    ) -> None:
        self.index = index
        self.target_width = width
        self.target_height = height
        self.target_fps = target_fps
        self.threaded = threaded

        # 1. Platform-specific backend selection
        if sys.platform == "darwin":
            self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        else:
            self.cap = cv2.VideoCapture(index)

        self.actual_width = 0
        self.actual_height = 0
        self.actual_fps = 0.0

        if not self.cap.isOpened():
            return

        # 2. Configure capture properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, target_fps)

        # 3. Query and report actual camera properties
        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))

        print(
            f"[Camera] Initialized device #{index}: {self.actual_width}x{self.actual_height} @ {self.actual_fps:.1f} FPS "
            f"(Requested: {width}x{height} @ {target_fps} FPS)"
        )
        if (
            self.actual_width != width
            or self.actual_height != height
            or (self.actual_fps > 0 and abs(self.actual_fps - target_fps) > 1.0)
        ):
            print(
                f"[Camera] Note: Hardware negotiated values differ: "
                f"{self.actual_width}x{self.actual_height} @ {self.actual_fps:.1f} FPS "
                f"instead of {width}x{height} @ {target_fps} FPS."
            )

        # 4. Background capture thread setup
        self.running = False
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_ret: bool = False
        self.thread: threading.Thread | None = None

        if self.threaded:
            self.running = True
            # Prime first frame synchronously
            ret, frame = self.cap.read()
            self.latest_ret = ret
            self.latest_frame = frame
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def _capture_loop(self) -> None:
        """Daemon worker continually fetching the newest available frame."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            with self.lock:
                self.latest_ret = ret
                self.latest_frame = frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Fetch the latest frame immediately without waiting on camera shutter I/O."""
        if not self.threaded:
            return self.cap.read()

        with self.lock:
            if self.latest_frame is None:
                return self.latest_ret, None
            return self.latest_ret, self.latest_frame.copy()

    def release(self) -> None:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        if self.cap.isOpened():
            self.cap.release()
