"""Camera capture and hand landmarking on two threads joined by a one-slot mailbox."""
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import config

# Opening a webcam through Media Foundation can take many seconds without this. Must precede cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

BLUE_LIGHT = ((0, (7, 8, 13)), (60, (14, 24, 66)), (130, (40, 70, 158)), (200, (104, 136, 204)),
              (255, (176, 194, 222)))                                          # grey level: RGB
WINDOWS_BLOCKED_DLL = 4551


def blue_light_table() -> np.ndarray:
    grey = [g for g, _ in BLUE_LIGHT]
    channels = [np.interp(np.arange(256), grey, [rgb[c] for _, rgb in BLUE_LIGHT]) for c in (2, 1, 0)]
    return np.stack(channels, axis=1).astype(np.uint8).reshape(256, 1, 3)


@dataclass
class VisionResult:
    seq: int
    captured_at: float
    picture: np.ndarray                            # mirrored, toned BGR for display; same geometry as the model saw
    hands: list = field(default_factory=list)      # [(label, score, (21, 2) pixel array)]
    inference_ms: float = 0.0


class VisionWorker:
    """Latest frame wins: a slow model skips frames instead of building a backlog."""

    def __init__(self, camera: int = 0, video: str = None):
        self.camera, self.video = camera, video
        self.latest = None
        self.status, self.error = "Starting camera...", ""
        self.frames_captured = 0
        self.frames_processed = 0
        self.inference_times = deque(maxlen=600)
        self.capture_times = deque(maxlen=30)
        self._slot = None
        self._ready = threading.Event()
        self._quit = threading.Event()
        self._threads = [threading.Thread(target=self._capture, daemon=True),
                         threading.Thread(target=self._infer, daemon=True)]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        self._quit.set()
        self._ready.set()
        for thread in self._threads:
            thread.join(timeout=0.5)               # daemons; a stuck driver must not freeze the window

    @property
    def camera_fps(self) -> float:
        times = tuple(self.capture_times)
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 5 else 0.0

    def _hint(self, grey) -> str:
        if grey.mean() < 6:
            return "The camera picture is black. Check the lens cover or privacy switch."
        if 0 < self.camera_fps < 14:
            return f"The camera only delivers {self.camera_fps:.0f} fps. More light usually helps."
        return ""

    def _fail(self, message: str) -> None:
        self.error = self.error or message
        self._quit.set()
        self._ready.set()

    def _open(self, cv2):
        if self.video:
            return cv2.VideoCapture(self.video)
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            capture = cv2.VideoCapture(self.camera, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
                capture.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if capture.read()[0]:
                    return capture
            capture.release()
        return None

    def _capture(self) -> None:
        try:
            import cv2
            capture = self._open(cv2)
            if capture is None or not capture.isOpened():
                self._fail("No camera found. Close other camera apps, then press K to retry.")
                return
            failures = 0
            next_frame = time.monotonic()
            while not self._quit.is_set():
                ok, frame = capture.read()
                if not ok:
                    if self.video:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    failures += 1
                    if failures > 60:
                        self._fail("Camera stopped sending frames.")
                        break
                    time.sleep(0.02)
                    continue
                failures = 0
                if self.video:                     # files decode instantly; pace them like a camera
                    next_frame += 1.0 / config.CAMERA_FPS
                    time.sleep(max(0.0, next_frame - time.monotonic()))
                if frame.shape[1] > config.CAMERA_WIDTH:
                    height = round(frame.shape[0] * config.CAMERA_WIDTH / frame.shape[1])
                    frame = cv2.resize(frame, (config.CAMERA_WIDTH, height))
                self.frames_captured += 1
                now = time.monotonic()
                self.capture_times.append(now)
                self._slot = (self.frames_captured, now, cv2.flip(frame, 1))
                self._ready.set()
            capture.release()
        except Exception as error:
            self._fail(f"Camera error: {error}")

    def _infer(self) -> None:
        try:
            if not config.MODEL_PATH.is_file():
                self._fail("Model file missing. Run setup, or press K for keyboard.")
                return
            import cv2
            import mediapipe as mp
            vision = mp.tasks.vision
            # A buffer, not a path: MediaPipe cannot open non-ASCII paths on Windows.
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=config.MODEL_PATH.read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_hands=2)
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                last_seq, last_ms, tone = 0, -1, blue_light_table()
                while not self._quit.is_set():
                    self._ready.wait(0.1)
                    self._ready.clear()
                    slot = self._slot
                    if slot is None or slot[0] == last_seq:
                        continue
                    last_seq, captured_at, frame = slot
                    last_ms = max(last_ms + 1, int(captured_at * 1000))
                    started = time.perf_counter()
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    found = landmarker.detect_for_video(image, last_ms)
                    elapsed = (time.perf_counter() - started) * 1000
                    height, width = frame.shape[:2]
                    hands = [(side[0].category_name, side[0].score,
                              np.array([(p.x * width, p.y * height) for p in marks], np.float32))
                             for side, marks in zip(found.handedness, found.hand_landmarks)]
                    self.frames_processed += 1
                    self.inference_times.append(elapsed)
                    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    self.latest = VisionResult(last_seq, captured_at, cv2.applyColorMap(grey, tone), hands, elapsed)
                    self.status = self._hint(grey)
        except Exception as error:
            if getattr(error, "winerror", None) == WINDOWS_BLOCKED_DLL:
                error = "Windows Smart App Control blocked MediaPipe. Close the app and run: setup.bat --sac"
            self._fail(f"Hand tracking unavailable: {error}")
