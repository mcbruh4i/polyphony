"""Camera capture and hand landmarking on two threads joined by a one-slot mailbox."""
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass
class VisionResult:
    seq: int
    captured_at: float
    frame: np.ndarray                              # mirrored BGR, the same pixels the model saw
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
        self.inference_times = []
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
            thread.join(timeout=2.0)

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
                self._fail("No camera found. Close other camera apps, then press K twice.")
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
                self._slot = (self.frames_captured, time.monotonic(), cv2.flip(frame, 1))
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
                last_seq, last_ms = 0, -1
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
                    self.inference_times = (self.inference_times + [elapsed])[-600:]
                    self.latest = VisionResult(last_seq, captured_at, frame, hands, elapsed)
                    self.status = ""
        except Exception as error:
            self._fail(f"Hand tracking unavailable: {error}")
