"""The window: turns keys, buttons and vision results into controller calls and keeps the clocks."""
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from . import controller as ctl
from . import music
from .paint import HISTORY, Scene, font

Key = Qt.Key
CHORD_KEYS = {Key.Key_1: "C", Key.Key_2: "A", Key.Key_3: "Dm", Key.Key_4: "F", Key.Key_5: "G",
              Key.Key_Exclam: "C", Key.Key_At: "Am", Key.Key_NumberSign: "Dm", Key.Key_Dollar: "F",
              Key.Key_Percent: "G"}
MESSAGE_SECONDS = 8.0
BUTTON_STYLE = ("QPushButton{color:#eee5ce;background:transparent;border:none;border-bottom:1px solid #3a3f55;"
                "padding:8px 2px}QPushButton:hover{border-bottom:2px solid #5b84ff}"
                "QPushButton:disabled{color:#5c5b60;border-bottom:1px solid #22242e}")


def physical_key(event) -> int:
    """Key by position. With a Persian layout Windows reports Persian characters in event.key()."""
    if sys.platform == "win32":
        code = event.nativeVirtualKey()
        if ord("0") <= code <= ord("9") or ord("A") <= code <= ord("Z"):    # same values as Qt.Key
            return code
    return event.key()


class Stage(QWidget):
    def __init__(self, control: ctl.Controller, audio, make_vision):
        super().__init__()
        self.control, self.audio, self.make_vision = control, audio, make_vision
        self.vision = None
        self.picture = None                    # latest toned camera picture
        self.started = False
        self.show_camera, self.show_guide, self.show_stats = True, True, False
        self.guide_alpha, self._sounding_since = 1.0, None
        self.history = deque()                 # (t, notes, envelopes, intensity)
        self.moves = deque()                   # (t, voice, delta, note)
        self.ghosts = deque()                  # (t, bass before, bass after, root, avoided semitones, label)
        self.trails = {"left": deque(maxlen=9), "right": deque(maxlen=9)}
        self.command_latency = deque(maxlen=200)    # frame captured -> command published, ms
        self.paint_times = deque(maxlen=200)
        self._seq, self._previous_notes = 0, None
        self._message = ("", 0.0)
        self._held = {}                        # physical key -> chord it started
        self.scene = Scene()
        self.setWindowTitle("Polyphony")
        self.setMinimumSize(1180, 600)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._build_buttons()
        self._control_timer = QTimer(self, interval=8, timeout=self.step)
        self._control_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._paint_timer = QTimer(self, interval=33, timeout=self.update)
        self._control_timer.start()
        self._paint_timer.start()

    # ----- controls -------------------------------------------------------
    def _build_buttons(self):
        self.bar = QWidget(self)
        layout = QHBoxLayout(self.bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)
        self.buttons = {}
        for name, action in (("Start", self.start), ("Record", self.record), ("Replay", self.replay),
                             ("Optimize", self.optimize), ("A / B", self.ab), ("Stop", self.stop)):
            button = QPushButton(name.upper())
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)      # otherwise Space would press it
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(action)
            button.setFont(font("mono", 13, 1.5))
            button.setStyleSheet(BUTTON_STYLE)
            layout.addWidget(button)
            self.buttons[name] = button
        layout.addStretch(1)

    def resizeEvent(self, event):
        self.bar.setGeometry(40, self.height() - 62, 560, 40)

    def start(self):
        if self.started:
            return
        self.started = True
        self.buttons["Start"].setEnabled(False)
        if self.control.input_mode == "camera":
            self.vision = self.make_vision()
        self.setFocus()

    def record(self):
        self.start()
        self.control.toggle_record(time.monotonic())

    def replay(self):
        with self._stop_on_error():
            self.start()
            self.control.replay(time.monotonic())

    def optimize(self):
        with self._stop_on_error():
            self.control.optimize(time.monotonic())

    def ab(self):
        with self._stop_on_error():
            self.start()
            self.control.toggle_version(time.monotonic())

    def stop(self):
        self.control.stop(time.monotonic())
        self.publish()

    @contextmanager
    def _stop_on_error(self):
        """A failure while processing must never leave a chord ringing."""
        try:
            yield
        except Exception as error:
            self.stop()
            message = f"Processing error, sound stopped: {type(error).__name__}: {error}"
            if message != self._message[0]:
                traceback.print_exc()
            self.control.message = message
            self._message = (message, time.monotonic())    # a repeat shows again after stop() cleared it

    def toggle_input(self):
        to_keyboard = self.control.input_mode == "camera"
        self.control.set_input_mode(time.monotonic(), "keyboard" if to_keyboard else "camera")
        self.close_vision()
        if not to_keyboard and self.started:
            self.vision = self.make_vision()
        self.guide_alpha, self._sounding_since = 1.0, None

    def close_vision(self):
        if self.vision:
            self.vision.close()
        self.vision, self.picture, self._seq = None, None, 0
        for trail in self.trails.values():
            trail.clear()

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        with self._stop_on_error():
            key, now = physical_key(event), time.monotonic()
            if key in CHORD_KEYS:
                self.start()
                if self.control.input_mode != "keyboard":
                    self.control.message = "Press K to play from the keyboard"
                    return
                shifted = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                chord = "Am" if key == Key.Key_2 and shifted else CHORD_KEYS[key]
                self._held[event.nativeScanCode() or key] = chord
                self.control.key_down(now, chord)
            elif key in (Key.Key_Up, Key.Key_Down):
                self.control.step_layers(now, 1 if key == Key.Key_Up else -1)
            elif key in (Key.Key_Left, Key.Key_Right):
                self.control.step_intensity(now, 0.1 if key == Key.Key_Right else -0.1)
            elif key in (Key.Key_Space, Key.Key_Escape):
                self.stop()
            elif key == Key.Key_H:
                self.show_guide = not (self.show_guide and self.guide_alpha > 0.05)
                self.guide_alpha, self._sounding_since = 1.0, float("inf")      # asked for, so it does not fade
            elif key == Key.Key_V:
                self.show_camera = not self.show_camera
            elif key == Key.Key_F:
                self.showMaximized() if self.isFullScreen() else self.showFullScreen()
            elif key == Key.Key_K:
                self.toggle_input()                    # before start(), so K never opens an unwanted camera
                self.start()
            elif key == Key.Key_D:
                self.show_stats = not self.show_stats
            elif key == Key.Key_S and self.control.input_mode == "camera":
                self.control.swap_hands(now)
            self.publish()

    def keyReleaseEvent(self, event):
        if event.isAutoRepeat():
            return
        chord = self._held.pop(event.nativeScanCode() or physical_key(event), None)
        if chord:
            self.control.key_up(time.monotonic(), chord)

    def focusOutEvent(self, event):            # the key-up of a held chord would never arrive
        self._held = {}
        self.control.release_keys(time.monotonic())
        super().focusOutEvent(event)

    # ----- clock ----------------------------------------------------------
    def publish(self):
        c = self.control
        if self.audio:
            self.audio.send(c.notes, c.audible_layers, c.intensity, c.release)

    def step(self):
        with self._stop_on_error():
            self._advance(time.monotonic())

    def _advance(self, now):
        if self.vision:
            result = self.vision.latest
            if result is not None and result.seq != self._seq:
                self._on_vision(now, result)
            if self.vision.error:
                error = self.vision.error
                self.stop()
                self.toggle_input()
                self.control.message = error + " Keyboard mode is on."
        was_idle = self.control.idle
        self.control.tick(now)
        if self.control.idle and not was_idle:                 # the next visitor gets the guide again
            self.guide_alpha, self._sounding_since = 1.0, None
        self.publish()
        if self.audio:
            self.audio.retry_if_failed()
        self._follow_voices(now)

    def _on_vision(self, now, result):
        c = self.control
        self._seq, self.picture = result.seq, result.picture
        before = c.changed_at
        height, width = result.picture.shape[:2]
        c.on_hands(now, result.hands, width, height)
        if c.changed_at != before:
            self.publish()
            self.command_latency.append((time.monotonic() - result.captured_at) * 1000)
        for side, trail in self.trails.items():
            if side in c.hands:
                trail.append(c.hands[side][[4, 8, 12, 16, 20]].copy())
            else:
                trail.clear()

    def _follow_voices(self, now):
        """Keep what the paths show in step with what the synth is really doing."""
        c = self.control
        if self.audio and self.audio.running:
            envelopes = self.audio.envelopes()
        else:                                  # no sound card: the visual demo still works
            last = self.history[-1][2] if self.history else np.zeros(4)
            target = np.array([float(v < c.audible_layers) for v in range(4)])
            envelopes = last + np.clip(target - last, -0.03, 0.12)
        if c.chord and c.notes != self._previous_notes:
            if self._previous_notes:
                self._note_change(now, self._previous_notes, c)
            self._previous_notes = c.notes
        elif c.chord is None:
            self._previous_notes = None
        notes = c.notes or (self.history[-1][1] if self.history else None)
        if notes and (not self.history or now - self.history[-1][0] >= 0.02):
            self.history.append((now, notes, envelopes, c.intensity))
        for events in (self.history, self.moves, self.ghosts):
            while events and now - events[0][0] > HISTORY:
                events.popleft()
        if c.audible_layers:
            self._sounding_since = self._sounding_since or now
            if now - self._sounding_since > 2.5:
                self.guide_alpha = max(0.0, self.guide_alpha - 0.012)
        elif self._sounding_since != float("inf"):
            self._sounding_since = None

    def _note_change(self, now, before, c):
        for v in range(c.layers):
            self.moves.append((now, v, c.notes[v] - before[v], c.notes[v]))
        saved = music.avoided_leap(before, c.chord, c.notes)
        if saved:
            self.ghosts.append((now, before[0], c.notes[0], *saved, music.chord_label(c.chord, c.notes)))

    # ----- what the painter shows ------------------------------------------
    def notices(self) -> list:
        now, c = time.monotonic(), self.control
        if c.message != self._message[0]:
            self._message = (c.message, now)
        result = []
        if self.audio is None or self.audio.error:
            reason = self.audio.error if self.audio else "could not start"
            result.append(f"No sound output, visuals continue. Retrying. ({reason})")
        elif not self.audio.running:
            result.append("Starting sound...")
        if self.vision and self.vision.status:
            result.append(self.vision.status)
        if c.message and (now - self._message[1] < MESSAGE_SECONDS or c.recorder.active):
            result.append(c.message)
        return result

    def measurements(self) -> list:
        rows = []
        if self.vision and self.vision.inference_times:
            times = np.array(self.vision.inference_times)
            rows.append(f"camera {self.vision.camera_fps:.0f} fps, {self.vision.frames_captured} captured, "
                        f"{self.vision.frames_processed} processed")
            rows.append(f"hand model  p50 {np.median(times):.1f}  p95 {np.percentile(times, 95):.1f} ms")
        if self.command_latency:
            rows.append(f"frame to audio command  p50 {np.median(self.command_latency):.1f} ms (not heard latency)")
        if self.paint_times:
            rows.append(f"painting  p50 {np.median(self.paint_times):.1f} ms")
        if self.audio and self.audio.running:
            s = self.audio.stats()
            rows.append(f"audio {s['sample_rate']} Hz, driver reports {s['output_latency_ms']} ms output latency")
            rows.append(f"underflows {s['underflows']} in {s['callbacks']} callbacks, "
                        f"slowest {s['worst_callback_ms']} ms")
        return rows

    def paintEvent(self, event):
        started = time.perf_counter()
        painter = QPainter(self)
        self.scene.paint(painter, self)
        painter.end()
        self.paint_times.append((time.perf_counter() - started) * 1000)

    def closeEvent(self, event):
        self.control.stop(time.monotonic())
        self.publish()
        self.close_vision()
        if self.audio:
            self.audio.close()
        super().closeEvent(event)
