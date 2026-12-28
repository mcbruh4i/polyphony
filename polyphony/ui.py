"""One painted stage: mirrored performer, four voice paths, large serif type."""
import random
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QImage, QKeySequence, QPainter, QPen,
                           QPixmap, QPolygonF, QShortcut)
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from . import config, controller as ctl, gestures, music

INK = QColor(7, 8, 13)
CREAM = QColor(238, 229, 206)
MUTED = QColor(150, 146, 136)
BLUE = QColor(38, 74, 190)
VOICE_COLORS = (QColor(52, 92, 232), QColor(70, 160, 236), QColor(162, 146, 255), QColor(240, 231, 208))
VOICE_WIDTHS = (8.0, 5.0, 3.5, 2.0)
VOICE_NAMES = ("BASS", "TENOR", "ALTO", "SOPRANO")
HISTORY = 7.0
PITCH_LOW, PITCH_HIGH = 40, 81
SERIF = ["Cormorant Garamond", "Georgia", "Times New Roman", "DejaVu Serif"]
MONO = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Courier New"]
CHORD_KEYS = {Qt.Key.Key_1: "C", Qt.Key.Key_2: "Dm", Qt.Key.Key_3: "Em", Qt.Key.Key_4: "F", Qt.Key.Key_5: "G",
              Qt.Key.Key_Exclam: "C", Qt.Key.Key_At: "Am", Qt.Key.Key_NumberSign: "Em",
              Qt.Key.Key_Dollar: "F", Qt.Key.Key_Percent: "G"}
GUIDE = (("LEFT HAND", "1 finger  C    ·    2  Dm    ·    2 tilted  Am"),
         ("", "3  Em    ·    4  F    ·    open hand  G    ·    fist  stop"),
         ("RIGHT HAND", "raise it to add voices, one to four"),
         ("BOTH", "move apart to play louder"))


def font(families, size, weight=QFont.Weight.Normal, spacing=0.0):
    f = QFont()
    f.setFamilies(families)
    f.setPixelSize(max(9, int(size)))
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


def pitch_y(note, height):
    """Shared by every voice, so path height is the real pitch."""
    return height * (0.75 - 0.47 * (note - PITCH_LOW) / (PITCH_HIGH - PITCH_LOW))


def make_grain(width=256, height=256) -> QPixmap:
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (height, width), np.uint8)
    pixels = np.dstack([noise, noise, noise, np.full_like(noise, 11)]).astype(np.uint8)
    pixels = pixels.copy()
    image = QImage(pixels.data, width, height, width * 4, QImage.Format.Format_ARGB32)
    return QPixmap.fromImage(image.copy())


class Stage(QWidget):
    """Owns the timers; turns vision and keyboard input into controller calls and draws the result."""

    def __init__(self, control: ctl.Controller, audio, make_vision):
        super().__init__()
        self.control, self.audio, self.make_vision = control, audio, make_vision
        self.vision = None
        self.started = False
        self.show_camera, self.show_guide, self.show_stats = True, True, False
        self.guide_alpha, self._sounding_since = 1.0, None
        self.history = deque()                 # (t, notes, envelopes, intensity)
        self.moves = deque()                   # (t, voice, delta, note)
        self.trails = {"left": deque(maxlen=9), "right": deque(maxlen=9)}
        self.command_latency = []              # frame captured -> command published, ms
        self._seq, self._previous_notes, self._frame = 0, None, None
        self._held = {}                        # physical key -> chord it started
        self._grain = make_grain()
        self._glow = None
        self.setWindowTitle("Polyphony")
        self.setMinimumSize(900, 560)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._build_buttons()
        QShortcut(QKeySequence("Esc"), self, activated=self.stop)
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
        layout.setSpacing(26)
        self.buttons = {}
        for key, text, action in (("start", "Start", self.start), ("record", "Record", self.record),
                                  ("replay", "Replay", self.replay), ("optimize", "Optimize", self.optimize),
                                  ("ab", "A / B", self.ab), ("stop", "Stop", self.stop)):
            button = QPushButton(text.upper())
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(action)
            button.setFont(font(MONO, 13, spacing=2.0))
            button.setStyleSheet(
                "QPushButton{color:#eee5ce;background:transparent;border:none;border-bottom:1px solid #3a3d4a;"
                "padding:8px 2px}QPushButton:hover{border-bottom:2px solid #5b84ff}"
                "QPushButton:disabled{color:#55545a}")
            layout.addWidget(button)
            self.buttons[key] = button
        layout.addStretch(1)

    def start(self):
        if self.started:
            return
        self.started = True
        if self.control.input_mode == "camera":
            self.vision = self.make_vision()
        self.setFocus()

    def record(self):
        self.start()
        self.control.toggle_record(time.monotonic())

    def replay(self):
        self.start()
        self.control.replay(time.monotonic())

    def optimize(self):
        self.control.optimize(time.monotonic())

    def ab(self):
        self.start()
        self.control.toggle_version(time.monotonic())

    def stop(self):
        self.control.stop(time.monotonic())
        self.publish()

    def toggle_input(self):
        now = time.monotonic()
        if self.control.input_mode == "camera":
            self.control.set_input_mode(now, "keyboard")
            self.close_vision()
            self.control.message = "Keyboard: hold 1-5 (Shift+2 = Am), arrows set voices and volume"
        else:
            self.control.set_input_mode(now, "camera")
            if self.started:
                self.vision = self.make_vision()
            self.control.message = "Camera input"

    def close_vision(self):
        if self.vision:
            self.vision.close()
        self.vision, self._frame, self._seq = None, None, 0
        for trail in self.trails.values():
            trail.clear()

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        key, now = event.key(), time.monotonic()
        if key in CHORD_KEYS:
            self.start()
            if self.control.input_mode != "keyboard":
                self.control.message = "Press K to play from the keyboard"
                return
            chord = CHORD_KEYS[key]
            if chord == "Dm" and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                chord = "Am"
            self._held[event.nativeScanCode() or key] = chord
            self.control.key_down(now, chord)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.control.step_layers(now, 1 if key == Qt.Key.Key_Up else -1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.control.step_intensity(now, 0.1 if key == Qt.Key.Key_Right else -0.1)
        elif key == Qt.Key.Key_Space:
            self.stop()
        elif key == Qt.Key.Key_H:
            self.show_guide = not self.show_guide or self.guide_alpha < 0.05
            self.guide_alpha, self._sounding_since = 1.0, float("inf")
        elif key == Qt.Key.Key_V:
            self.show_camera = not self.show_camera
        elif key == Qt.Key.Key_F:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif key == Qt.Key.Key_K:
            self.start()
            self.toggle_input()
        elif key == Qt.Key.Key_D:
            self.show_stats = not self.show_stats
        elif key == Qt.Key.Key_S and self.control.input_mode == "camera":
            self.control.stop(now)
            self.control.tracker.swap = not self.control.tracker.swap
            self.control.tracker.reset()
            self.control.message = "Hands swapped" if self.control.tracker.swap else "Hands restored"
        self.publish()

    def keyReleaseEvent(self, event):
        if event.isAutoRepeat():
            return
        chord = self._held.pop(event.nativeScanCode() or event.key(), None)
        if chord:
            self.control.key_up(time.monotonic(), chord)

    def focusOutEvent(self, event):
        self._held = {}
        self.control.release_keys(time.monotonic())
        super().focusOutEvent(event)

    # ----- clock ----------------------------------------------------------
    def publish(self):
        c = self.control
        if self.audio:
            self.audio.send(c.notes, c.audible_layers, c.intensity, c.release)

    def step(self):
        now = time.monotonic()
        c = self.control
        fresh = None
        if self.vision:
            result = self.vision.latest
            if result is not None and result.seq != self._seq:
                fresh, self._seq, self._frame = result, result.seq, result.frame
                before = c.changed_at
                height, width = result.frame.shape[:2]
                c.on_hands(now, result.hands, width, height)
                for side, trail in self.trails.items():
                    if side in c.hands:
                        trail.append(c.hands[side][[4, 8, 12, 16, 20]].copy())
                    else:
                        trail.clear()
                if c.changed_at != before:
                    self.command_latency = (self.command_latency + [0.0])[-200:]
                    self.publish()
                    self.command_latency[-1] = (time.monotonic() - fresh.captured_at) * 1000
            if self.vision.error:
                error = self.vision.error
                self.toggle_input()
                c.message = error + " Keyboard mode is on."
        c.tick(now)
        self.publish()
        self._follow_voices(now)

    def _follow_voices(self, now):
        c = self.control
        if self.audio and self.audio.running:
            envelopes = self.audio.envelopes()
        else:                                  # no sound card: the visual demo still works
            last = self.history[-1][2] if self.history else np.zeros(4)
            target = np.array([float(v < c.audible_layers) for v in range(4)])
            envelopes = last + np.clip(target - last, -0.03, 0.12)
        if c.notes and c.notes != self._previous_notes:
            if self._previous_notes:
                for v in range(4):
                    if v < c.layers:
                        self.moves.append((now, v, c.notes[v] - self._previous_notes[v], c.notes[v]))
            self._previous_notes = c.notes
        if c.chord is None:
            self._previous_notes = None
        notes = c.notes or (self.history[-1][1] if self.history else None)
        if notes and (not self.history or now - self.history[-1][0] >= 0.02):
            self.history.append((now, notes, envelopes, c.intensity))
        while self.history and now - self.history[0][0] > HISTORY:
            self.history.popleft()
        while self.moves and now - self.moves[0][0] > HISTORY:
            self.moves.popleft()
        if c.chord and c.audible_layers:
            self._sounding_since = self._sounding_since or now
            if now - self._sounding_since > 2.5:
                self.guide_alpha = max(0.0, self.guide_alpha - 0.012)
        elif self._sounding_since != float("inf"):
            self._sounding_since = None

    # ----- painting -------------------------------------------------------
    def resizeEvent(self, event):
        self.bar.setGeometry(40, self.height() - 62, self.width() - 80, 40)

    def _stage_rect(self, frame) -> QRectF:
        """Camera and landmarks share this mapping: the frame covers the window, centred."""
        height, width = frame.shape[:2] if frame is not None else (config.CAMERA_HEIGHT, config.CAMERA_WIDTH)
        scale = max(self.width() / width, self.height() / height)
        w, h = width * scale, height * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), INK)
        frame, rect = self._frame, self._stage_rect(self._frame)
        if frame is not None and self.show_camera:
            image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                           QImage.Format.Format_BGR888)
            p.setOpacity(0.38)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(rect, image)
            p.setOpacity(1.0)
        p.drawTiledPixmap(self.rect(), self._grain)
        self._paint_paths(p)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_hands(p, frame, rect)
        self._paint_text(p)
        p.end()

    def _voice_path(self, voice, now, left, right):
        height = self.height()
        def y_of(note):
            return pitch_y(note, height)
        segments, current, previous_y = [], [], None
        for t, notes, envelopes, intensity in self.history:
            x = right - (now - t) / HISTORY * (right - left)
            y = y_of(notes[voice])
            if envelopes[voice] <= 0.004:
                if current:
                    segments.append(current)
                current, previous_y = [], None
                continue
            if previous_y is not None and y != previous_y:
                y = previous_y + (y - previous_y) * 0.55      # short bend instead of a vertical step
                if abs(y - y_of(notes[voice])) < 1:
                    y = y_of(notes[voice])
            previous_y = y
            current.append((QPointF(x, y), float(envelopes[voice]) * (0.3 + 0.7 * intensity)))
        if current:
            segments.append(current)
        return segments

    def _paint_paths(self, p):
        if not self.history:
            return
        now = time.monotonic()
        left, right = self.width() * 0.06, self.width() * 0.86
        scale = 0.25
        size = (int(self.width() * scale), int(self.height() * scale))
        if self._glow is None or (self._glow.width(), self._glow.height()) != size:
            self._glow = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
        self._glow.fill(0)
        paths = [self._voice_path(v, now, left, right) for v in range(4)]
        glow = QPainter(self._glow)                # quarter resolution: wide strokes are cheap here
        glow.setRenderHint(QPainter.RenderHint.Antialiasing)
        glow.scale(scale, scale)
        for v, segments in enumerate(paths):
            for segment in segments:
                color = QColor(VOICE_COLORS[v])
                color.setAlphaF(min(1.0, 0.42 * segment[-1][1]))
                line = QPolygonF([point for point, _ in segment[::2]] + [segment[-1][0]])
                for width in (VOICE_WIDTHS[v] * 5, VOICE_WIDTHS[v] * 2.4):
                    glow.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                     Qt.PenJoinStyle.RoundJoin))
                    glow.drawPolyline(line)
        glow.end()
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.rect(), self._glow)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for v, segments in enumerate(paths):
            for segment in segments:
                # A few brightness bands show the release fading along the path.
                for start in range(0, len(segment), 24):
                    part = segment[start:start + 25]
                    if len(part) < 2:
                        continue
                    color = QColor(VOICE_COLORS[v])
                    color.setAlphaF(min(1.0, 0.15 + 0.85 * part[-1][1]))
                    pen = QPen(color, VOICE_WIDTHS[v], Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)
                    if v == 2:
                        pen.setDashPattern([3.0, 1.2])
                    p.setPen(pen)
                    line = QPolygonF([point for point, _ in part])
                    p.drawPolyline(line)
                    if v == 1:                      # tenor is a double line
                        p.setPen(QPen(INK, VOICE_WIDTHS[v] * 0.4))
                        p.drawPolyline(line)
        p.setFont(font(MONO, 12, spacing=1.0))
        for t, voice, delta, note in self.moves:
            x = right - (now - t) / HISTORY * (right - left)
            y = pitch_y(note, self.height())
            p.setPen(CREAM if delta else MUTED)
            p.drawText(QPointF(x + 4, y - 9), f"{delta:+d}" if delta else "held")
        if self.control.notes:
            for v in range(self.control.layers):
                note = self.control.notes[v]
                y = pitch_y(note, self.height())
                p.setPen(VOICE_COLORS[v])
                p.drawText(QPointF(right + 14, y + 4), f"{music.note_name(note):<4}{VOICE_NAMES[v]}")

    def _paint_hands(self, p, frame, rect):
        c = self.control
        if frame is None or not c.hands:
            return
        height, width = frame.shape[:2]
        def place(point):
            return QPointF(rect.x() + point[0] / width * rect.width(),
                           rect.y() + point[1] / height * rect.height())
        for side, points in c.hands.items():
            trail = list(self.trails[side])
            for finger in range(5):
                for i in range(1, len(trail)):
                    p.setPen(QPen(QColor(120, 160, 255, int(18 * i)), 1.4))
                    p.drawLine(place(trail[i - 1][finger]), place(trail[i][finger]))
            p.setPen(Qt.PenStyle.NoPen)
            for i, point in enumerate(points):
                p.setBrush(CREAM if i % 4 == 0 else QColor(120, 160, 255, 210))
                radius = 4.5 if i % 4 == 0 else 2.6
                p.drawEllipse(place(point), radius, radius)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(CREAM)
            p.setFont(font(MONO, 13, spacing=2.0))
            role = "LEFT · CHORD" if side == "left" else "RIGHT · VOICES"
            if side == "left" and c.shape:
                role += "  " + {gestures.AMBIGUOUS: "?", gestures.FIST: "FIST"}.get(
                    c.shape, gestures.SHAPE_CHORD.get(c.shape, ""))
            p.drawText(place(points[0]) + QPointF(-50, 28), role)
        if "right" in c.hands:
            for level, line in enumerate(config.LAYER_LINES, start=2):
                y = rect.y() + line * rect.height()
                p.setPen(QPen(QColor(238, 229, 206, 70 if c.layers >= level else 28), 1, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(self.width() * 0.90, y), QPointF(self.width() * 0.97, y))
                p.setFont(font(MONO, 11))
                p.drawText(QPointF(self.width() * 0.975, y + 4), str(level))

    def _paint_text(self, p):
        c, w, h = self.control, self.width(), self.height()
        unit = min(w / 1280, h / 720)
        p.setPen(CREAM)
        p.setFont(font(SERIF, 30 * unit, spacing=6 * unit))
        p.drawText(QPointF(40, 56 * unit + 8), "POLYPHONY")
        p.setFont(font(MONO, 12, spacing=2.0))
        p.setPen(MUTED)
        mode = "REPLAY " + ("B · EXACT" if c.version == "exact" else "A · AS PLAYED") if c.mode == ctl.REPLAY \
            else ("CAMERA" if c.input_mode == "camera" else "KEYBOARD")
        p.drawText(QPointF(40, 56 * unit + 32), f"{mode}   VOICES {c.audible_layers}/4   "
                                               f"LEVEL {int(c.intensity * 100):>3}")
        if c.recorder.active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(224, 74, 74))
            p.drawEllipse(QPointF(w - 110, 40), 6, 6)
            p.setPen(CREAM)
            p.drawText(QPointF(w - 96, 45), f"REC {time.monotonic() - c.recorder._start:4.1f}")
            p.setBrush(Qt.BrushStyle.NoBrush)
        label = music.chord_label(c.chord, c.notes) if c.chord else ("—" if self.started else "")
        p.setFont(font(SERIF, 112 * unit))
        p.setPen(CREAM if c.chord else QColor(238, 229, 206, 70))
        p.drawText(QRect(int(w * 0.45), 10, int(w * 0.55) - 40, int(150 * unit)),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)

        notices = []
        if self.audio and self.audio.error:
            notices.append("NO AUDIO OUTPUT — visuals continue. " + self.audio.error)
        if self.vision and self.vision.status and not self.vision.error:
            notices.append(self.vision.status)
        if c.message:
            notices.append(c.message)
        p.setFont(font(MONO, 13))
        p.setPen(CREAM)
        for i, text in enumerate(notices):
            p.drawText(QPointF(40, h - 84 - 20 * i), text)

        if not self.started:
            p.setFont(font(SERIF, 68 * unit))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Play four voices\nwith two hands.")
        if self.show_guide and self.guide_alpha > 0.01:
            p.setOpacity(self.guide_alpha)
            top = h * 0.72 if self.started else h * 0.70
            for i, (title, text) in enumerate(GUIDE):
                y = top + i * 21
                p.setFont(font(MONO, 12, spacing=2.0))
                p.setPen(MUTED)
                p.drawText(QPointF(w * 0.27, y), title)
                p.setPen(CREAM)
                p.setFont(font(MONO, 13))
                p.drawText(QPointF(w * 0.27 + 130, y), text)
            p.setOpacity(1.0)
        if c.arrangements:
            self._paint_comparison(p)
        if self.show_stats:
            self._paint_stats(p)

    def _paint_comparison(self, p):
        c = self.control
        live, exact = c.arrangements["live"], c.arrangements["exact"]
        x, y = 40, 56 * min(self.width() / 1280, self.height() / 720) + 76
        p.setFont(font(SERIF, 22))
        p.setPen(CREAM)
        p.drawText(QPointF(x, y), "Two arrangements, same timing")
        p.setFont(font(MONO, 13))
        rows = [f"{'':14}{'COST':>7}{'MOTION':>8}{'HARD':>6}{'SOFT':>6}   B/T/A/S semitones"]
        for name, result in (("A live", live), ("B exact", exact)):
            rows.append(f"{name:14}{result['cost']:7.1f}{result['raw_total']:8d}{len(result['hard']):6d}"
                        f"{len(result['soft']):6d}   {'/'.join(map(str, result['raw']))}")
        rows.append(f"{live['changes']} chord changes · dynamic programming, not machine learning")
        for i, row in enumerate(rows):
            p.setPen(MUTED if i in (0, 3) else CREAM)
            p.drawText(QPointF(x, y + 24 + 19 * i), row)

    def _paint_stats(self, p):
        rows = []
        if self.vision and self.vision.inference_times:
            times = np.array(self.vision.inference_times)
            rows.append(f"frames {self.vision.frames_captured} captured / {self.vision.frames_processed} processed")
            rows.append(f"inference p50 {np.median(times):.1f} ms  p95 {np.percentile(times, 95):.1f} ms")
        if self.command_latency:
            rows.append(f"frame->command p50 {np.median(self.command_latency):.1f} ms (not heard latency)")
        if self.audio and self.audio.running:
            s = self.audio.stats()
            rows.append(f"audio {s['sample_rate']} Hz  reported output latency {s['output_latency_ms']} ms")
            rows.append(f"underflows {s['underflows']} / {s['callbacks']} callbacks  worst {s['worst_callback_ms']} ms")
        p.setFont(font(MONO, 12))
        p.setPen(CREAM)
        for i, row in enumerate(rows):
            p.drawText(QPointF(self.width() - 430, self.height() * 0.82 + 17 * i), row)

    def closeEvent(self, event):
        self.control.stop(time.monotonic())
        self.publish()
        self.close_vision()
        if self.audio:
            self.audio.close()
        super().closeEvent(event)
