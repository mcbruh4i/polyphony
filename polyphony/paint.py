"""Everything drawn on the stage. Reads the stage's state and never changes it."""
import math
import time
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)

from . import config, gestures, music
from . import controller as ctl

INK, CREAM, MUTED = QColor(7, 8, 13), QColor(238, 229, 206), QColor(158, 154, 146)
RED = QColor(224, 74, 74)
VOICE_COLORS = (QColor(58, 98, 240), QColor(74, 168, 240), QColor(170, 152, 255), QColor(244, 236, 214))
VOICE_WIDTHS = (8.0, 5.0, 3.5, 2.0)
VOICE_NAMES = ("BASS", "TENOR", "ALTO", "SOPRANO")
HISTORY = 7.0                                      # seconds visible on the stage
PITCH_LOW, PITCH_HIGH = 40, 81
FAMILIES = {"serif": ["Instrument Serif", "Georgia", "Times New Roman"],
            "mono": ["IBM Plex Mono", "Consolas", "Courier New"]}
CAMERA_GUIDE = (("LEFT HAND", "1 finger C · 2 A · 2 tilted Am · 3 Dm · 4 F · open hand G"),
                ("", "a fist with either hand = silence"),
                ("RIGHT HAND", "keep it open, raise it to bring in voices"),
                ("BOTH HANDS", "move them apart to play louder"),
                ("KEYS", "SPACE silence · S swap hands · K keyboard"))
KEYBOARD_GUIDE = (("HOLD", "1 C · 2 A · Shift+2 Am · 3 Dm · 4 F · 5 G"),
                  ("↑ ↓", "bring voices in and out"),
                  ("← →", "softer, louder"),
                  ("SPACE", "silence   ·   K  back to the camera"))


def load_fonts() -> None:
    for path in (config.ROOT / "assets" / "fonts").glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(path))


@lru_cache(maxsize=64)
def font(kind: str, size: int, spacing: float = 0.0) -> QFont:
    f = QFont()
    f.setFamilies(FAMILIES[kind])
    f.setPixelSize(max(9, size))
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


def with_alpha(color: QColor, alpha: float) -> QColor:
    result = QColor(color)
    result.setAlphaF(max(0.0, min(1.0, alpha)))
    return result


def pitch_y(note: int, height: float) -> float:
    """Shared by every voice, so path height is the real pitch."""
    return height * (0.76 - 0.42 * (note - PITCH_LOW) / (PITCH_HIGH - PITCH_LOW))


def status_word(control) -> str:
    return getattr(control, "status", None) or ("PLAYING" if control.chord else "READY")


def left_tilt(points):
    """Degrees from vertical, or None when the recogniser does not provide it."""
    try:
        return float(gestures.features(points)["tilt"])
    except (AttributeError, KeyError):
        return None


def make_grain(size=256) -> QPixmap:
    noise = np.random.default_rng(7).integers(0, 256, (size, size), np.uint8)
    pixels = np.dstack([noise, noise, noise, np.full_like(noise, 13)]).copy()
    return QPixmap.fromImage(QImage(pixels.data, size, size, size * 4, QImage.Format.Format_ARGB32).copy())


class Scene:
    def __init__(self):
        load_fonts()
        self._grain = make_grain()
        self._veil = None
        self._glow = None

    def paint(self, p: QPainter, stage) -> None:
        self.w, self.h = stage.width(), stage.height()
        self.unit = max(0.8, min(self.w / 1280, self.h / 720))
        now = time.monotonic()
        p.fillRect(stage.rect(), INK)
        frame = self._frame_rect(stage.picture)
        if stage.picture is not None and stage.show_camera:
            self._paint_camera(p, stage.picture, frame)
        p.drawPixmap(0, 0, self._veil_layer(stage))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_paths(p, stage, now)
        if stage.picture is not None:
            self._paint_hands(p, stage, frame)
        self._paint_header(p, stage, now)
        self._paint_footer(p, stage)
        if stage.control.comparing:
            self._paint_comparison(p, stage.control)

    # ----- backdrop -------------------------------------------------------
    def _frame_rect(self, picture) -> QRectF:
        """Picture and landmarks share this mapping: the frame covers the window, centred."""
        height, width = picture.shape[:2] if picture is not None else (config.CAMERA_HEIGHT, config.CAMERA_WIDTH)
        scale = max(self.w / width, self.h / height)
        w, h = width * scale, height * scale
        return QRectF((self.w - w) / 2, (self.h - h) / 2, w, h)

    def _paint_camera(self, p, picture, rect) -> None:
        image = QImage(picture.data, picture.shape[1], picture.shape[0], picture.strides[0],
                       QImage.Format.Format_BGR888)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(rect, image)

    def _veil_layer(self, stage) -> QPixmap:
        """Static layer, rebuilt only on resize: blue light, darker edges for legible type, grain."""
        ratio = stage.devicePixelRatioF()              # native pixels, so grain stays fine at 125-200 %
        if self._veil is None or self._veil.size() != stage.size() * ratio:
            self._veil = QPixmap(stage.size() * ratio)
            self._veil.setDevicePixelRatio(ratio)
            self._grain.setDevicePixelRatio(ratio)
            self._veil.fill(Qt.GlobalColor.transparent)
            p = QPainter(self._veil)
            light = QRadialGradient(self.w * 0.5, self.h * 1.1, self.w * 0.62)
            light.setColorAt(0.0, QColor(34, 70, 214, 96))
            light.setColorAt(1.0, QColor(34, 70, 214, 0))
            p.fillRect(stage.rect(), light)
            shade = QLinearGradient(0, 0, 0, self.h)
            for stop, alpha in ((0.0, 210), (0.26, 40), (0.70, 0), (1.0, 235)):
                shade.setColorAt(stop, QColor(7, 8, 13, alpha))
            p.fillRect(stage.rect(), shade)
            p.drawTiledPixmap(stage.rect(), self._grain)
            p.end()
        return self._veil

    # ----- voices ---------------------------------------------------------
    def _bands(self, stage, voice, now) -> list:
        """[(points, brightness, start time)]. A held note stays one segment however long it sounds."""
        bands, y = [], None
        for t, notes, envelopes, intensity in stage.history:
            if envelopes[voice] <= 0.004:
                y = None
                continue
            level = float(envelopes[voice]) * (0.3 + 0.7 * intensity)
            target = pitch_y(notes[voice], self.h)
            x = self.right - (now - t) * self.speed
            if y is None:
                bands.append(([QPointF(x, target)], level, t))
                y = target
                continue
            flat = y == target
            y = target if abs(target - y) < 1.5 else y + (target - y) * 0.55    # short bend, not a cliff
            points, brightness, _ = bands[-1]
            if abs(level - brightness) > 0.05:
                bands.append(([points[-1], QPointF(x, y)], level, t))
            elif flat and len(points) > 1 and points[-2].y() == y:
                points[-1] = QPointF(x, y)
            else:
                points.append(QPointF(x, y))
        return bands

    def _paint_paths(self, p, stage, now) -> None:
        left, self.right = self.w * 0.05, self.w * 0.85
        self.speed = (self.right - left) / HISTORY
        voices = [self._bands(stage, v, now) for v in range(4)]
        if any(voices):
            self._paint_glow(p, stage, voices)
        for v, bands in enumerate(voices):
            for points, level, t in bands:
                line = QPolygonF(points)
                pen = QPen(with_alpha(VOICE_COLORS[v], 0.15 + 0.85 * level), VOICE_WIDTHS[v],
                           Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)
                if v == 2:                          # dashes are pinned to musical time, so they do not shimmer
                    pen.setDashPattern([3.0, 1.2])
                    pen.setDashOffset(t * self.speed / VOICE_WIDTHS[v] % 4.2)
                p.setPen(pen)
                p.drawPolyline(line)
                if v == 1:                          # the tenor is a double line
                    p.setPen(QPen(INK, VOICE_WIDTHS[v] * 0.4))
                    p.drawPolyline(line)
        self._paint_moves(p, stage, now)
        c = stage.control
        if c.notes and c.chord:
            level = stage.history[-1][2] if stage.history else np.zeros(4)
            p.setFont(font("mono", 13, 1.0))
            for v in range(c.layers):
                y = pitch_y(c.notes[v], self.h)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(with_alpha(VOICE_COLORS[v], 0.3 + 0.7 * float(level[v])))
                p.drawEllipse(QPointF(self.right, y), VOICE_WIDTHS[v] * 0.8 + 1, VOICE_WIDTHS[v] * 0.8 + 1)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(VOICE_COLORS[v].lighter(125))
                p.drawText(QPointF(self.right + 18, y + 4), f"{music.note_name(c.notes[v]):<4}{VOICE_NAMES[v]}")

    def _paint_glow(self, p, stage, voices) -> None:
        """Wide strokes cost 20-30 ms at full size; at a quarter of the size they are cheap."""
        scale = 0.25
        size = (max(1, int(self.w * scale)), max(1, int(self.h * scale)))
        if self._glow is None or (self._glow.width(), self._glow.height()) != size:
            self._glow = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
        self._glow.fill(0)
        g = QPainter(self._glow)
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.scale(scale, scale)
        for v, bands in enumerate(voices):
            for points, level, _ in bands:
                for width, strength in ((5.0, 0.20), (2.6, 0.34)):
                    g.setPen(QPen(with_alpha(VOICE_COLORS[v], strength * level), VOICE_WIDTHS[v] * width,
                                  Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin))
                    g.drawPolyline(QPolygonF(points))
        g.end()
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(stage.rect(), self._glow)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _paint_moves(self, p, stage, now) -> None:
        p.setFont(font("mono", 12, 1.0))
        for t, _voice, delta, note in stage.moves:
            p.setPen(CREAM if delta else MUTED)
            p.drawText(QPointF(self.right - (now - t) * self.speed + 5, pitch_y(note, self.h) - 9),
                       f"{delta:+d}" if delta else "held")
        for t, before, after, root, would_move, label in stage.ghosts:
            # The jump the bass did not make: dotted, from where it was to where the root would be.
            x = self.right - (now - t) * self.speed
            start, end = pitch_y(before, self.h), pitch_y(root, self.h)
            p.setPen(QPen(with_alpha(CREAM, 0.75), 1.2, Qt.PenStyle.DotLine))
            p.drawPolyline(QPolygonF([QPointF(x, start), QPointF(x + 14, end), QPointF(x + 96, end)]))
            p.setPen(CREAM)
            moved = abs(after - before)
            p.drawText(QPointF(x + 102, end + 4),
                       f"{label} saves a leap: bass {f'moves {moved}' if moved else 'stays'}, not {would_move}")

    # ----- hands ----------------------------------------------------------
    def _paint_hands(self, p, stage, rect) -> None:
        c = stage.control
        height, width = stage.picture.shape[:2]

        def place(point) -> QPointF:
            return QPointF(rect.x() + point[0] / width * rect.width(), rect.y() + point[1] / height * rect.height())

        for side, points in c.hands.items():
            trail = list(stage.trails[side])
            for i in range(1, len(trail)):
                p.setPen(QPen(QColor(150, 184, 255, 20 * i), 1.4))
                for finger in range(5):
                    p.drawLine(place(trail[i - 1][finger]), place(trail[i][finger]))
            p.setPen(Qt.PenStyle.NoPen)
            for i, point in enumerate(points):
                tip = i > 0 and i % 4 == 0
                p.setBrush(CREAM if tip else QColor(134, 170, 255, 220))
                p.drawEllipse(place(point), 4.6 if tip else 2.6, 4.6 if tip else 2.6)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(CREAM)
            p.setFont(font("mono", 13, 2.0))
            role = "LEFT · CHORD" if side == "left" else "RIGHT · VOICES"
            if side == "left" and c.shape and c.mode == ctl.LIVE:
                names = {gestures.AMBIGUOUS: "?", gestures.FIST: "FIST"}
                role += "  " + (names.get(c.shape) or gestures.SHAPE_CHORD.get(c.shape, ""))
            at = place(points[0]) + QPointF(-50, 28)
            p.drawText(QPointF(max(16.0, at.x()), min(at.y(), self.h - 150)), role)   # never over the buttons
            if side == "left" and c.mode == ctl.LIVE:
                self._paint_tilt(p, place(points[0]), left_tilt(points))
        if "right" in c.hands and c.mode == ctl.LIVE:
            p.setFont(font("mono", 11))
            for level, line in enumerate(config.LAYER_LINES, start=2):
                y = rect.y() + line * rect.height()
                p.setPen(QPen(with_alpha(CREAM, 0.6 if c.layers >= level else 0.22), 1))
                p.drawLine(QPointF(self.w - 34, y), QPointF(self.w - 18, y))
                p.drawText(QPointF(self.w - 14, y + 4), str(level))

    def _paint_tilt(self, p, wrist, tilt) -> None:
        """A half dial beside the wrist. Either direction counts, so the threshold is marked on both sides."""
        if tilt is None:
            return
        radius, mark = 28.0, config.TILT_ENTER
        centre = QPointF(max(16.0 + radius, wrist.x() - 66), min(wrist.y(), self.h - 150))

        def at(degrees, length) -> QPointF:
            angle = math.radians(degrees)
            return centre + QPointF(math.sin(angle) * length, -math.cos(angle) * length)

        p.setPen(QPen(with_alpha(CREAM, 0.35), 1))
        p.drawArc(QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius), 0, 180 * 16)
        p.drawLine(centre, at(0, radius))
        p.setPen(QPen(CREAM, 2))
        for degrees in (-mark, mark):
            p.drawLine(at(degrees, radius - 5), at(degrees, radius + 5))
        p.setPen(QPen(CREAM if abs(tilt) >= mark else VOICE_COLORS[1], 2.5))
        p.drawLine(centre, at(max(-90.0, min(90.0, tilt)), radius - 4))
        p.setFont(font("mono", 10))
        p.drawText(at(mark, radius + 9), f"{mark:.0f}°")

    # ----- type -----------------------------------------------------------
    def _paint_header(self, p, stage, now) -> None:
        """Chord on the left, over the hand that plays it; the raised right hand keeps its corner clear."""
        c, unit = stage.control, self.unit
        right = self.w - 40
        p.setPen(CREAM)
        p.setFont(font("serif", int(38 * unit), 5 * unit))
        p.drawText(QPointF(right - p.fontMetrics().horizontalAdvance("POLYPHONY") + 5 * unit, 30 + 32 * unit),
                   "POLYPHONY")
        if c.mode == ctl.REPLAY:
            mode = "REPLAY B · EXACT" if c.version == "exact" else "REPLAY A · AS PLAYED"
        else:
            mode = "CAMERA" if c.input_mode == "camera" else "KEYBOARD"
        text = f"{mode}   VOICES {c.audible_layers}/4   LEVEL {int(c.intensity * 100)}"
        p.setFont(font("mono", 12, 1.5))
        p.setPen(MUTED)
        x, y = right - p.fontMetrics().horizontalAdvance(text), 30 + 32 * unit + 24
        p.drawText(QPointF(x, y), text)
        p.setPen(CREAM)
        if c.recorder.active:
            time_text = f"REC {c.recorder.elapsed(now):4.1f} / {config.MAX_RECORD:.0f}"
            x -= p.fontMetrics().horizontalAdvance(time_text) + 28
            p.drawText(QPointF(x, y), time_text)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(RED)
            p.drawEllipse(QPointF(x - 13, y - 4), 5, 5)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(CREAM)
        if c.chord:
            p.setFont(font("serif", int(168 * unit)))
            metrics = p.fontMetrics()
            baseline = 6 + (178 * unit - metrics.height()) / 2 + metrics.ascent()
            p.drawText(QPointF(38, baseline), c.chord)
            bass = music.chord_label(c.chord, c.notes).partition("/")[2]
            if bass:
                x = 38 + metrics.horizontalAdvance(c.chord) + 8 * unit
                p.setFont(font("serif", int(64 * unit)))
                p.drawText(QPointF(x, baseline), "/" + bass)
        p.setFont(font("mono", 16, 4.0))
        p.drawText(QPointF(42, 6 + 178 * unit + 14), status_word(c))
        if not stage.started:
            p.setFont(font("serif", int(92 * unit)))
            p.drawText(stage.rect().adjusted(0, 0, 0, -int(40 * unit)), Qt.AlignmentFlag.AlignCenter,
                       "Play four voices\nwith two hands.")

    def _paint_footer(self, p, stage) -> None:
        p.setFont(font("mono", 13))
        p.setPen(CREAM)
        for i, text in enumerate(stage.notices()):
            p.drawText(QPointF(41, self.h - 84 - 21 * i), text)
        rows = stage.measurements() if stage.show_stats else ()
        if rows:
            for i, row in enumerate(rows):
                p.drawText(QPointF(self.w - 560, self.h - 40 - 19 * (len(rows) - 1 - i)), row)
        elif stage.show_guide and stage.guide_alpha > 0.01:
            guide = CAMERA_GUIDE if stage.control.input_mode == "camera" else KEYBOARD_GUIDE
            p.setOpacity(stage.guide_alpha)
            for i, (title, text) in enumerate(guide):
                y = self.h - 40 - 22 * (len(guide) - 1 - i)
                p.setPen(MUTED)
                p.drawText(QPointF(self.w - 610, y), title)
                p.setPen(CREAM)
                p.drawText(QPointF(self.w - 500, y), text)
            p.setOpacity(1.0)

    def _paint_comparison(self, p, c) -> None:
        live, exact = c.arrangements["live"], c.arrangements["exact"]
        x, y = self.w - 40 - 584, 30 + 32 * self.unit + 62
        p.setFont(font("serif", 26))
        p.setPen(CREAM)
        equal = abs(live["cost"] - exact["cost"]) < 1e-9
        p.drawText(QPointF(x, y), "Equal: both methods found the same cost" if equal
                   else f"The exact search saves {live['cost'] - exact['cost']:g} of {live['cost']:g}")
        p.setFont(font("mono", 12))
        rows = [f"{'':15}{'COST':>6}{'SEMITONES':>11}{'BASS':>7}{'TENOR':>7}{'ALTO':>6}{'SOPR':>6}"
                f"{'BROKEN RULES':>15}{'SOFT':>6}"]
        for name, result in (("A  as played", live), ("B  exact", exact)):
            b, t, a, s = result["raw"]
            rows.append(f"{name:15}{result['cost']:6.1f}{result['raw_total']:11d}{b:7d}{t:7d}{a:6d}{s:6d}"
                        f"{len(result['hard']):15d}{len(result['soft']):6d}")
        rows.append(f"{live['changes']} chord changes. Dynamic programming, not machine learning.")
        for i, row in enumerate(rows):
            p.setPen(CREAM if i in (1, 2) else MUTED)
            p.drawText(QPointF(x, y + 22 + 18 * i), row)
