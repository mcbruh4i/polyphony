"""Landmarks (pixel coordinates of the mirrored frame) to stable musical intentions."""
import math

import numpy as np

from . import config

FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
AMBIGUOUS, FIST = "ambiguous", "fist"
SHAPE_CHORD = {"1": "C", "2": "A", "2t": "Am", "3": "Dm", "4": "F", "5": "G"}


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    norm = float(np.linalg.norm(u) * np.linalg.norm(v))
    if norm < 1e-6:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / norm))))


def _ramp(value, bounds) -> float:
    return max(0.0, min(1.0, (value - bounds[0]) / (bounds[1] - bounds[0])))


def _from_vertical(vector) -> float:
    return math.degrees(math.atan2(float(vector[0]), -float(vector[1])))


def palm_size(points: np.ndarray) -> float:
    """Hand scale in pixels; the larger of palm length and width survives a turned hand."""
    length = float(np.linalg.norm(points[9] - points[0]))
    return max(length, 1.05 * float(np.linalg.norm(points[5] - points[17])), 1.0)


def features(points: np.ndarray) -> dict:
    """points: (21, 2) in pixels. Pixels, not normalised units, so angles are undistorted."""
    wrist = points[0]
    width = float(np.linalg.norm(points[5] - points[17]))
    size = palm_size(points)
    openness = []
    for mcp, pip, dip, tip in FINGERS:
        straight = _ramp(_angle(points[mcp], points[pip], points[dip]), config.PIP_ANGLE_RANGE)
        reach = np.linalg.norm(points[tip] - wrist) / max(np.linalg.norm(points[pip] - wrist), 1.0)
        openness.append(0.5 * straight + 0.5 * _ramp(float(reach), config.REACH_RANGE))
    # Thumb: how far the tip reaches past the index knuckle along the palm's own axis.
    lateral_axis = (points[5] - points[17]) / max(width, 1.0)
    thumb = float((points[4] - points[5]) @ lateral_axis) / size
    # Spec tilt: wrist to the base of the middle finger, against the image vertical.
    tilt = _from_vertical(points[9] - wrist)
    return {"open": openness, "thumb": thumb, "tilt": tilt, "roll": tilt, "size": size}


class ShapeReader:
    """Per-hand hysteresis: separate thresholds to enter and leave every decision."""

    def __init__(self):
        self._tilted = False
        self._thumb_out = None

    def reset(self) -> None:
        self.__init__()

    def read(self, points: np.ndarray) -> str:
        f = features(points)
        if abs(f["roll"]) > config.MAX_ROLL:
            return AMBIGUOUS
        states = []
        for value in f["open"]:
            if config.FINGER_CLOSED < value < config.FINGER_OPEN:
                return AMBIGUOUS
            states.append(value >= config.FINGER_OPEN)
        pattern = tuple(states)
        if pattern == (False, False, False, False):
            self._tilted = False
            return FIST
        if pattern == (True, False, False, False):
            return "1"
        if pattern == (True, True, False, False):
            limit = config.TILT_EXIT if self._tilted else config.TILT_ENTER
            self._tilted = abs(f["tilt"]) >= limit
            return "2t" if self._tilted else "2"
        if pattern == (True, True, True, False):
            return "3"
        if pattern == (True, True, True, True):
            if f["thumb"] >= config.THUMB_OUT:
                self._thumb_out = True
            elif f["thumb"] <= config.THUMB_IN:
                self._thumb_out = False
            if self._thumb_out is None:
                return AMBIGUOUS
            return "5" if self._thumb_out else "4"
        return AMBIGUOUS


def right_fist(points: np.ndarray) -> bool:
    """Stricter than the left-hand fist: every finger must be clearly closed."""
    return max(features(points)["open"]) <= config.RIGHT_FIST


class Debouncer:
    """Accept a new value only after it has been seen continuously for `hold` seconds."""

    def __init__(self):
        self.value = None
        self._candidate = None
        self._since = 0.0

    def reset(self, value=None) -> None:
        self.value, self._candidate = value, None

    def interrupt(self) -> None:
        self._candidate = None

    def update(self, now: float, seen: str, hold: float) -> bool:
        if seen == self.value:
            self._candidate = None
            return False
        if seen != self._candidate:
            self._candidate, self._since = seen, now
        if now - self._since >= hold - 1e-9:
            self.value, self._candidate = seen, None
            return True
        return False


class HandTracker:
    """Keeps the two roles stable using handedness and wrist continuity, never array order."""

    def __init__(self):
        self.swap = False
        self.reset()

    def reset(self) -> None:
        self._last = {"left": None, "right": None}    # (time, smoothed points)
        self._disagree_since = None

    def _user_side(self, label: str) -> str:
        # MediaPipe names the hand as seen in an unmirrored image; we feed it a mirrored one.
        side = "left" if label == "Right" else "right"
        if self.swap:
            side = "right" if side == "left" else "left"
        return side

    def _cost(self, side, hand, now, width) -> float:
        label, score, points = hand
        cost = 0.25 * score if self._user_side(label) != side else 0.0
        last = self._last[side]
        if last is None or now - last[0] > config.TRACK_MEMORY:
            return cost + 0.35                        # dearer than one bad label on a tracked hand
        return cost + float(np.linalg.norm(points[0] - last[1][0])) / width

    def update(self, now: float, hands, width: int) -> dict:
        """hands: [(label, score, points)] -> {"left": points, "right": points} for visible roles."""
        hands = hands[:2]
        options = []
        if len(hands) == 1:
            options = [{"left": hands[0]}, {"right": hands[0]}]
        elif len(hands) == 2:
            options = [{"left": hands[0], "right": hands[1]}, {"left": hands[1], "right": hands[0]}]
        if not options:
            return {}
        best = min(options, key=lambda o: sum(self._cost(s, h, now, width) for s, h in o.items()))
        # Continuity wins for a few frames, but labels that keep contradicting every role win in the end.
        if all(self._user_side(hand[0]) != side for side, hand in best.items()):
            self._disagree_since = now if self._disagree_since is None else self._disagree_since
            if now - self._disagree_since >= config.ROLE_DISAGREE:
                self.reset()
                return self.update(now, hands, width)
        else:
            self._disagree_since = None
        result = {}
        for side, (_, _, points) in best.items():
            last = self._last[side]
            if last is not None and now - last[0] <= config.TRACK_MEMORY:
                alpha = 1.0 - math.exp(-max(now - last[0], 0.0) / config.SMOOTH_TAU)
                points = last[1] + alpha * (points - last[1])
            self._last[side] = (now, points)
            result[side] = points
        return result


def palm_center(points: np.ndarray) -> np.ndarray:
    return points[[0, 5, 9, 13, 17]].mean(axis=0)


def layers_for_height(y: float, current: int) -> int:
    """y: palm height as a fraction of the frame (0 top). Hysteresis on every line."""
    level = max(1, min(4, current))
    while level < 4 and y < config.LAYER_LINES[level - 1] - config.LAYER_HYSTERESIS:
        level += 1
    while level > 1 and y > config.LAYER_LINES[level - 2] + config.LAYER_HYSTERESIS:
        level -= 1
    return level


def intensity_for_hands(left: np.ndarray, right: np.ndarray, width: int) -> float:
    """Spread in palm lengths, so the same arm movement sounds the same near and far."""
    size = (palm_size(left) + palm_size(right)) / 2
    low, high = config.SPREAD_RANGE
    high = max(low + 0.5, min(high, config.SPREAD_REACH * width / size))
    across = abs(float(palm_center(left)[0] - palm_center(right)[0]))
    return _ramp(across / size, (low, high))
