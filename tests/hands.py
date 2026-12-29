"""Synthetic 21-point hands (pixels, mirrored-frame convention) for gestures we have no photo of."""
import math

import numpy as np


def make_hand(fingers=(1, 0, 0, 0), thumb=False, tilt=0.0, lean=0.0, center=(320.0, 360.0), side="left", size=90.0):
    """fingers: index..pinky extended flags. lean rotates the whole hand, in degrees."""
    mirror = 1.0 if side == "left" else -1.0       # left hand: index on the right half of the palm
    points = np.zeros((21, 2))
    points[0] = (0, 0)
    bases = ((0.28, -0.95), (0.05, -1.0), (-0.17, -0.95), (-0.37, -0.85))
    for finger, (bx, by) in enumerate(bases):
        base = 5 + 4 * finger
        mcp = np.array((bx, by))
        points[base] = mcp
        direction = mcp / np.linalg.norm(mcp)
        if fingers[finger]:
            angle = math.radians(tilt)
            rotation = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
            direction = rotation @ np.array((0.0, -1.0))
            for joint, length in enumerate((0.42, 0.70, 0.95), start=1):
                points[base + joint] = mcp + direction * length
        else:
            points[base + 1] = mcp + direction * 0.35
            points[base + 2] = mcp + direction * 0.15 + (0, 0.20)
            points[base + 3] = mcp + (0, 0.35)
    points[1], points[2] = (0.30, -0.25), (0.45, -0.50)
    if thumb:
        points[3], points[4] = (0.68, -0.68), (0.90, -0.85)
    else:
        points[3], points[4] = (0.30, -0.70), (0.08, -0.72)
    points *= size
    points[:, 0] *= mirror
    if lean:
        angle = math.radians(lean)
        rotation = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
        points = points @ rotation.T
    return (points + np.array(center)).astype(np.float32)


POSES = {
    "C": dict(fingers=(1, 0, 0, 0)), "A": dict(fingers=(1, 1, 0, 0)),
    "Am": dict(fingers=(1, 1, 0, 0), lean=40), "Dm": dict(fingers=(1, 1, 1, 0)),
    "F": dict(fingers=(1, 1, 1, 1)), "G": dict(fingers=(1, 1, 1, 1), thumb=True),
    "fist": dict(fingers=(0, 0, 0, 0)),
}


def detection(name=None, side="left", center=(200.0, 360.0), **overrides):
    """A tracker input tuple. MediaPipe reports the opposite label on a mirrored frame."""
    options = {**POSES.get(name, {}), **overrides}
    label = "Right" if side == "left" else "Left"
    return (label, 0.97, make_hand(side=side, center=center, **options))
