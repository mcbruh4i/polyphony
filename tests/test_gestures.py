import json
from pathlib import Path

import numpy as np
import pytest

from polyphony import gestures
from polyphony.controller import Controller

from .hands import POSES, detection, make_hand

REAL = json.loads((Path(__file__).parent / "real_hands.json").read_text())["hands"]
FRAME = 1 / 30


def feed(control, start, hands, seconds):
    """Run frames at 30 fps; returns the end time and the chord changes seen."""
    changes, now = [], start
    for _ in range(round(seconds / FRAME)):
        before = control.chord
        control.on_hands(now, hands, 640, 480)
        control.tick(now)
        if control.chord != before:
            changes.append(control.chord)
        now += FRAME
    return now, changes


@pytest.mark.parametrize("name", [n for n in POSES if n != "fist"])
def test_synthetic_pose_reads_as_its_chord(name):
    for side in ("left", "right"):
        shape = gestures.ShapeReader().read(make_hand(side=side, **POSES[name]))
        assert gestures.SHAPE_CHORD[shape] == name


@pytest.mark.parametrize("image,expected", [("pointing_up", "1"), ("victory", "2"), ("fist", gestures.FIST)])
def test_real_landmarks(image, expected):
    assert gestures.ShapeReader().read(np.array(REAL[image]["points"], np.float32)) == expected


def test_required_sequence_c_am_f_g():
    control, now, seen = Controller(), 10.0, []
    for name in ("C", "Am", "F", "G"):
        now, changes = feed(control, now, [detection(name)], 0.5)
        seen += changes
    assert seen == ["C", "Am", "F", "G"]


def test_tilt_jitter_does_not_flap():
    control, now = Controller(), 10.0
    now, changes = feed(control, now, [detection("Dm")], 0.4)
    rng = np.random.default_rng(1)
    for _ in range(90):                              # jitter straddling the 30 degree entry line
        control.on_hands(now, [detection("Dm", tilt=30 + rng.uniform(-6, 6))], 640, 480)
        changes += [control.chord] if control.chord != changes[-1] else []
        now += FRAME
    assert changes in (["Dm"], ["Dm", "Am"])


def test_held_pose_changes_chord_exactly_once():
    control = Controller()
    _, changes = feed(control, 10.0, [detection("F")], 2.0)
    assert changes == ["F"]


def test_chord_waits_for_about_120_ms():
    control = Controller()
    now, changes = feed(control, 10.0, [detection("C")], 0.09)
    assert changes == []
    _, changes = feed(control, now, [detection("C")], 0.09)
    assert changes == ["C"]


def test_ambiguous_holds_absent_releases_after_grace_fist_cuts():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C")], 0.4)
    now, changes = feed(control, now, [detection(fingers=(1, 0, 1, 0))], 1.0)
    assert changes == [] and control.shape == gestures.AMBIGUOUS
    now, changes = feed(control, now, [], 0.3)
    assert changes == []
    now, changes = feed(control, now, [], 0.3)
    assert changes == [None]
    now, _ = feed(control, now, [detection("C")], 0.4)
    _, changes = feed(control, now, [detection("fist")], 0.2)
    assert changes == [None]


def test_frame_stall_releases():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("G")], 0.4)
    control.tick(now + 0.6)
    assert control.chord is None


def test_stop_does_not_retrigger_the_held_pose():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C")], 0.4)
    control.stop(now)
    now, changes = feed(control, now, [detection("C")], 1.0)
    assert changes == []
    _, changes = feed(control, now, [detection("F")], 0.4)
    assert changes == ["F"]


def test_roles_follow_wrists_not_array_order():
    tracker = gestures.HandTracker()
    left = detection("C", "left", (180, 360))
    right = detection("fist", "right", (480, 200))
    tracker.update(0.0, [left, right], 640)
    result = tracker.update(0.033, [right, left], 640)
    assert result["left"][0, 0] < result["right"][0, 0]
    flipped = ("Left", 0.55, left[2])                 # one bad handedness frame must not swap roles
    result = tracker.update(0.066, [flipped, right], 640)
    assert result["left"][0, 0] < result["right"][0, 0]


def test_swap_hands():
    tracker = gestures.HandTracker()
    tracker.swap = True
    assert list(tracker.update(0.0, [detection("C", "left")], 640)) == ["right"]


def test_right_hand_height_adds_voices_one_by_one():
    control, now, levels = Controller(), 10.0, []
    for y in np.linspace(470, 150, 90):
        control.on_hands(now, [detection("C"), detection("G", "right", (480, float(y)))], 640, 480)
        if not levels or levels[-1] != control.layers:
            levels.append(control.layers)
        now += FRAME
    assert levels == [1, 2, 3, 4]


def test_distance_controls_intensity():
    control = Controller()
    feed(control, 10.0, [detection("C"), detection("G", "right", (330, 300))], 0.6)
    near = control.intensity
    control.tracker.reset()
    feed(control, 20.0, [detection("C", center=(60, 360)), detection("G", "right", (600, 300))], 0.6)
    assert control.intensity > near + 0.5
