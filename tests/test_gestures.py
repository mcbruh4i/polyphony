import json
from pathlib import Path

import numpy as np
import pytest

from polyphony import config, gestures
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


def test_two_upright_fingers_are_a_major():
    assert gestures.SHAPE_CHORD[gestures.ShapeReader().read(make_hand(**POSES["A"]))] == "A"


def test_tilt_jitter_does_not_flap():
    control, now = Controller(), 10.0
    now, changes = feed(control, now, [detection("A")], 0.4)
    rng = np.random.default_rng(1)
    for _ in range(90):                              # jitter straddling the 25 degree entry line
        control.on_hands(now, [detection("A", lean=25 + rng.uniform(-6, 6))], 640, 480)
        changes += [control.chord] if control.chord != changes[-1] else []
        now += FRAME
    assert changes in (["A"], ["A", "Am"])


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
    now, changes = feed(control, now, [detection(fingers=(1, 0, 1, 0))], 0.2)
    assert changes == [] and control.shape == gestures.AMBIGUOUS
    now, changes = feed(control, now, [detection(fingers=(1, 0, 1, 0))], 0.2)
    assert changes == [None]
    now, _ = feed(control, now, [detection("C")], 0.2)
    now, changes = feed(control, now, [], 0.2)
    assert changes == []
    now, changes = feed(control, now, [], 0.2)
    assert changes == [None]
    now, _ = feed(control, now, [detection("C")], 0.4)
    _, changes = feed(control, now, [detection("fist")], 0.2)
    assert changes == [None]


def test_frame_stall_releases():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("G")], 0.4)
    control.tick(now + 0.31)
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


@pytest.mark.parametrize("misread_frames", [1, 2, 3])
def test_stop_survives_misread_frames(misread_frames):
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C")], 0.5)
    control.stop(now)
    now, _ = feed(control, now, [detection("C")], 0.3)
    now, _ = feed(control, now, [detection("A")], misread_frames * FRAME)
    _, changes = feed(control, now, [detection("C")], 1.0)
    assert changes == []


@pytest.mark.parametrize("at_stop,afterwards", [
    (detection(fingers=(1, 0, 1, 0)), detection("C")),          # unreadable frame, pose still held
    (detection("A"), detection("A")),                           # half way into the next chord
])
def test_stop_at_an_awkward_moment_stays_silent(at_stop, afterwards):
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C")], 0.5)
    now, _ = feed(control, now, [at_stop], 2 * FRAME)
    control.stop(now)
    _, changes = feed(control, now, [afterwards], 1.5)
    assert changes == []


def test_after_stop_a_fist_or_a_lowered_hand_rearms_the_same_pose():
    for pause in ([detection("fist")], []):
        control = Controller()
        now, _ = feed(control, 10.0, [detection("C")], 0.5)
        control.stop(now)
        now, _ = feed(control, now, pause, 0.8)
        _, changes = feed(control, now, [detection("C")], 0.4)
        assert changes == ["C"]


def swapped(hand):
    return ({"Left": "Right", "Right": "Left"}[hand[0]], *hand[1:])


def test_wrong_labels_at_first_sight_are_corrected():
    left, right = detection("C", "left", (150, 360)), detection("G", "right", (500, 250))
    control, now = Controller(), 10.0
    for _ in range(3):
        control.on_hands(now, [swapped(left), swapped(right)], 640, 480)
        now += FRAME
    feed(control, now, [left, right], 1.0)
    assert control.hands["left"][0, 0] < 320 < control.hands["right"][0, 0]


def test_one_bad_label_on_a_lone_hand_changes_nothing():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C", center=(200, 150))], 0.5)
    control.on_hands(now, [swapped(detection("C", center=(200, 150)))], 640, 480)
    assert list(control.hands) == ["left"] and control.layers == 4


@pytest.mark.parametrize("angle", [35, 50, 65, 75])
def test_am_works_when_the_whole_hand_leans(angle):
    leaning = make_hand(fingers=(1, 1, 0, 0), lean=angle)
    assert gestures.ShapeReader().read(leaning) == "2t"
    assert gestures.ShapeReader().read(make_hand(fingers=(1, 1, 0, 0), lean=-angle)) == "2t"


def test_same_arm_movement_sounds_the_same_near_and_far():
    results = []
    for palm in (140, 90, 54):                          # pixels: roughly 0.45, 0.6 and 1.0 m away
        for spread in (2.0, 5.5):
            half = spread * palm / 2
            control = Controller()
            feed(control, 10.0, [detection("C", center=(320 - half, 300), size=palm),
                                 detection("G", "right", (320 + half, 300), size=palm)], 0.8)
            results.append(control.intensity)
    assert max(results[0::2]) < 0.2 and min(results[1::2]) > 0.95


def test_left_hand_alone_plays_all_four_voices_at_medium_level():
    control = Controller()
    feed(control, 10.0, [detection("C")], 0.5)
    assert control.chord == "C" and control.layers == 4 and control.intensity == config.LEFT_ONLY_INTENSITY


def test_losing_the_right_hand_keeps_the_last_level():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C"), detection("G", "right", (520, 300))], 0.6)
    level, layers = control.intensity, control.layers
    now, _ = feed(control, now, [detection("C")], 0.4)
    assert control.layers == layers and abs(control.intensity - level) < 0.05


def test_a_right_hand_fist_silences_and_a_relaxed_right_hand_does_not():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C"), detection("G", "right", (480, 300))], 0.5)
    assert control.chord == "C"
    now, changes = feed(control, now, [detection("C"), detection("fist", "right", (480, 300))], 0.2)
    assert changes == [None] and control.release == 0.04
    now, _ = feed(control, now, [detection("C"), detection("G", "right", (480, 300))], 0.3)
    assert control.chord is None                               # the held left pose does not restart by itself
    now, _ = feed(control, now, [detection("fist"), detection("G", "right", (480, 300))], 0.2)
    _, changes = feed(control, now, [detection("F"), detection("G", "right", (480, 300))], 0.4)
    assert changes == ["F"]


def test_the_next_visitor_starts_from_one_voice():
    control = Controller()
    now, _ = feed(control, 10.0, [detection("C"), detection("G", "right", (480, 120))], 0.6)
    assert control.layers == 4 and not control.idle
    now, _ = feed(control, now, [], 7.0)
    assert control.layers == 1 and control.idle
