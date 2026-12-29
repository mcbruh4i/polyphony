import json

import pytest

from polyphony import music, recording
from polyphony.controller import Controller


def keyboard_take(chords, gap_after=()):
    control = Controller("keyboard")
    control.recorder.start(0.0, control.state())
    now, held = 0.1, None
    for i, chord in enumerate(chords):
        control.key_down(now, chord)
        if held and held != chord:
            control.key_up(now, held)
        held = chord
        control.step_layers(now + 0.05, 3)
        now += 1.0
        control.tick(now)
        if i in gap_after:
            control.key_up(now, chord)
            held = None
            now += 0.5
            control.tick(now)
    control.key_up(now, held) if held else None
    control.tick(now + 0.5)
    return control.recorder.stop(now + 0.6)


def test_save_load_roundtrip(tmp_path):
    take = keyboard_take(["C", "Am", "F", "G"])
    path = tmp_path / "take.json"
    recording.save(take, path)
    assert recording.load(path) == take


def test_optimizing_keeps_timing_silences_and_dynamics():
    take = keyboard_take(["C", "Dm", "A", "C", "Dm", "A"], gap_after=(2,))
    result = recording.compare(take)
    for version in ("live", "exact"):
        events = result[version]["take"]["events"]
        for before, after in zip(take["events"], events):
            assert {k: v for k, v in before.items() if k != "notes"} == \
                   {k: v for k, v in after.items() if k != "notes"}
        assert result[version]["hard"] == []
    assert result["live"]["take"]["events"] == take["events"]      # A is exactly what was played
    assert result["exact"]["cost"] < result["live"]["cost"]
    assert result["live"]["changes"] == 4                          # the silence splits two phrases


def test_silence_restarts_both_methods_from_the_same_voicing():
    take = keyboard_take(["F", "G", "C"], gap_after=(0,))
    result = recording.compare(take)
    phrases = recording.phrases(take["events"])
    for version in ("live", "exact"):
        first = result[version]["take"]["events"][phrases[1][0][1][0]]
        assert tuple(first["notes"]) == music.solve_live(["G"])[0]


def test_recording_stops_at_thirty_seconds():
    control = Controller("keyboard")
    control.recorder.start(0.0, control.state())
    assert control.recorder.update(29.9, control.state())
    assert not control.recorder.update(30.1, control.state())
    assert control.recorder.stop(31.0)["duration"] == 30.0


@pytest.mark.parametrize("damage", [
    {"version": 9}, {"duration": 99}, {"events": [{"t": 0, "chord": "C", "notes": [1, 2, 3, 4],
                                                   "layers": 4, "intensity": 0.5}]}])
def test_corrupt_files_are_rejected(tmp_path, damage):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 1, "duration": 1, "events": [], **damage}))
    with pytest.raises(ValueError):
        recording.load(path)


def test_replay_ignores_gestures_and_stop_wins(monkeypatch, tmp_path):
    from .hands import detection
    control = Controller("camera")
    control.take = keyboard_take(["C", "Am"])
    control.replay(100.0)
    for i in range(20):
        control.on_hands(100.2 + i / 30, [detection("G")], 640, 480)
        control.tick(100.2 + i / 30)
    assert control.chord == "C"
    control.stop(101.0)
    assert control.chord is None and control.mode == "live"


def test_keyboard_release_fades_and_has_no_hand_timeout():
    control = Controller("keyboard")
    control.key_down(0.0, "C")
    control.tick(60.0)
    assert control.chord == "C"
    control.key_up(60.0, "C")
    control.tick(60.05)
    assert control.chord == "C"
    control.tick(60.2)
    assert control.chord is None and control.audible_layers == 0


def test_an_empty_take_never_replaces_a_good_one(tmp_path, monkeypatch):
    path = tmp_path / "last.json"
    monkeypatch.setattr(recording.save, "__defaults__", (path,))
    control = Controller("keyboard")
    control.toggle_record(0.0)
    control.key_down(0.1, "C")
    control.tick(2.0)
    control.toggle_record(2.0)
    good = path.read_text()
    control.key_up(2.1, "C")
    control.tick(3.0)
    control.toggle_record(4.0)
    control.toggle_record(4.3)
    assert path.read_text() == good and control.take["events"][-1]["chord"] == "C"
    assert "kept" in control.message


def test_record_during_replay_starts_a_new_take_and_stop_clears_the_message():
    control = Controller("keyboard")
    control.take = keyboard_take(["C", "Am"])
    control.replay(100.0)
    control.stop(100.5)
    assert control.message == ""
    control.replay(101.0)
    control.toggle_record(101.5)
    assert control.recorder.active and control.mode == "live" and control.chord is None


def test_comparison_leaves_the_stage_when_someone_plays_again():
    control = Controller("keyboard")
    control.take = keyboard_take(["F", "G", "C"])
    control.optimize(0.0)
    assert control.comparing
    control.replay(1.0, "exact")
    assert control.comparing
    control.stop(2.0)
    control.key_down(3.0, "C")
    assert not control.comparing
