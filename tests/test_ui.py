"""Drives the real window off screen, without camera or sound card."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent
from PySide6.QtWidgets import QApplication

from polyphony import recording, ui
from polyphony.controller import Controller

from .hands import detection
from .test_recording import keyboard_take

Key, NoMods, Shift = Qt.Key, Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage(app, tmp_path, monkeypatch):
    path = tmp_path / "last.json"
    monkeypatch.setattr(recording.save, "__defaults__", (path,))
    monkeypatch.setattr(recording.load, "__defaults__", (path,))
    window = ui.Stage(Controller("keyboard"), None, lambda: None)
    window._control_timer.stop()
    window._paint_timer.stop()
    window.resize(1280, 720)
    window.show()
    yield window
    window.close()


def press(stage, key, scan=0, vk=0, mods=NoMods, text="", release=False):
    kind = QEvent.Type.KeyRelease if release else QEvent.Type.KeyPress
    event = QKeyEvent(kind, key, mods, scan, vk, 0, text)
    (stage.keyReleaseEvent if release else stage.keyPressEvent)(event)


def test_every_stage_state_paints_without_errors(stage):
    def draw():
        stage.step()
        assert not stage.grab().isNull()
    draw()                                                       # opening screen
    press(stage, Key.Key_4, scan=13)
    for _ in range(3):
        press(stage, Key.Key_Up)
    draw()
    press(stage, Key.Key_5, scan=14)
    draw()
    stage.record()
    draw()
    stage.stop()
    stage.control.take = keyboard_take(["C", "Am", "F", "G"])
    stage.optimize()
    draw()
    stage.ab()
    draw()
    press(stage, Key.Key_D)
    draw()
    stage.picture = np.zeros((480, 640, 3), np.uint8)
    stage.control.stop(0.0)
    stage.control.set_input_mode(0.0, "camera")
    stage.control.on_hands(1.0, [detection("C"), detection("G", "right", (480, 150))], 640, 480)
    for side in stage.trails:
        stage.trails[side].extend([stage.control.hands[side][[4, 8, 12, 16, 20]]] * 3)
    draw()


def test_an_inversion_that_avoids_a_leap_is_shown(stage):
    for key, scan, mods in ((Key.Key_1, 10, NoMods), (Key.Key_At, 11, Shift), (Key.Key_4, 13, NoMods)):
        press(stage, key, scan=scan, mods=mods)
        stage.step()
    assert stage.control.chord == "F"
    assert [(g[3], g[4], g[5]) for g in stage.ghosts] == [(53, 5, "F/C")]


def test_keys_work_with_a_persian_layout_on_windows(stage, monkeypatch):
    monkeypatch.setattr(ui, "sys", SimpleNamespace(platform="win32"))
    persian_two, persian_k = 0x06F2, 0x0646                      # what event.key() holds with that layout
    press(stage, persian_two, scan=3, vk=0x32, text="۲")
    assert stage.control.chord == "A"
    press(stage, persian_two, scan=3, vk=0x32, release=True)
    press(stage, persian_two, scan=3, vk=0x32, mods=Shift)
    assert stage.control.chord == "Am"
    press(stage, persian_k, scan=37, vk=0x4B, text="ن")
    assert stage.control.input_mode == "camera"


def test_losing_focus_releases_a_held_chord(stage, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(ui.time, "monotonic", lambda: clock[0])
    press(stage, Key.Key_1, scan=10)
    stage.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    clock[0] += 0.5
    stage.step()
    assert stage.control.chord is None


def test_k_on_the_opening_screen_never_opens_the_camera(stage):
    opened = []
    stage.make_vision = lambda: opened.append(1) or SimpleNamespace(close=lambda: None)
    stage.control.set_input_mode(0.0, "camera")
    press(stage, Key.Key_K, scan=37)
    assert stage.started and stage.control.input_mode == "keyboard" and not opened
    press(stage, Key.Key_K, scan=37)
    assert stage.control.input_mode == "camera" and len(opened) == 1


def test_a_processing_error_stops_the_sound(stage, monkeypatch):
    press(stage, Key.Key_1, scan=10)
    assert stage.control.chord == "C"
    monkeypatch.setattr(stage.control, "tick", lambda now: (_ for _ in ()).throw(RuntimeError("boom")))
    stage.step()
    assert stage.control.chord is None and "Processing error" in stage.control.message


def test_missing_sound_card_is_announced(stage):
    assert any("No sound output" in text for text in stage.notices())
