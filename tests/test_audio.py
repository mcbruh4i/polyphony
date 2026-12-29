"""The real-time callback, driven directly with a fake device clock."""
import time
from types import SimpleNamespace

import numpy as np

from polyphony import audio
from polyphony.synth import Synth

RATE, FRAMES = 48000, 480
OK = SimpleNamespace(output_underflow=False)


def press(block, layers=4):
    block[audio.SEQ] += 1
    block[audio.NOTES] = (48, 55, 64, 72)
    block[audio.LAYERS], block[audio.INTENSITY], block[audio.RELEASE] = layers, 1.0, 0.15
    block[audio.BEAT] += 1
    block[audio.SEQ] += 1


def run(callback, seconds, block=None):
    """Returns the peak of the last block; with `block`, the UI keeps its heartbeat going."""
    out = np.zeros((FRAMES, 2), np.float32)
    for _ in range(int(seconds * RATE / FRAMES)):
        if block is not None:
            press(block)
        callback(out, FRAMES, None, OK)
    return float(np.abs(out).max())


def test_sound_plays_while_the_ui_is_alive_and_stops_when_it_freezes():
    block = np.zeros(audio.SIZE)
    callback = audio.Callback(Synth(RATE), block)
    assert run(callback, 3.0, block) > 0.05
    assert run(callback, audio.HEARTBEAT_TIMEOUT + 0.5) == 0.0


def test_freeze_in_the_middle_of_a_write_still_goes_silent():
    block = np.zeros(audio.SIZE)
    callback = audio.Callback(Synth(RATE), block)
    run(callback, 1.0, block)
    block[audio.SEQ] += 1                      # the UI died with a half-written command
    assert run(callback, audio.HEARTBEAT_TIMEOUT + 0.5) == 0.0


def test_torn_write_keeps_the_previous_settings():
    block = np.zeros(audio.SIZE)
    callback = audio.Callback(Synth(RATE), block)
    run(callback, 1.0, block)
    block[audio.SEQ] += 1
    block[audio.NOTES] = (43, 59, 62, 71)
    run(callback, 0.05)
    assert callback.synth._wanted == [48, 55, 64, 72]


def test_a_driver_that_never_answers_is_reported():
    engine = audio.AudioEngine.__new__(audio.AudioEngine)          # no child process
    engine.block = np.zeros(audio.SIZE)                            # state stays STARTING
    engine._process = SimpleNamespace(is_alive=lambda: True)
    engine._last_error, engine._started_at = "", time.monotonic()
    assert engine.error == ""
    engine._started_at -= audio.START_TIMEOUT + 1
    assert "does not answer" in engine.error
