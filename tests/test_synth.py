import numpy as np
import pytest

from polyphony.synth import Synth

RATE, BLOCK = 48000, 256
C, G = (48, 55, 64, 72), (43, 59, 62, 71)


def play(synth, seconds):
    blocks = int(seconds * synth.sample_rate / BLOCK)
    out = np.zeros((blocks * BLOCK, 2), np.float32)
    for i in range(blocks):
        synth.render(out[i * BLOCK:(i + 1) * BLOCK])
    return out


def roughness(audio):
    """A click is a spike in the third difference."""
    return float(np.abs(np.diff(audio[:, 0], 3)).max())


def steady(notes):
    synth = Synth(RATE)
    synth.set(notes, 4, 1.0)
    play(synth, 0.6)
    return play(synth, 0.6)


def test_sound_is_bounded_and_audible():
    audio = steady(C)
    assert 0.1 < np.abs(audio).max() < 1.0


def test_release_reaches_numerical_silence():
    synth = Synth(RATE)
    synth.set(C, 4, 1.0)
    play(synth, 0.5)
    synth.set(None, 0, 1.0, release=0.15)
    tail = play(synth, 0.6)
    assert np.abs(tail[int(0.2 * RATE):]).max() == 0.0


def test_a_fist_fade_reaches_numerical_silence():
    synth = Synth(RATE)
    synth.set(C, 4, 1.0)
    play(synth, 0.5)
    synth.set(None, 0, 1.0, release=0.04)
    tail = play(synth, 0.2)
    assert np.abs(tail[int(0.08 * RATE):]).max() == 0.0


def test_no_click_on_change_even_mid_crossfade():
    synth = Synth(RATE)
    synth.set(C, 4, 1.0)
    head = play(synth, 0.6)
    synth.set((41, 57, 65, 72), 4, 1.0)
    first = play(synth, 0.02)
    synth.set(G, 4, 1.0)
    change = np.vstack([head[-2000:], first, play(synth, 0.4)])
    assert roughness(change) < 2.0 * max(roughness(steady(n)) for n in (C, G, (41, 57, 65, 72)))


def test_the_click_detector_detects_a_hard_cut():
    a, b = steady(C), steady(G)
    spliced = np.vstack([a[-3001:], b[1234:4000]])
    assert roughness(spliced) > 5 * max(roughness(a), roughness(b))


def test_held_voices_do_not_reattack():
    synth = Synth(RATE)
    synth.set(C, 4, 1.0)
    play(synth, 1.0)
    before = synth.envelope.copy()
    synth.set((45, 57, 64, 72), 4, 1.0)               # alto 64 and soprano 72 stay
    play(synth, 0.01)
    assert synth._fade[2] == 1.0 and synth._fade[3] == 1.0 and synth._fade[0] < 1.0
    np.testing.assert_array_equal(synth.envelope, before)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_any_block_size(rate):
    synth = Synth(rate)
    synth.set(C, 4, 1.0)
    for frames in (1, 17, 441, 4096, 10000):
        out = np.zeros((frames, 2), np.float32)
        synth.render(out)
        assert np.isfinite(out).all()
