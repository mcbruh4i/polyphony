import itertools
import random

import numpy as np
import pytest

from polyphony import music, validator

CHORDS = list(music.CHORDS)


def random_phrase(rng, length):
    phrase = [rng.choice(CHORDS)]
    while len(phrase) < length:
        phrase.append(rng.choice([c for c in CHORDS if c != phrase[-1]]))
    return phrase


@pytest.mark.parametrize("chord", CHORDS)
def test_every_generated_voicing_passes_the_validator(chord):
    voicings = music.voicings(chord)
    assert len(voicings)
    for notes in voicings:
        assert validator.check_voicing(chord, [int(n) for n in notes])[0] == []


@pytest.mark.parametrize("a,b", list(itertools.permutations(CHORDS, 2)))
def test_every_state_has_a_legal_move_to_every_chord(a, b):
    matrix = music.transition_matrix(a, b)
    assert np.isfinite(matrix).any(axis=1).all()


def test_allowed_transitions_agree_with_the_validator():
    rng = random.Random(0)
    for _ in range(4000):
        a, b = rng.sample(CHORDS, 2)
        V, W = music.voicings(a), music.voicings(b)
        i, j = rng.randrange(len(V)), rng.randrange(len(W))
        previous, current = [int(n) for n in V[i]], [int(n) for n in W[j]]
        allowed = bool(np.isfinite(music.transition_matrix(a, b)[i, j]))
        assert allowed == (validator.check_transition(previous, current)[0] == [])


@pytest.mark.parametrize("chord,notes,expected", [
    ("C", [36, 55, 64, 72], "range"),
    ("C", [48, 64, 55, 72], "crossing"),
    ("C", [48, 55, 65, 72], "membership"),
    ("C", [48, 55, 67, 72], "incomplete"),
])
def test_validator_catches_broken_voicings(chord, notes, expected):
    assert any(expected in message for message in validator.check_voicing(chord, notes)[0])


def test_validator_catches_broken_motion():
    fifths = validator.check_transition([48, 55, 64, 72], [50, 57, 65, 74])[0]
    assert any("parallel fifths" in m for m in fifths) and any("parallel octaves" in m for m in fifths)
    assert any("leap" in m for m in validator.check_transition([48, 55, 64, 67], [48, 55, 64, 79])[0])


def test_exact_never_costs_more_than_live():
    rng = random.Random(2026)
    strictly_better = 0
    for _ in range(200):
        phrase = random_phrase(rng, rng.randint(2, 16))
        live, exact = music.solve_live(phrase), music.solve_exact(phrase)
        assert live[0] == exact[0]                     # same opening voicing
        a, b = music.weighted_cost(phrase, live), music.weighted_cost(phrase, exact)
        assert b <= a + 1e-9
        strictly_better += b < a - 1e-9
        for notes in (live, exact):
            assert validator.validate_phrase(phrase, notes)["hard"] == []
    assert strictly_better > 0


def test_exact_is_truly_optimal_by_brute_force():
    phrase = ["C", "F", "G"]
    start = music.start_index("C")
    best = min(music.transition_matrix("C", "F")[start, j] + music.transition_matrix("F", "G")[j, k]
               for j in range(len(music.voicings("F"))) for k in range(len(music.voicings("G"))))
    assert music.weighted_cost(phrase, music.solve_exact(phrase)) == pytest.approx(best)


def test_reproducible_difference_f_g_c():
    phrase = ["F", "G", "C"]
    live, exact = music.solve_live(phrase), music.solve_exact(phrase)
    assert music.weighted_cost(phrase, live) == pytest.approx(18.5)
    assert music.weighted_cost(phrase, exact) == pytest.approx(15.5)
    assert sum(music.raw_motion(live)) == 18 and sum(music.raw_motion(exact)) == 11


def test_avoided_leap_is_reported_only_for_a_real_inversion():
    live = music.solve_live(["C", "Am", "F", "G"])
    assert music.chord_label("F", live[2]) == "F/A"
    assert music.avoided_leap(live[1], "F", live[2]) == (53, 8)      # A2 stays instead of jumping to F3
    assert music.avoided_leap(live[0], "Am", live[1]) is None        # root position
    rng = random.Random(4)
    for _ in range(100):
        phrase = random_phrase(rng, 8)
        notes = music.solve_live(phrase)
        for i in range(1, 8):
            saved = music.avoided_leap(notes[i - 1], phrase[i], notes[i])
            if saved:
                assert notes[i][0] % 12 != music.CHORDS[phrase[i]][0]
                assert saved[1] - abs(notes[i][0] - notes[i - 1][0]) >= 3
