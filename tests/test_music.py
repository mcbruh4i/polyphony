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


def centre_distance(notes):
    return sum(abs(n - (low + high) / 2) for n, (low, high) in zip(notes, music.RANGES))


def penalised_cost(previous, current):
    """Cost rebuilt from the referee's soft report instead of the generator's matrix."""
    soft = validator.check_transition(previous, current)[1]
    count = lambda word: sum(message.startswith(word) for message in soft)
    return (sum(abs(b - a) for a, b in zip(previous, current))
            + music.LEAP_PENALTY * count("leap")
            + music.PARALLEL_FIFTH_PENALTY * count("parallel fifths")
            + music.PARALLEL_OCTAVE_PENALTY * count("parallel octaves"))


def test_chord_set():
    assert set(CHORDS) == {"C", "A", "Am", "Dm", "F", "G"}


@pytest.mark.parametrize("chord", CHORDS)
def test_every_generated_voicing_passes_the_validator(chord):
    voicings = music.voicings(chord)
    assert len(voicings)
    for notes in voicings:
        assert validator.check_voicing(chord, [int(n) for n in notes])[0] == []


def test_the_generator_finds_every_voicing_the_validator_accepts():
    every = itertools.product(*(range(low, high + 1) for low, high in music.RANGES))
    accepted = {v for v in every if v[0] < v[1] < v[2] < v[3] and not validator.check_voicing("A", v)[0]}
    assert accepted == {tuple(map(int, v)) for v in music.voicings("A")}


def test_a_chord_without_voicings_raises_a_clear_error(monkeypatch):
    monkeypatch.setattr(music, "RANGES", ((40, 41),) * 4)
    with pytest.raises(ValueError, match="chord C has no valid"):
        music.voicings.__wrapped__("C")


@pytest.mark.parametrize("a,b", list(itertools.product(CHORDS, repeat=2)))
def test_every_chord_pair_has_a_finite_transition_from_every_voicing(a, b):
    assert np.isfinite(music.transition_matrix(a, b)).all()


def test_costs_agree_with_the_validator():
    rng = random.Random(0)
    for _ in range(4000):
        a, b = rng.sample(CHORDS, 2)
        V, W = music.voicings(a), music.voicings(b)
        i, j = rng.randrange(len(V)), rng.randrange(len(W))
        previous, current = [int(n) for n in V[i]], [int(n) for n in W[j]]
        assert music.transition_matrix(a, b)[i, j] == penalised_cost(previous, current)


@pytest.mark.parametrize("chord", CHORDS)
def test_opening_voicing_is_closest_to_the_range_centres(chord):
    opening = music.next_live(None, chord)
    assert opening == tuple(map(int, music.voicings(chord)[music.start_index(chord)]))
    assert centre_distance(opening) == min(centre_distance(v) for v in music.voicings(chord))
    assert music.solve_live([chord]) == music.solve_exact([chord]) == [opening]


def test_live_takes_the_cheapest_step_and_breaks_ties_towards_the_centres():
    ties = 0
    for a, b in itertools.permutations(CHORDS, 2):
        for previous in music.voicings(a):
            previous = tuple(map(int, previous))
            options = [tuple(map(int, v)) for v in music.voicings(b)]
            costs = [penalised_cost(previous, v) for v in options]
            cheapest = [v for v, cost in zip(options, costs) if cost == min(costs)]
            ties += len(cheapest) > 1
            chosen = music.next_live((a, previous), b)
            assert chosen == cheapest[0]
            assert centre_distance(chosen) == min(map(centre_distance, cheapest))
    assert ties


@pytest.mark.parametrize("chord,notes,expected", [
    ("C", [36, 55, 64, 72], "range"),
    ("C", [48, 55, 64, 84], "range"),
    ("C", [48, 64, 55, 72], "crossing"),
    ("C", [48, 55, 55, 72], "crossing"),
    ("C", [40, 60, 67, 72], "spacing"),
    ("C", [48, 55, 60, 76], "spacing"),
    ("C", [48, 55, 65, 72], "membership"),
    ("A", [45, 57, 64, 72], "membership"),
    ("C", [48, 55, 67, 72], "incomplete"),
    ("C", [48, 55, 64], "4 notes"),
])
def test_validator_catches_broken_voicings(chord, notes, expected):
    assert any(expected in message for message in validator.check_voicing(chord, notes)[0])


def test_parallels_and_leaps_are_soft_penalties():
    hard, soft = validator.check_transition([48, 55, 64, 72], [50, 57, 65, 74])
    assert hard == []
    assert any("parallel fifths" in m for m in soft) and any("parallel octaves" in m for m in soft)
    assert validator.check_transition([48, 55, 64, 67], [48, 55, 64, 74]) == ([], [])      # 7 is allowed
    assert validator.check_transition([48, 55, 64, 67], [48, 55, 64, 75]) == (
        [], ["leap: soprano moves 8 semitones"])
    report = validator.validate_phrase(["C", "Dm"], [(48, 55, 64, 72), (50, 57, 65, 74)])
    assert report["hard"] == [] and report["soft"]


def test_exact_never_costs_more_than_live():
    rng = random.Random(2026)
    strictly_better = 0
    for _ in range(200):
        phrase = random_phrase(rng, rng.randint(2, 16))
        live, exact = music.solve_live(phrase), music.solve_exact(phrase)
        assert live[0] == exact[0]                     # same opening voicing
        a, b = music.weighted_cost(phrase, live), music.weighted_cost(phrase, exact)
        assert b <= a
        strictly_better += b < a
        for notes in (live, exact):
            assert validator.validate_phrase(phrase, notes)["hard"] == []
    assert strictly_better > 0


def test_exact_is_truly_optimal_by_brute_force():
    phrase = ["C", "Dm", "A"]
    start = music.start_index("C")
    best = min(music.transition_matrix("C", "Dm")[start, j] + music.transition_matrix("Dm", "A")[j, k]
               for j in range(len(music.voicings("Dm"))) for k in range(len(music.voicings("A"))))
    assert music.weighted_cost(phrase, music.solve_exact(phrase)) == best


def test_reproducible_difference_c_am_f_g_twice():
    phrase = ["C", "Am", "F", "G"] * 2
    live, exact = music.solve_live(phrase), music.solve_exact(phrase)
    assert music.weighted_cost(phrase, live) == 34
    assert music.weighted_cost(phrase, exact) == 26
    assert music.raw_motion(live) == [10, 12, 9, 3]
    assert music.raw_motion(exact) == [6, 8, 9, 3]


def test_avoided_leap_is_reported_only_for_a_real_inversion():
    live = music.solve_live(["C", "Am", "F", "G"])
    assert music.chord_label("F", live[2]) == "F/C"
    assert music.avoided_leap(live[1], "F", live[2]) == (53, 5)    # C3 stays instead of jumping to F3
    assert music.avoided_leap(live[0], "Am", live[1]) is None      # nearest root is only 3 away
    assert music.avoided_leap((47,), "F", (45,)) == (41, 6)       # the bass moved exactly 2
    assert music.avoided_leap((48,), "F", (45,)) is None           # the bass moved 3
    assert music.avoided_leap((50,), "F", (48,)) is None           # nearest F is only 3 away
    assert music.avoided_leap((48,), "F", (53,)) is None           # root in the bass
