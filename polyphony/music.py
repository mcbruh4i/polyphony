"""Four-part voicing: state space, cost, live (causal) solver and exact offline solver.

State = one valid (bass, tenor, alto, soprano) tuple of MIDI notes for a chord.
Live picks the cheapest next state; exact minimises the same cost over the whole phrase.
"""
from functools import lru_cache
from itertools import combinations, product

import numpy as np

CHORDS = {"C": (0, 4, 7), "A": (9, 1, 4), "Am": (9, 0, 4),
          "Dm": (2, 5, 9), "F": (5, 9, 0), "G": (7, 11, 2)}     # root first
NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

RANGES = ((40, 60), (48, 67), (55, 74), (60, 81))     # bass, tenor, alto, soprano
MAX_SPACING = (19, 12, 12)                            # tenor-bass, alto-tenor, soprano-alto

# Cost = semitones moved by all voices, plus these penalties
LEAP_LIMIT = 7                                        # a voice moving further than this is a leap
LEAP_PENALTY = 8
PARALLEL_FIFTH_PENALTY = 6
PARALLEL_OCTAVE_PENALTY = 8


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def chord_label(chord: str, notes) -> str:
    """Slash notation when the bass is not the root, so inversions are visible."""
    bass = notes[0] % 12
    return chord if bass == CHORDS[chord][0] else f"{chord}/{NOTE_NAMES[bass]}"


@lru_cache(maxsize=None)
def voicings(chord: str) -> np.ndarray:
    """Every valid voicing, closest to the centres of the ranges first.

    The order is the tie-break: argmin returns the first of equally cheap states.
    """
    pcs = set(CHORDS[chord])
    tones = [[n for n in range(low, high + 1) if n % 12 in pcs] for low, high in RANGES]
    found = [v for v in product(*tones)
             if all(0 < up - down <= gap for down, up, gap in zip(v, v[1:], MAX_SPACING))
             and {n % 12 for n in v} == pcs]
    if not found:
        raise ValueError(f"chord {chord} has no valid four-part voicing in ranges {RANGES}")
    centres = [(low + high) / 2 for low, high in RANGES]
    found.sort(key=lambda v: sum(abs(n - c) for n, c in zip(v, centres)))
    return np.array(found, dtype=np.int64)


for _chord in CHORDS:
    voicings(_chord)        # fail at startup, not in the middle of a performance


@lru_cache(maxsize=None)
def transition_matrix(a: str, b: str) -> np.ndarray:
    """cost[i, j] of moving from voicing i of chord a to voicing j of chord b."""
    V, W = voicings(a), voicings(b)
    delta = W[None, :, :] - V[:, None, :]
    move = np.abs(delta)
    cost = move.sum(2) + LEAP_PENALTY * (move > LEAP_LIMIT).sum(2)
    for low, high in combinations(range(4), 2):
        before = (V[:, high] - V[:, low]) % 12
        after = (W[:, high] - W[:, low]) % 12
        together = delta[:, :, low] * delta[:, :, high] > 0
        for interval, penalty in ((7, PARALLEL_FIFTH_PENALTY), (0, PARALLEL_OCTAVE_PENALTY)):
            cost += penalty * (together & (before == interval)[:, None] & (after == interval)[None, :])
    return cost.astype(float)


def start_index(chord: str) -> int:
    """Shared opening rule: the voicing closest to the range centres, which sorts first."""
    return 0


def _index_of(chord: str, notes) -> int:
    return int(np.flatnonzero((voicings(chord) == np.array(notes)).all(1))[0])


def _as_tuple(row) -> tuple:
    return tuple(int(n) for n in row)


def next_live(previous, chord: str) -> tuple:
    """previous is (chord, notes) or None after silence. Sees only the past."""
    if previous is None:
        return _as_tuple(voicings(chord)[start_index(chord)])
    last_chord, last_notes = previous
    if last_chord == chord:
        return tuple(last_notes)
    row = transition_matrix(last_chord, chord)[_index_of(last_chord, last_notes)]
    return _as_tuple(voicings(chord)[np.argmin(row)])


def avoided_leap(previous_notes, chord: str, notes):
    """(root note, semitones it would have moved) when an inversion lets the bass stay put.

    Only when the nearest root was 5 or more semitones away and the bass moved at most 2.
    """
    root = CHORDS[chord][0]
    if notes[0] % 12 == root:
        return None
    before = previous_notes[0]
    low, high = RANGES[0]
    target = min((n for n in range(low, high + 1) if n % 12 == root), key=lambda n: abs(n - before))
    would_move = abs(target - before)
    if would_move >= 5 and abs(notes[0] - before) <= 2:
        return target, would_move
    return None


def solve_live(chords) -> list:
    result, previous = [], None
    for chord in chords:
        notes = next_live(previous, chord)
        result.append(notes)
        previous = (chord, notes)
    return result


def solve_exact(chords) -> list:
    """Viterbi over the voicing lattice, same start state and cost as solve_live."""
    if not chords:
        return []
    best = np.full(len(voicings(chords[0])), np.inf)
    best[start_index(chords[0])] = 0.0
    back = []
    for a, b in zip(chords, chords[1:]):
        step = transition_matrix(a, b) if a != b else np.where(np.eye(len(best), dtype=bool), 0.0, np.inf)
        total = best[:, None] + step
        choice = np.argmin(total, axis=0)
        back.append(choice)
        best = total[choice, np.arange(total.shape[1])]
    index = int(np.argmin(best))
    path = [index]
    for choice in reversed(back):
        index = int(choice[index])
        path.append(index)
    return [_as_tuple(voicings(c)[i]) for c, i in zip(chords, reversed(path))]


def weighted_cost(chords, notes) -> float:
    return float(sum(transition_matrix(a, b)[_index_of(a, x), _index_of(b, y)]
                     for a, b, x, y in zip(chords, chords[1:], notes, notes[1:])))


def raw_motion(notes) -> list:
    """Unweighted semitones travelled by each voice."""
    return [sum(abs(b[v] - a[v]) for a, b in zip(notes, notes[1:])) for v in range(4)]
