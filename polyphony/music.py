"""Four-part voicing: state space, cost, live (causal) solver and exact offline solver.

State = one valid (bass, tenor, alto, soprano) tuple of MIDI notes for a chord.
Live picks the cheapest next state; exact minimises the same cost over the whole phrase.
"""
from functools import lru_cache

import numpy as np

CHORDS = {"C": (0, 4, 7), "Dm": (2, 5, 9), "Em": (4, 7, 11),
          "F": (5, 9, 0), "G": (7, 11, 2), "Am": (9, 0, 4)}
NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

RANGES = ((43, 60), (50, 67), (55, 72), (62, 79))     # bass, tenor, alto, soprano
MAX_SPACING = (19, 12, 12)                            # tenor-bass, alto-tenor, soprano-alto
INVERSION_COST = (0.0, 1.5, 5.0)                      # root, first, second
DOUBLING_COST = (0.0, 1.5, 0.5)                       # doubled root, third, fifth
MOTION_WEIGHT = (0.5, 1.0, 1.0, 1.0)                  # the bass may leap more cheaply
FREE_LEAP, LEAP_COST = 4, 1.5
MAX_LEAP = (12, 9, 9, 9)
START_CENTRE = (48, 55, 64, 72)


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def chord_label(chord: str, notes) -> str:
    """Slash notation when the bass is not the root, so inversions are visible."""
    bass = notes[0] % 12
    return chord if bass == CHORDS[chord][0] else f"{chord}/{NOTE_NAMES[bass]}"


@lru_cache(maxsize=None)
def voicings(chord: str) -> np.ndarray:
    pcs = CHORDS[chord]
    def tones(low, high):
        return [n for n in range(low, high + 1) if n % 12 in pcs]
    found = []
    for bass in tones(*RANGES[0]):
        for tenor in tones(max(bass + 1, RANGES[1][0]), min(bass + MAX_SPACING[0], RANGES[1][1])):
            for alto in tones(max(tenor + 1, RANGES[2][0]), min(tenor + MAX_SPACING[1], RANGES[2][1])):
                for soprano in tones(max(alto + 1, RANGES[3][0]), min(alto + MAX_SPACING[2], RANGES[3][1])):
                    if {n % 12 for n in (bass, tenor, alto, soprano)} == set(pcs):
                        found.append((bass, tenor, alto, soprano))
    return np.array(found, dtype=np.int64)


@lru_cache(maxsize=None)
def static_cost(chord: str) -> np.ndarray:
    pcs = CHORDS[chord]
    costs = []
    for notes in voicings(chord):
        degrees = [pcs.index(int(n) % 12) for n in notes]
        doubled = max(range(3), key=degrees.count)
        costs.append(INVERSION_COST[degrees[0]] + DOUBLING_COST[doubled])
    return np.array(costs)


@lru_cache(maxsize=None)
def transition_matrix(a: str, b: str) -> np.ndarray:
    """cost[i, j] from voicing i of chord a to voicing j of chord b; inf = forbidden."""
    V, W = voicings(a), voicings(b)
    delta = W[None, :, :] - V[:, None, :]
    move = np.abs(delta)
    cost = (move * np.array(MOTION_WEIGHT)).sum(2) + LEAP_COST * np.maximum(move - FREE_LEAP, 0).sum(2)
    forbidden = (move > np.array(MAX_LEAP)).any(2)
    for low in range(4):
        for high in range(low + 1, 4):
            before = (V[:, high] - V[:, low]) % 12
            after = (W[:, high] - W[:, low]) % 12
            perfect = (before[:, None] == after[None, :]) & np.isin(before, (0, 7))[:, None]
            similar = np.sign(delta[:, :, low]) == np.sign(delta[:, :, high])
            forbidden |= perfect & similar & (delta[:, :, low] != 0) & (delta[:, :, high] != 0)
    cost = cost + static_cost(b)[None, :]
    cost[forbidden] = np.inf
    return cost


@lru_cache(maxsize=None)
def start_index(chord: str) -> int:
    """Shared opening rule: root position, closest to a comfortable register."""
    V = voicings(chord)
    score = static_cost(chord) + 0.25 * np.abs(V - np.array(START_CENTRE)).sum(1)
    score[V[:, 0] % 12 != CHORDS[chord][0]] = np.inf
    return int(np.argmin(score))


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
    best = int(np.argmin(row))
    if not np.isfinite(row[best]):
        return next_live(None, chord)
    return _as_tuple(voicings(chord)[best])


def avoided_leap(previous_notes, chord: str, notes):
    """When an inversion spares the bass a jump, returns (root note, semitones it would have moved)."""
    root = CHORDS[chord][0]
    if notes[0] % 12 == root:
        return None
    before = previous_notes[0]
    target = min((n for n in range(RANGES[0][0], RANGES[0][1] + 1) if n % 12 == root),
                 key=lambda n: abs(n - before))
    would_move, moved = abs(target - before), abs(notes[0] - before)
    return (target, would_move) if would_move - moved >= 3 else None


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
    total = 0.0
    for i in range(1, len(chords)):
        a, b = chords[i - 1], chords[i]
        if a != b:
            total += float(transition_matrix(a, b)[_index_of(a, notes[i - 1]), _index_of(b, notes[i])])
    return total


def raw_motion(notes) -> list:
    """Unweighted semitones travelled by each voice."""
    return [sum(abs(b[v] - a[v]) for a, b in zip(notes, notes[1:])) for v in range(4)]
