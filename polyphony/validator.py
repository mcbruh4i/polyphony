"""Independent referee for voicings.

It intentionally imports nothing from the generator and restates the musical rules,
so a bug in the generator's filters cannot hide itself.
Hard violations make a voicing invalid; soft penalties only make a move more expensive.
"""
from itertools import combinations

_TRIADS = {"C": {"C", "E", "G"}, "A": {"A", "C#", "E"}, "Am": {"A", "C", "E"},
           "Dm": {"D", "F", "A"}, "F": {"F", "A", "C"}, "G": {"G", "B", "D"}}
_PITCH = {"C": 0, "C#": 1, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_VOICES = ("bass", "tenor", "alto", "soprano")
_LIMITS = {"bass": (40, 60), "tenor": (48, 67), "alto": (55, 74), "soprano": (60, 81)}
_SPACING = (19, 12, 12)
_LEAP_LIMIT = 7


def check_voicing(chord, notes):
    hard, soft = [], []
    if len(notes) != 4:
        return [f"expected 4 notes, got {len(notes)}"], soft
    for voice, note in zip(_VOICES, notes):
        low, high = _LIMITS[voice]
        if not low <= note <= high:
            hard.append(f"range: {voice} {note} outside {low}-{high}")
    for i in range(3):
        gap = notes[i + 1] - notes[i]
        if gap <= 0:
            hard.append(f"crossing: {_VOICES[i + 1]} is not above {_VOICES[i]}")
        elif gap > _SPACING[i]:
            hard.append(f"spacing: {_VOICES[i]}-{_VOICES[i + 1]} is {gap} semitones")
    wanted = {_PITCH[name] for name in _TRIADS[chord]}
    sounding = [n % 12 for n in notes]
    for voice, pitch in zip(_VOICES, sounding):
        if pitch not in wanted:
            hard.append(f"membership: {voice} is not in {chord}")
    if not wanted <= set(sounding):
        hard.append(f"incomplete: {chord} is missing a chord tone")
    return hard, soft


def check_transition(previous, current):
    hard, soft = [], []
    moves = [b - a for a, b in zip(previous, current)]
    for low, high in combinations(range(4), 2):
        before = (previous[high] - previous[low]) % 12
        after = (current[high] - current[low]) % 12
        together = moves[low] * moves[high] > 0
        if together and before == after and before in (0, 7):
            kind = "octaves" if before == 0 else "fifths"
            soft.append(f"parallel {kind}: {_VOICES[low]}/{_VOICES[high]}")
    for voice, move in zip(_VOICES, moves):
        if abs(move) > _LEAP_LIMIT:
            soft.append(f"leap: {voice} moves {abs(move)} semitones")
    return hard, soft


def validate_phrase(chords, voicings):
    """One phrase with no silence inside. Returns hard violations and soft penalties separately."""
    report = {"hard": [], "soft": []}
    for step, (chord, notes) in enumerate(zip(chords, voicings)):
        hard, soft = check_voicing(chord, notes)
        if step:
            more_hard, more_soft = check_transition(voicings[step - 1], notes)
            hard, soft = hard + more_hard, soft + more_soft
        report["hard"] += [f"step {step} ({chord}): {m}" for m in hard]
        report["soft"] += [f"step {step} ({chord}): {m}" for m in soft]
    return report
