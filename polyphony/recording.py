"""Performance capture, JSON persistence, and re-arrangement that never touches timing."""
import json
import math
from pathlib import Path

from . import config, music, validator

VERSION = 1


class Recorder:
    def __init__(self):
        self.active = False
        self.events = []
        self._start = 0.0

    def start(self, now: float, state: dict) -> None:
        self.active, self.events, self._start = True, [], now
        self._append(0.0, state)

    def elapsed(self, now: float) -> float:
        return now - self._start

    def _append(self, t: float, state: dict) -> None:
        chord = state["chord"]
        self.events.append({
            "t": round(t, 4), "input": state["input"], "chord": chord,
            "notes": list(state["notes"]) if chord else None,
            "layers": int(state["layers"]) if chord else 0,
            "intensity": round(float(state["intensity"]), 3),
        })

    def update(self, now: float, state: dict) -> bool:
        """Store musical changes at once and intensity at most 10 times a second.

        Returns False once the 30 s limit ends the take.
        """
        if not self.active:
            return False
        t = now - self._start
        if t >= config.MAX_RECORD:
            return False
        last = self.events[-1]
        chord = state["chord"]
        notes = list(state["notes"]) if chord else None
        layers = int(state["layers"]) if chord else 0
        changed = (chord, notes, layers) != (last["chord"], last["notes"], last["layers"])
        moved = chord and abs(state["intensity"] - last["intensity"]) >= 0.02 and t - last["t"] >= 0.1
        if changed or moved:
            self._append(t, state)
        return True

    def stop(self, now: float):
        if not self.active:
            return None
        self.active = False
        duration = min(now - self._start, config.MAX_RECORD)
        return {"version": VERSION, "duration": round(duration, 4), "events": self.events}


def save(take: dict, path: Path = config.RECORDING_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(take, indent=1), encoding="utf-8")
    part.replace(path)


def load(path: Path = config.RECORDING_PATH) -> dict:
    take = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(take, dict) or take.get("version") != VERSION:
        raise ValueError("unsupported recording version")
    duration, events = take.get("duration"), take.get("events")
    if not isinstance(duration, (int, float)) or not 0 <= duration <= config.MAX_RECORD:
        raise ValueError("bad duration")
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    last = 0.0
    for event in events:
        chord, notes = event["chord"], event["notes"]
        if not math.isfinite(event["t"]) or event["t"] < last:
            raise ValueError("event times must be finite and ordered")
        last = event["t"]
        if chord is not None:
            if chord not in music.CHORDS or notes is None or validator.check_voicing(chord, notes)[0]:
                raise ValueError(f"invalid chord event at {last}s")
        if event["layers"] not in range(5) or not 0.0 <= event["intensity"] <= 1.0:
            raise ValueError(f"invalid control values at {last}s")
    return take


def phrases(events) -> list:
    """Split chord changes at every full silence. Each item is [(chord, [event indices])]."""
    result, current = [], []
    for i, event in enumerate(events):
        chord = event["chord"]
        if chord is None or event["layers"] == 0:
            if current:
                result.append(current)
                current = []
        elif current and current[-1][0] == chord:
            current[-1][1].append(i)
        else:
            current.append((chord, [i]))
    if current:
        result.append(current)
    return result


def arrange(take: dict, solver) -> dict:
    """Replace only the notes. Times, silences, layers and intensity stay identical."""
    events = [dict(e) for e in take["events"]]
    cost, raw, hard, soft, changes = 0.0, [0, 0, 0, 0], [], [], 0
    for phrase in phrases(events):
        chords = [chord for chord, _ in phrase]
        notes = solver(chords)
        for (_, indices), voicing in zip(phrase, notes):
            for i in indices:
                events[i]["notes"] = list(voicing)
        cost += music.weighted_cost(chords, notes)
        raw = [a + b for a, b in zip(raw, music.raw_motion(notes))]
        report = validator.validate_phrase(chords, notes)
        hard += report["hard"]
        soft += report["soft"]
        changes += len(chords) - 1
    return {"take": {**take, "events": events}, "cost": cost, "raw": raw,
            "raw_total": sum(raw), "hard": hard, "soft": soft, "changes": changes}


def compare(take: dict) -> dict:
    return {"live": arrange(take, music.solve_live), "exact": arrange(take, music.solve_exact)}


def event_at(take: dict, t: float):
    current = None
    for event in take["events"]:
        if event["t"] > t:
            break
        current = event
    return current
