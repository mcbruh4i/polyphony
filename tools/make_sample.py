"""Writes samples/demo_performance.json from scripted keyboard input (not from a camera)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from polyphony import recording  # noqa: E402
from polyphony.controller import Controller  # noqa: E402


def main() -> None:
    control = Controller("keyboard")
    control.recorder.start(0.0, control.state())
    now = 0.5
    # C Am F G twice is the reproducible live-versus-exact difference under the current cost.
    for phrase in (("C", "Am", "F", "G"), ("C", "Am", "F", "G", "C", "Am", "F", "G")):
        held = None
        for chord in phrase:
            control.key_down(now, chord)
            if held:
                control.key_up(now, held)
            held = chord
            for _ in range(3):
                now += 0.15
                control.step_layers(now, 1)
            now += 1.0
            control.tick(now)
        control.key_up(now, held)
        now += 0.6
        control.tick(now)
        control.step_layers(now, -3)
    take = control.recorder.stop(now)
    recording.save(take, ROOT / "samples" / "demo_performance.json")
    for name, result in recording.compare(take).items():
        print(f"{name:6} cost {result['cost']:.1f}  raw motion {result['raw_total']}  "
              f"hard {len(result['hard'])}  soft {len(result['soft'])}")


if __name__ == "__main__":
    main()
