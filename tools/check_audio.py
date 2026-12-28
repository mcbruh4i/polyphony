"""Run on the target laptop: plays a chord, then stops the heartbeat and checks the watchdog."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyphony.audio import AudioEngine  # noqa: E402


def wait(engine, seconds, send):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if send:
            engine.send((48, 55, 64, 72), 4, 0.6, 0.15)
        time.sleep(0.01)


def main() -> int:
    engine = AudioEngine()
    deadline = time.monotonic() + 8
    while not engine.running and not engine.error and time.monotonic() < deadline:
        time.sleep(0.05)
    if not engine.running:
        print("No audio output:", engine.error or "timed out")
        engine.close()
        return 1
    print("You should hear a C major chord for two seconds.")
    wait(engine, 2.0, send=True)
    playing = float(engine.block[14])
    print("Now the control process goes quiet; the chord must stop by itself.")
    wait(engine, 1.5, send=False)
    after = float(engine.block[14])
    print(f"peak while playing {playing:.3f}, peak after watchdog {after}")
    print(engine.stats())
    engine.close()
    ok = playing > 0.05 and after == 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
