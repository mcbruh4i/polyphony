"""One-command setup: virtual environment, pinned packages, verified model, smoke test. Stdlib only."""
import hashlib
import os
import struct
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
READY = VENV / "polyphony-ready"
MODEL = ROOT / "assets" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
SMOKE_TEST = """
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
import mediapipe as mp, numpy as np
vision = mp.tasks.vision
options = vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(sys.argv[1]).read_bytes()))
with vision.HandLandmarker.create_from_options(options) as hands:
    hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), np.uint8)))
"""


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_model() -> None:
    if MODEL.is_file() and sha256(MODEL) == MODEL_SHA256:
        print("Hand model already present and verified.")
        return
    MODEL.parent.mkdir(exist_ok=True)
    part = MODEL.with_suffix(".part")
    print("Downloading the hand model...")
    with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
        part.write_bytes(response.read())
    digest = sha256(part)
    if digest != MODEL_SHA256:
        part.unlink()
        raise SystemExit(f"Hand model hash mismatch: {digest}. Nothing was replaced.")
    os.replace(part, MODEL)
    print("Hand model verified.")


def install(requirements: str) -> None:
    subprocess.check_call([str(venv_python()), "-m", "pip", "install", "--disable-pip-version-check",
                           "-r", str(ROOT / requirements)])


def hand_tracking_error() -> str:
    """Empty when MediaPipe really loads and runs here; otherwise the last line of its error."""
    result = subprocess.run([str(venv_python()), "-c", SMOKE_TEST, str(MODEL)], capture_output=True)
    if result.returncode == 0:
        return ""
    lines = result.stderr.decode("utf-8", "replace").strip().splitlines()
    return lines[-1] if lines else f"exit code {result.returncode}"


def main() -> None:
    if sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8:
        raise SystemExit(f"Python 3.11 64-bit is required, this is {sys.version.split()[0]}.")
    requirements = "requirements-sac.txt" if "--sac" in sys.argv else "requirements.txt"
    if not venv_python().exists():
        print("Creating .venv ...")
        venv.create(VENV, with_pip=True, symlinks=os.name != "nt")
    READY.unlink(missing_ok=True)
    install(requirements)
    try:
        fetch_model()
    except OSError as error:
        print(f"\nThe hand model could not be downloaded ({error}).\nKeyboard mode works; run setup again for the camera.")
    else:
        print("Testing hand tracking...")
        error = hand_tracking_error()
        if error and os.name == "nt" and requirements != "requirements-sac.txt":
            print(f"It failed: {error}\nInstalling the older MediaPipe that Smart App Control accepts...")
            requirements = "requirements-sac.txt"
            install(requirements)
            error = hand_tracking_error()
        print(f"Hand tracking does NOT work here: {error}\nKeyboard mode still does." if error
              else "Hand tracking works.")
    READY.write_text(requirements, encoding="utf-8")
    print("\nSetup complete. Start with run.bat (Windows) or ./run.sh")


if __name__ == "__main__":
    main()
