"""One-command setup: virtual environment, pinned packages, verified model. Stdlib only."""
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
MODEL = ROOT / "assets" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_model() -> None:
    if MODEL.is_file() and sha256(MODEL) == MODEL_SHA256:
        print("Model already present and verified.")
        return
    MODEL.parent.mkdir(exist_ok=True)
    part = MODEL.with_suffix(".part")
    print("Downloading hand landmarker model...")
    with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
        part.write_bytes(response.read())
    digest = sha256(part)
    if digest != MODEL_SHA256:
        part.unlink()
        raise SystemExit(f"Model hash mismatch: {digest}. Nothing was replaced.")
    os.replace(part, MODEL)
    print("Model verified.")


def main() -> None:
    if sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8:
        raise SystemExit("Python 3.11 64-bit is required. On Windows: py -3.11 setup_app.py")
    requirements = ROOT / ("requirements-sac.txt" if "--sac" in sys.argv else "requirements.txt")
    if not venv_python().exists():
        print("Creating .venv ...")
        venv.create(VENV, with_pip=True, symlinks=os.name != "nt")
    subprocess.check_call([str(venv_python()), "-m", "pip", "install",
                           "--disable-pip-version-check", "-r", str(requirements)])
    try:
        fetch_model()
    except OSError as error:
        print(f"Model download failed ({error}). Keyboard mode still works; rerun setup later.")
    (VENV / "polyphony-ready").write_text(requirements.name, encoding="utf-8")
    print("\nSetup complete. Start with run.bat (Windows) or ./run.sh")


if __name__ == "__main__":
    main()
