"""Every tunable number in one place. The validator deliberately does not import this file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "assets" / "hand_landmarker.task"
RECORDING_PATH = ROOT / "recordings" / "last.json"

CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS = 640, 480, 30

# Gesture geometry (tuned on still photos, see ARCHITECTURE.md)
PIP_ANGLE_RANGE = (100.0, 165.0)
REACH_RANGE = (1.0, 1.25)
FINGER_OPEN, FINGER_CLOSED = 0.70, 0.45
THUMB_IN, THUMB_OUT = 0.0, 0.15
TILT_ENTER, TILT_EXIT = 30.0, 20.0
MAX_ROLL = 60.0

# Timing (seconds)
SMOOTH_TAU = 0.040
CHORD_HOLD = 0.120
FIST_HOLD = 0.080
HAND_GRACE = 0.450
TRACK_MEMORY = 0.400
FRAME_STALL = 0.400
KEY_RELEASE_GRACE = 0.120
MAX_RECORD = 30.0

# Right hand height (0 = top of frame) at which layers 2, 3, 4 enter
LAYER_LINES = (0.68, 0.53, 0.38)
LAYER_HYSTERESIS = 0.03
# Distance between palms, as a fraction of frame width, mapped to intensity 0..1
DISTANCE_RANGE = (0.20, 0.68)
DEFAULT_INTENSITY = 0.7
