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
TILT_ENTER, TILT_EXIT = 25.0, 15.0
MAX_ROLL = 80.0
RIGHT_FIST = 0.15                   # a relaxed right hand must not count as a fist

# Timing (seconds)
SMOOTH_TAU = 0.040
CHORD_HOLD = 0.120
FIST_HOLD = 0.080
HAND_GRACE = 0.300                  # unreadable, missing left hand, or no new frame
TRACK_MEMORY = 0.400
ROLE_DISAGREE = 0.300               # labels must contradict the roles this long before a swap
STOP_GUARD = 0.500                  # poses showing right after Stop are not a request to play
IDLE_RESET = 6.0                    # nobody in view: next visitor starts from one voice
FRAME_STALL = 0.300
KEY_RELEASE_GRACE = 0.120
MAX_RECORD = 30.0

# Right hand height (0 = top of frame) at which layers 2, 3, 4 enter
LAYER_LINES = (0.68, 0.53, 0.38)
LAYER_HYSTERESIS = 0.03
# Distance between palms in palm lengths (about 20 cm to 55 cm), mapped to intensity 0..1
SPREAD_RANGE = (2.0, 5.5)
SPREAD_REACH = 0.62                 # full intensity never needs more than this share of the frame
DEFAULT_INTENSITY = 0.7
LEFT_ONLY_INTENSITY = 0.5           # only the left hand is visible: medium, all four voices
