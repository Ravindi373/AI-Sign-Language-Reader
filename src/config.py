
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "english"

STATIC_DIR = DATA_DIR / "static"
DYNAMIC_DIR = DATA_DIR / "dynamic"
UNKNOWN_DIR = DATA_DIR / "unknown"

MODEL_DIR = BASE_DIR / "models" / "english"


# ==========================================
# SIGN LANGUAGE ALPHABET
# ==========================================

LANGUAGE = "english"
SIGN_LANGUAGE = "BSL"

ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# Static gestures - 24 letters

STATIC_LETTERS = [
    "A", "B", "C", "D", "E", "F", "G",
    "I", "K", "L", "M", "N", "O", "P",
    "Q", "R", "S", "T", "U", "V", "W",
    "X", "Y", "Z"
]


# Dynamic gestures - 2 letters

DYNAMIC_LETTERS = ["H", "J"]


# Single-handed gestures

SINGLE_HAND_LETTERS = ["C"]


# Two-handed gestures

TWO_HAND_LETTERS = [
    letter for letter in ALL_LETTERS
    if letter not in SINGLE_HAND_LETTERS
]


# ==========================================
# HAND LANDMARK CONFIGURATION
# ==========================================

MAX_HANDS = 2

LANDMARKS_PER_HAND = 21

COORDINATES_PER_LANDMARK = 3

HAND_PRESENCE_FEATURES = 2

# 2 hands x 21 landmarks x 3 coordinates
# + 2 hand presence indicators = 128

FEATURE_SIZE = (
    MAX_HANDS
    * LANDMARKS_PER_HAND
    * COORDINATES_PER_LANDMARK
    + HAND_PRESENCE_FEATURES
)


# ==========================================
# DYNAMIC GESTURE CONFIGURATION
# ==========================================

SEQUENCE_LENGTH = 30

CAPTURE_FPS = 20

FRAME_INTERVAL = 1 / CAPTURE_FPS


# ==========================================
# CAMERA CONFIGURATION
# ==========================================

CAMERA_INDEX = 0

FRAME_WIDTH = 640

FRAME_HEIGHT = 480

MIN_DETECTION_CONFIDENCE = 0.7

MIN_TRACKING_CONFIDENCE = 0.7


# ==========================================
# DATA COLLECTION CONFIGURATION
# ==========================================

STATIC_SAMPLES_PER_LETTER = 1000

DYNAMIC_SEQUENCES_PER_LETTER = 300

STATIC_CAPTURE_INTERVAL = 0.2


# ==========================================
# MODEL TRAINING CONFIGURATION
# ==========================================

RANDOM_STATE = 42

TEST_SIZE = 0.2

VALIDATION_SIZE = 0.2

BATCH_SIZE = 32

EPOCHS = 100

EARLY_STOPPING_PATIENCE = 10

N_ESTIMATORS = 200


# ==========================================
# LIVE INFERENCE CONFIGURATION
# ==========================================

CONFIDENCE_THRESHOLD = 0.85

SMOOTHING_WINDOW = 5

UNKNOWN_LABEL = "UNKNOWN"


# ==========================================
# MODEL FILE PATHS
# ==========================================

STATIC_MODEL_PATH = MODEL_DIR / "static_model.pkl"

DYNAMIC_MODEL_PATH = MODEL_DIR / "dynamic_model.keras"

DYNAMIC_LABELS_PATH = MODEL_DIR / "dynamic_labels.pkl"


# ==========================================
# CREATE REQUIRED DIRECTORIES
# ==========================================

for path in (
    STATIC_DIR,
    DYNAMIC_DIR,
    UNKNOWN_DIR,
    MODEL_DIR
):
    path.mkdir(parents=True, exist_ok=True)


# Create static letter directories

for letter in STATIC_LETTERS:
    (STATIC_DIR / letter).mkdir(
        parents=True,
        exist_ok=True
    )


# Create dynamic letter directories

for letter in DYNAMIC_LETTERS:
    (DYNAMIC_DIR / letter).mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# VALIDATE CONFIGURATION
# ==========================================

assert len(STATIC_LETTERS) == 24

assert len(DYNAMIC_LETTERS) == 2

assert not set(STATIC_LETTERS).intersection(
    DYNAMIC_LETTERS
)

assert set(STATIC_LETTERS + DYNAMIC_LETTERS) == set(
    ALL_LETTERS
)

assert FEATURE_SIZE == 128
