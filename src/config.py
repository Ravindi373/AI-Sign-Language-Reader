import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMERA_INDEX = 0
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
CAPTURE_FPS = 20
SEQUENCE_LENGTH = 30
RAW_SIZE = 128
SCHEMA = "v2_raw_image_width_units"
DETECTION_CONFIDENCE = .65
TRACKING_CONFIDENCE = .65
STATIC_CONFIDENCE = .60
DYNAMIC_CONFIDENCE = .75
HOLD_SECONDS = 4.
RELEASE_SECONDS = .3
PREPARE_SECONDS = 5.
NEXT_SEQUENCE_SECONDS = 3.
STATIC_INTERVAL = .2
UNKNOWN = "UNKNOWN"

def profile(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid profile name")
    p = json.loads((ROOT / "profiles" / (name + ".json")).read_text(encoding="utf-8"))
    labels = p["static"] + p["dynamic"]
    if not labels or len(labels) != len(set(labels)) or any(
        not re.fullmatch(r"[A-Z0-9_-]+", x) or x == UNKNOWN for x in labels
    ):
        raise ValueError("Use unique uppercase ASCII label IDs; UNKNOWN is reserved.")
    if not set(p.get("single_hand", [])).issubset(labels):
        raise ValueError("single_hand must contain configured labels")
    return p

def data_dir(name, mode):
    return ROOT / "dataset" / name / mode

def model_dir(name, mode, algorithm, features):
    return ROOT / "models" / name / mode / (algorithm + "_" + features)

def dataset_schema(root, create=False):
    marker = root / "schema.json"
    expected = {"schema": SCHEMA, "capture_fps": CAPTURE_FPS,
                "sequence_length": SEQUENCE_LENGTH}
    if marker.exists():
        if json.loads(marker.read_text()) != expected:
            raise ValueError("Dataset schema/rate mismatch. Use a fresh v2 dataset.")
    elif create:
        if any(root.glob("*/*/*.npy")):
            raise ValueError("Unmarked dataset contains arrays. Do not mix old data with v2.")
        root.mkdir(parents=True,exist_ok=True)
        marker.write_text(json.dumps(expected,indent=2))
    else:
        raise ValueError("Dataset schema missing. Collect fresh v2 data first.")

# V3 model feature representation; V2 raw landmarks remain compatible.
DEFAULT_FEATURES = "sign"
FEATURE_VERSION = "sign_geometry_v1"
RULE_VERSION = "english_soft_rules_v1"
RULE_CONTACT_SCALE = .30  # relative to receiving hand palm length
RULE_MIN_AI = .10
RULE_MAX_AI_GAP = .30
RULE_WEIGHT_GRID = (0., .5, 1., 1.5)
# Rule fusion is tuned on validation data, not test data. 0 means AI-only.
