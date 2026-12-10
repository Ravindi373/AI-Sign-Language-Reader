
import cv2
import numpy as np
import joblib
import time

from collections import deque

from src.config import MODEL_DIR, SEQUENCE_LENGTH
from src.hand_tracking import HandTracker


# ==========================================
# SETTINGS
# ==========================================

CONFIDENCE_THRESHOLD = 0.85

HOLD_TIME = 1.0

RELEASE_TIME = 0.5

FRAME_INTERVAL = 0.05


# ==========================================
# LOAD MODELS
# ==========================================

static_path = MODEL_DIR / "static_model.pkl"
dynamic_path = MODEL_DIR / "dynamic_model.keras"
labels_path = MODEL_DIR / "dynamic_labels.pkl"

static_model = None
dynamic_model = None
dynamic_encoder = None

if static_path.exists():
    static_model = joblib.load(static_path)

if dynamic_path.exists() and labels_path.exists():

    import tensorflow as tf

    dynamic_model = tf.keras.models.load_model(
        dynamic_path
    )

    dynamic_encoder = joblib.load(labels_path)

if static_model is None and dynamic_model is None:
    raise FileNotFoundError(
        "No trained models found. Train a model first."
    )


# ==========================================
# INITIALIZE CAMERA
# ==========================================

tracker = HandTracker()

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    tracker.close()
    raise RuntimeError("Unable to open camera.")


# ==========================================
# INITIALIZE VARIABLES
# ==========================================

mode = "STATIC" if static_model is not None else "DYNAMIC"

sequence = deque(maxlen=SEQUENCE_LENGTH)

sentence = ""

prediction = ""
confidence = 0.0

candidate_letter = ""
candidate_start = None

last_added_letter = ""

release_start = None

last_capture = 0

status = "Show a sign"

progress = 0.0


# ==========================================
# LIVE RECOGNITION
# ==========================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    frame, features, hand_count = tracker.detect(
        frame
    )

    now = time.monotonic()

    prediction = ""
    confidence = 0.0
    progress = 0.0

    # ======================================
    # STATIC PREDICTION
    # ======================================

    if hand_count > 0:

        release_start = None

        if mode == "STATIC" and static_model is not None:

            probabilities = static_model.predict_proba(
                features.reshape(1, -1)
            )[0]

            index = np.argmax(probabilities)

            prediction = str(
                static_model.classes_[index]
            )

            confidence = float(probabilities[index])

            # Reject incorrect hand counts

            required_hands = 1 if prediction == "C" else 2

            if hand_count != required_hands:
                prediction = ""

        # ==================================
        # DYNAMIC PREDICTION
        # ==================================

        elif mode == "DYNAMIC" and dynamic_model is not None:

            if now - last_capture >= FRAME_INTERVAL:

                sequence.append(features)

                last_capture = now

            if len(sequence) == SEQUENCE_LENGTH:

                data = np.asarray(
                    sequence,
                    dtype=np.float32
                )[None, ...]

                probabilities = dynamic_model(
                    data,
                    training=False
                ).numpy()[0]

                index = np.argmax(probabilities)

                prediction = str(
                    dynamic_encoder.inverse_transform(
                        [index]
                    )[0]
                )

                confidence = float(probabilities[index])

    # ======================================
    # HAND RELEASE DETECTION
    # ======================================

    else:

        sequence.clear()

        candidate_letter = ""
        candidate_start = None

        status = "Show a sign"

        if release_start is None:
            release_start = now

        if now - release_start >= RELEASE_TIME:

            last_added_letter = ""

    # ======================================
    # AUTOMATIC LETTER ADDITION
    # ======================================

    if (
        prediction
        and prediction not in ["UNKNOWN", "NO_SIGN"]
        and confidence >= CONFIDENCE_THRESHOLD
    ):

        if prediction == last_added_letter:

            candidate_letter = ""
            candidate_start = None

            status = f"Added {prediction}. Change sign."

            progress = 1.0

        else:

            if prediction != candidate_letter:

                candidate_letter = prediction
                candidate_start = now

            elapsed = now - candidate_start

            progress = min(
                elapsed / HOLD_TIME,
                1.0
            )

            status = f"Hold {prediction}..."

            if elapsed >= HOLD_TIME:

                sentence += prediction

                last_added_letter = prediction

                candidate_letter = ""
                candidate_start = None

                status = f"Added: {prediction}"

                progress = 1.0

                print("Recognized text:", sentence)

    else:

        candidate_letter = ""
        candidate_start = None

        if hand_count > 0:
            status = "Waiting for a confident prediction"

    # ======================================
    # CREATE INFORMATION PANEL
    # ======================================

    width = frame.shape[1]

    panel = np.zeros(
        (200, width, 3),
        dtype=np.uint8
    )

    panel[:] = (30, 30, 30)

    # Recognition mode

    cv2.putText(
        panel,
        f"Mode: {mode}",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # Recognized letter

    cv2.putText(
        panel,
        f"Letter: {prediction or '-'} | {confidence:.1%}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    # Generated text

    cv2.putText(
        panel,
        f"Text: {sentence[-35:]}",
        (15, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2
    )

    # Recognition status

    cv2.putText(
        panel,
        status,
        (15, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    # Progress bar background

    cv2.rectangle(
        panel,
        (15, 145),
        (width - 15, 160),
        (80, 80, 80),
        -1
    )

    # Progress bar foreground

    bar_width = int(
        (width - 30) * progress
    )

    if bar_width > 0:

        cv2.rectangle(
            panel,
            (15, 145),
            (15 + bar_width, 160),
            (0, 255, 0),
            -1
        )

    # Keyboard controls

    cv2.putText(
        panel,
        "S/D: Mode | SPACE: Space | B: Delete | C: Clear | Q: Quit",
        (10, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (200, 200, 200),
        1
    )

    # Combine panel and camera frame

    display = np.vstack([
        panel,
        frame
    ])

    cv2.imshow(
        "AI Sign Language Reader",
        display
    )

    # ======================================
    # OPTIONAL KEYBOARD CONTROLS
    # ======================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        if static_model is not None:
            mode = "STATIC"
            sequence.clear()
            candidate_letter = ""
            candidate_start = None
            last_added_letter = ""

    elif key == ord("d"):

        if dynamic_model is not None:
            mode = "DYNAMIC"
            sequence.clear()
            candidate_letter = ""
            candidate_start = None
            last_added_letter = ""

    elif key == ord(" "):

        sentence += " "

    elif key == ord("b"):

        sentence = sentence[:-1]

    elif key == ord("c"):

        sentence = ""

    elif key == ord("q"):

        break


# ==========================================
# RELEASE RESOURCES
# ==========================================

cap.release()
tracker.close()
cv2.destroyAllWindows()
