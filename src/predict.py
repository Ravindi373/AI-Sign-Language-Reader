<<<<<<< HEAD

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
=======
import time
import cv2
import joblib
import numpy as np
from . import config as c
from .hand_tracking import HandTracker

THRESHOLD = .85
HOLD = 1.0
RELEASE = .5


def main():
    static_path = c.MODEL_DIR / 'static_model.pkl'
    dynamic_path = c.MODEL_DIR / 'dynamic_model.keras'
    labels_path = c.MODEL_DIR / 'dynamic_labels.pkl'
    static = joblib.load(static_path) if static_path.exists() else None
    dynamic = encoder = None
    if dynamic_path.exists() and labels_path.exists():
        import tensorflow as tf
        dynamic = tf.keras.models.load_model(dynamic_path)
        encoder = joblib.load(labels_path)
    if static is None and dynamic is None:
        raise RuntimeError('Train at least one model first')
    mode = 'STATIC' if static is not None else 'DYNAMIC'
    tracker = HandTracker(); cap = cv2.VideoCapture(c.CAMERA_INDEX)
    sentence = ''; candidate = ''; since = None; last_added = ''
    release = None; stable = None; seq = []; last = -1e9; locked = False
    interval = 1 / getattr(c, 'CAPTURE_FPS', 20)
    try:
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame, features, hands = tracker.detect(cv2.flip(frame,1))
            now = time.monotonic(); label = ''; confidence = 0.; status = 'Show sign'
            if not hands:
                candidate = ''; since = None; stable = None; seq.clear()
                if release is None: release = now
                if now-release >= RELEASE: locked = False; last_added = ''
            else:
                release = None
                if mode == 'STATIC':
                    p = static.predict_proba(features[None,:])[0]; i = p.argmax()
                    label = str(static.classes_[i]); confidence = float(p[i])
                    required = 1 if label in getattr(c,'SINGLE_HAND_LETTERS',['C']) else 2
                    if confidence >= THRESHOLD and hands == required and label not in ('UNKNOWN','NO_SIGN'):
                        if label == last_added:
                            candidate = ''; since = None; status = 'Change sign or lower hands'
                        else:
                            if candidate != label: candidate = label; since = now
                            status = 'Hold sign'
                            if now-since >= HOLD:
                                sentence += label; last_added = label; candidate = ''; since = None; status = 'Added '+label
                    else: candidate = ''; since = None; status = 'Waiting for confident sign'
                elif locked:
                    status = 'Lower hands before next gesture'
                elif hands != 2:
                    stable = None; seq.clear(); status = 'Show both hands'
                else:
                    if stable is None: stable = now
                    status = 'Hold starting position'
                    if now-stable >= .5:
                        status = f'MOVE NOW: {len(seq)}/{c.SEQUENCE_LENGTH}'
                        if now-last >= interval:
                            last = now; seq.append(features.copy())
                        if len(seq) == c.SEQUENCE_LENGTH:
                            p = dynamic(np.asarray(seq,dtype=np.float32)[None,...],training=False).numpy()[0]
                            i = p.argmax(); label = str(encoder.classes_[i]); confidence = float(p[i])
                            if confidence >= THRESHOLD and label not in ('UNKNOWN','NO_SIGN'):
                                sentence += label; status = 'Added '+label
                            else: status = 'Uncertain - retry'
                            print(f'{label}: {confidence:.1%} | Text: {sentence}')
                            seq.clear(); locked = True
            panel = np.zeros((165,frame.shape[1],3),dtype=np.uint8)
            for i,line in enumerate([f'Mode: {mode}',f'Letter: {label or "-"} | {confidence:.1%}',f'Text: {sentence[-35:]}',status,'S/D: mode | SPACE: space | B: delete | C: clear | Q: quit']):
                cv2.putText(panel,line,(10,25+i*30),0,.48 if i==4 else .65,(0,255,0) if i==2 else (255,255,255),1)
            cv2.imshow('AI Sign Language Reader',np.vstack([panel,frame]))
            key = cv2.waitKey(1)&255
            if key == ord('q'): break
            if (key == ord('s') and static is not None) or (key == ord('d') and dynamic is not None):
                mode = 'STATIC' if key == ord('s') else 'DYNAMIC'
                seq.clear(); stable = None; locked = False; candidate = ''; since = None; last_added = ''; release = None
            elif key == ord(' '): sentence += ' '
            elif key == ord('b'): sentence = sentence[:-1]
            elif key == ord('c'): sentence = ''
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()

if __name__ == '__main__': main()
>>>>>>> a323ae5 (Implement hands-free static and dynamic gesture collection and automatic sign-to-text recognition)
