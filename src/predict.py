
import time
import cv2
import joblib
import numpy as np

from . import config as c
from .hand_tracking import HandTracker


# ================= SETTINGS =================

HOLD = 4.0
RELEASE = 0.3
DYNAMIC_READY = 0.5


def main():

    # ================= LOAD MODELS =================

    static_path = c.MODEL_DIR / "static_model.pkl"
    dynamic_path = c.MODEL_DIR / "dynamic_model.keras"
    labels_path = c.MODEL_DIR / "dynamic_labels.pkl"

    static = None
    dynamic = None
    encoder = None

    if static_path.exists():
        static = joblib.load(static_path)
        print("Static model loaded successfully.")

    if dynamic_path.exists() and labels_path.exists():

        try:
            import tensorflow as tf

            dynamic = tf.keras.models.load_model(
                dynamic_path,
                compile=False
            )

            encoder = joblib.load(labels_path)

            print("Dynamic model loaded successfully.")

        except Exception as error:

            print("Dynamic model loading failed:", error)
            dynamic = None

    if static is None and dynamic is None:
        raise RuntimeError("Train at least one model first.")

    # ================= INITIALIZATION =================

    mode = "STATIC" if static is not None else "DYNAMIC"

    tracker = HandTracker()
    cap = cv2.VideoCapture(c.CAMERA_INDEX)

    sentence = ""
    candidate = ""
    since = None
    last_added = ""

    release = None
    stable = None
    seq = []
    last = -1e9
    locked = False

    dynamic_label = ""
    dynamic_confidence = 0.0
    dynamic_status = ""

    notice = ""
    notice_until = 0.0

    interval = 1 / getattr(c, "CAPTURE_FPS", 20)

    window_name = "AI Sign Language Reader"

    print("Confidence filtering: DISABLED")
    print("Static holding time:", HOLD, "seconds")
    print("S: Static | D: Dynamic | Q: Quit")

    try:

        if not cap.isOpened():
            raise RuntimeError("Camera unavailable.")

        cv2.namedWindow(
            window_name,
            cv2.WINDOW_NORMAL
        )

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            frame, features, hands = tracker.detect(frame)

            now = time.monotonic()

            label = ""
            confidence = 0.0
            status = "Show your sign"
            progress = 0.0

            # ================= NO HANDS =================

            if hands == 0:

                candidate = ""
                since = None
                stable = None
                seq.clear()

                status = "Show your sign"

                if release is None:
                    release = now

                if now - release >= RELEASE:

                    locked = False
                    last_added = ""

                    dynamic_label = ""
                    dynamic_confidence = 0.0
                    dynamic_status = ""

            else:

                release = None

                # ================= STATIC MODE =================

                if mode == "STATIC":

                    probabilities = static.predict_proba(
                        features.reshape(1, -1)
                    )[0]

                    index = np.argmax(probabilities)

                    label = str(static.classes_[index])

                    confidence = float(
                        probabilities[index]
                    )

                    single_hand_letters = getattr(
                        c,
                        "SINGLE_HAND_LETTERS",
                        ["C"]
                    )

                    required_hands = (
                        1 if label in single_hand_letters else 2
                    )

                    # NO CONFIDENCE FILTERING
                    valid_prediction = (
                        hands == required_hands
                        and label not in ("UNKNOWN", "NO_SIGN")
                    )

                    if valid_prediction:

                        # Prevent duplicate letters
                        if label == last_added:

                            candidate = ""
                            since = None

                            status = (
                                "Already added. Change sign "
                                "or lower hands."
                            )

                            progress = 1.0

                        else:

                            # Start timer for new letter
                            if candidate != label or since is None:

                                candidate = label
                                since = now

                            elapsed = now - since

                            remaining = max(
                                0.0,
                                HOLD - elapsed
                            )

                            progress = min(
                                elapsed / HOLD,
                                1.0
                            )

                            status = (
                                f"Hold {label}: "
                                f"{remaining:.1f}s remaining"
                            )

                            # Automatically add after 4 seconds
                            if elapsed >= HOLD:

                                sentence += label

                                last_added = label
                                candidate = ""
                                since = None

                                status = f"Added: {label}"
                                progress = 1.0

                                print(
                                    f"Added: {label} | "
                                    f"Confidence: {confidence:.1%} | "
                                    f"Text: {sentence}"
                                )

                    else:

                        candidate = ""
                        since = None

                        if hands != required_hands:

                            status = (
                                f"Show {required_hands} hand(s)"
                            )

                        else:

                            status = "Waiting for valid sign"

                # ================= DYNAMIC MODE =================

                elif mode == "DYNAMIC":

                    if locked:

                        label = dynamic_label
                        confidence = dynamic_confidence

                        status = (
                            f"{dynamic_status} | Lower hands"
                        )

                        progress = 1.0

                    elif hands != 2:

                        stable = None
                        seq.clear()

                        status = "Show both hands"

                    else:

                        if stable is None:
                            stable = now

                        ready_elapsed = now - stable

                        if ready_elapsed < DYNAMIC_READY:

                            status = "Hold starting position"

                        else:

                            # Collect movement sequence
                            if now - last >= interval:

                                last = now
                                seq.append(features.copy())

                            status = (
                                f"MOVE NOW: "
                                f"{len(seq)}/{c.SEQUENCE_LENGTH}"
                            )

                            progress = min(
                                len(seq) / c.SEQUENCE_LENGTH,
                                1.0
                            )

                            # Predict completed sequence
                            if len(seq) == c.SEQUENCE_LENGTH:

                                sequence = np.asarray(
                                    seq,
                                    dtype=np.float32
                                )

                                sequence = sequence[None, ...]

                                probabilities = dynamic(
                                    sequence,
                                    training=False
                                ).numpy()[0]

                                index = np.argmax(
                                    probabilities
                                )

                                label = str(
                                    encoder.classes_[index]
                                )

                                confidence = float(
                                    probabilities[index]
                                )

                                # NO CONFIDENCE FILTERING
                                if label not in (
                                    "UNKNOWN",
                                    "NO_SIGN"
                                ):

                                    sentence += label

                                    status = f"Added: {label}"

                                else:

                                    status = "Unknown sign - retry"

                                dynamic_label = label
                                dynamic_confidence = confidence
                                dynamic_status = status

                                print(
                                    f"Dynamic: {label} | "
                                    f"Confidence: {confidence:.1%} | "
                                    f"Text: {sentence}"
                                )

                                seq.clear()

                                locked = True
                                progress = 1.0

            # ================= USER INTERFACE =================

            width = frame.shape[1]

            panel = np.zeros(
                (245, width, 3),
                dtype=np.uint8
            )

            # Mode
            cv2.putText(
                panel,
                f"Mode: {mode}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # Predicted letter and confidence
            cv2.putText(
                panel,
                f"Letter: {label or '-'} | {confidence:.1%}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Generated text
            cv2.putText(
                panel,
                f"Text: {sentence[-35:]}",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Status message
            display_status = (
                notice if now < notice_until else status
            )

            cv2.putText(
                panel,
                display_status,
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            # Progress bar
            bar_x = 10
            bar_y = 140
            bar_width = width - 20
            bar_height = 18

            cv2.rectangle(
                panel,
                (bar_x, bar_y),
                (
                    bar_x + bar_width,
                    bar_y + bar_height
                ),
                (70, 70, 70),
                -1
            )

            if progress > 0:

                cv2.rectangle(
                    panel,
                    (bar_x, bar_y),
                    (
                        bar_x + int(bar_width * progress),
                        bar_y + bar_height
                    ),
                    (0, 255, 0),
                    -1
                )

            # Confidence filter status
            cv2.putText(
                panel,
                "Confidence filter: OFF",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            # Keyboard instructions
            cv2.putText(
                panel,
                "S: Static | D: Dynamic | SPACE: Space",
                (10, 208),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                panel,
                "B: Delete | C: Clear | Q: Quit",
                (10, 232),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            display = np.vstack([panel, frame])

            cv2.imshow(window_name, display)

            # ================= KEYBOARD CONTROLS =================

            key = cv2.waitKey(1) & 255

            # Q - Quit
            if key in (ord("q"), ord("Q")):
                break

            # S - Static mode
            elif key in (ord("s"), ord("S")):

                if static is not None:

                    if mode != "STATIC":

                        mode = "STATIC"

                        candidate = ""
                        since = None
                        last_added = ""
                        release = None
                        stable = None
                        locked = False
                        seq.clear()
                        last = -1e9

                        print("Switched to STATIC mode")

                else:

                    notice = "Static model unavailable"
                    notice_until = now + 3.0

            # D - Dynamic mode
            elif key in (ord("d"), ord("D")):

                if dynamic is not None:

                    if mode != "DYNAMIC":

                        mode = "DYNAMIC"

                        candidate = ""
                        since = None
                        last_added = ""
                        release = None
                        stable = None
                        locked = False
                        seq.clear()
                        last = -1e9

                        dynamic_label = ""
                        dynamic_confidence = 0.0
                        dynamic_status = ""

                        print("Switched to DYNAMIC mode")

                else:

                    notice = "Dynamic model unavailable"
                    notice_until = now + 3.0

            # SPACE - Add space
            elif key == ord(" "):

                sentence += " "

            # B - Delete last letter
            elif key in (ord("b"), ord("B")):

                sentence = sentence[:-1]

            # C - Clear text
            elif key in (ord("c"), ord("C")):

                sentence = ""

            # Close window
            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:

        cap.release()

        if hasattr(tracker, "close"):
            tracker.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
