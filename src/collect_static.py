<<<<<<< HEAD
=======
from .collect import collect
>>>>>>> a323ae5 (Implement hands-free static and dynamic gesture collection and automatic sign-to-text recognition)

import cv2
import numpy as np
import time
import uuid

from src.config import (
    STATIC_DIR,
    STATIC_LETTERS,
    SINGLE_HAND_LETTERS,
    CAMERA_INDEX
)

from src.hand_tracking import HandTracker


# ==========================================
# SETTINGS
# ==========================================

COUNTDOWN_SECONDS = 5
CAPTURE_INTERVAL = 0.2
STABLE_HAND_TIME = 0.5


def main():

    # ======================================
    # USER INPUT
    # ======================================

    letter = input(
        "Enter static letter: "
    ).strip().upper()

    if letter not in STATIC_LETTERS:
        raise ValueError("Invalid static letter.")

    participant = input(
        "Participant ID: "
    ).strip()

    if not participant or not participant.replace(
        "_", ""
    ).replace("-", "").isalnum():
        raise ValueError("Invalid participant ID.")

    target = int(input("Number of samples: "))

    if target <= 0:
        raise ValueError("Enter a positive sample count.")

    save_dir = STATIC_DIR / letter / participant

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    required_hands = (
        1 if letter in SINGLE_HAND_LETTERS else 2
    )

    # ======================================
    # INITIALIZE CAMERA
    # ======================================

    tracker = HandTracker()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Unable to open camera.")

    count = 0
    last_capture = 0
    stable_start = None

    start_time = time.monotonic()

    paused = False

    print("\nData collection will start automatically.")
    print("Prepare your sign.")
    print("Q: Quit | P: Pause/Resume\n")

    try:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            raw_frame = frame.copy()

            frame, features, hand_count = tracker.detect(
                frame
            )

            now = time.monotonic()

            elapsed = now - start_time

            remaining = max(
                0,
                COUNTDOWN_SECONDS - elapsed
            )

            status = ""
            status_color = (255, 255, 255)

            # ==============================
            # COUNTDOWN
            # ==============================

            if remaining > 0:

                stable_start = None

                status = (
                    f"Get ready: {int(np.ceil(remaining))}"
                )

                status_color = (0, 255, 255)

            # ==============================
            # PAUSED
            # ==============================

            elif paused:

                stable_start = None

                status = "Paused"

                status_color = (0, 165, 255)

            # ==============================
            # CHECK REQUIRED HANDS
            # ==============================

            elif hand_count != required_hands:

                stable_start = None

                status = (
                    f"Show {required_hands} hand(s)"
                )

                status_color = (0, 0, 255)

            # ==============================
            # AUTOMATIC COLLECTION
            # ==============================

            else:

                if stable_start is None:
                    stable_start = now

                stable_duration = now - stable_start

                if stable_duration < STABLE_HAND_TIME:

                    status = "Hold your sign..."

                    status_color = (0, 255, 255)

                else:

                    status = "Collecting automatically"

                    status_color = (0, 255, 0)

                    if (
                        now - last_capture
                        >= CAPTURE_INTERVAL
                        and count < target
                    ):

                        sample_id = uuid.uuid4().hex

                        image_path = (
                            save_dir / f"{sample_id}.jpg"
                        )

                        feature_path = (
                            save_dir / f"{sample_id}.npy"
                        )

                        saved = cv2.imwrite(
                            str(image_path),
                            raw_frame
                        )

                        if not saved:
                            raise IOError(
                                "Failed to save image."
                            )

                        np.save(
                            feature_path,
                            features
                        )

                        count += 1

                        last_capture = now

                        print(
                            f"{letter}: {count}/{target}"
                        )

            # ==============================
            # DISPLAY INFORMATION
            # ==============================

            width = frame.shape[1]

            panel = np.zeros(
                (180, width, 3),
                dtype=np.uint8
            )

            panel[:] = (30, 30, 30)

            cv2.putText(
                panel,
                f"Letter: {letter} | ID: {participant}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                panel,
                f"Samples: {count}/{target}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                panel,
                f"Hands: {hand_count}/{required_hands}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                panel,
                status,
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2
            )

            # Progress bar

            progress = count / target

            cv2.rectangle(
                panel,
                (10, 135),
                (width - 10, 150),
                (80, 80, 80),
                -1
            )

            bar_width = int(
                (width - 20) * progress
            )

            if bar_width > 0:

                cv2.rectangle(
                    panel,
                    (10, 135),
                    (10 + bar_width, 150),
                    (0, 255, 0),
                    -1
                )

            cv2.putText(
                panel,
                "P: Pause/Resume | Q: Quit",
                (10, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )

            display = np.vstack([
                panel,
                frame
            ])

            cv2.imshow(
                "Automatic Static Data Collection",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("p"):

                paused = not paused
                stable_start = None

            elif key == ord("q"):

                break

            # Automatically finish collection

            if count >= target:

                print("\nCollection completed!")

                break

    finally:

        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print(f"\nLetter: {letter}")
    print(f"Participant: {participant}")
    print(f"Collected samples: {count}")
    print(f"Saved location: {save_dir}")


if __name__ == "__main__":
    main()
