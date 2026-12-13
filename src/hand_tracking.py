
import cv2
import mediapipe as mp
import numpy as np


class HandTracker:

    def __init__(self):

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.70,
            min_tracking_confidence=0.70
        )

        self.landmark_style = self.mp_draw.DrawingSpec(
            color=(0, 255, 0),
            thickness=2,
            circle_radius=3
        )

        self.connection_style = self.mp_draw.DrawingSpec(
            color=(255, 255, 0),
            thickness=2
        )

    def detect(self, frame, draw=True):

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        rgb.flags.writeable = False
        result = self.hands.process(rgb)

        # Initialize features for both hands
        coords = np.zeros(
            (2, 21, 3),
            dtype=np.float32
        )

        presence = np.zeros(
            2,
            dtype=np.float32
        )

        if result.multi_hand_landmarks:

            for hand, side in zip(
                result.multi_hand_landmarks,
                result.multi_handedness
            ):

                label = side.classification[0].label

                i = 0 if label == "Left" else 1

                # Handle duplicate handedness predictions
                if presence[i]:
                    i = 1 - i

                presence[i] = 1

                # Extract all 21 landmarks
                coords[i] = [
                    [p.x, p.y, p.z]
                    for p in hand.landmark
                ]

                if draw:

                    self.mp_draw.draw_landmarks(
                        frame,
                        hand,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.landmark_style,
                        self.connection_style
                    )

                    # Display detected hand label
                    h, w = frame.shape[:2]

                    wrist = hand.landmark[0]

                    x = int(wrist.x * w)
                    y = int(wrist.y * h)

                    cv2.putText(
                        frame,
                        label,
                        (max(0, x), max(20, y + 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

        # Shared normalization
        # Preserve relative positions between hands
        valid = presence.astype(bool)

        if valid.any():

            center = coords[valid, 0, :2].mean(axis=0)

            coords[valid, :, :2] -= center

            scale = np.linalg.norm(
                coords[valid, :, :2],
                axis=-1
            ).max()

            if scale > 1e-6:
                coords[valid] /= scale

        # Generate 128 features
        features = np.concatenate([
            coords.flatten(),
            presence
        ])

        hand_count = int(presence.sum())

        # Display number of detected hands
        if draw:

            height = frame.shape[0]

            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}/2",
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if hand_count == 2
                else (0, 165, 255),
                2
            )

        return frame, features, hand_count

    def close(self):

        self.hands.close()
