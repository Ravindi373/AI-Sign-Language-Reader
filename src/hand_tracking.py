import cv2
import mediapipe as mp
import numpy as np

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=2, min_detection_confidence=.7, min_tracking_confidence=.7)

    def detect(self, frame, draw=True):
        result = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        coords = np.zeros((2,21,3), dtype=np.float32)
        presence = np.zeros(2, dtype=np.float32)
        if result.multi_hand_landmarks:
            for hand, side in zip(result.multi_hand_landmarks, result.multi_handedness):
                i = int(side.classification[0].label == 'Right')
                if presence[i]:
                    i = 1-i
                presence[i] = 1
                coords[i] = [[p.x,p.y,p.z] for p in hand.landmark]
                if draw:
                    mp.solutions.drawing_utils.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
        valid = presence.astype(bool)
        if valid.any():
            center = coords[valid,0,:2].mean(axis=0)
            coords[valid,:,:2] -= center
            scale = np.linalg.norm(coords[valid,:,:2],axis=-1).max()
            if scale > 1e-6:
                coords[valid] /= scale
        return frame, np.concatenate([coords.flatten(),presence]), int(presence.sum())

    def close(self):
        self.hands.close()
