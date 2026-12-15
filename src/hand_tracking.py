import cv2
import mediapipe as mp
import numpy as np
from . import config as c

class HandTracker:
    def __init__(self, face_filter=True):
        self.hands=mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1,
            min_detection_confidence=c.DETECTION_CONFIDENCE,
            min_tracking_confidence=c.TRACKING_CONFIDENCE)
        self.face=mp.solutions.face_detection.FaceDetection(min_detection_confidence=.55) if face_filter else None
        self.draw=mp.solutions.drawing_utils

    def detect(self, frame, draw=True):
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result=self.hands.process(rgb)
        boxes=[]
        if self.face:
            for det in (self.face.process(rgb).detections or []):
                b=det.location_data.relative_bounding_box
                boxes.append((b.xmin,b.ymin,b.xmin+b.width,b.ymin+b.height))
        coords=np.zeros((2,21,3),np.float32)
        presence=np.zeros(2,np.float32)
        rejected=0
        h,w=frame.shape[:2]
        for hand,side in zip(result.multi_hand_landmarks or [],result.multi_handedness or []):
            arr=np.array([[p.x,p.y,p.z] for p in hand.landmark],np.float32)
            # Conservative safeguard: wrist and >= 90% of points inside face box.
            # Can reject real face-overlapping hands; profile can disable.
            inside_face=False
            for x1,y1,x2,y2 in boxes:
                inside=(arr[:,0]>=x1)&(arr[:,0]<=x2)&(arr[:,1]>=y1)&(arr[:,1]<=y2)
                if inside[0] and inside.mean()>=.90:
                    inside_face=True; break
            if inside_face:
                rejected+=1; continue
            i=0 if side.classification[0].label=="Left" else 1
            if presence[i]: i=1-i
            coords[i]=arr
            coords[i,:,1]*=h/w
            presence[i]=1
            if draw:
                self.draw.draw_landmarks(frame,hand,mp.solutions.hands.HAND_CONNECTIONS)
        return frame,np.concatenate([coords.ravel(),presence]),int(presence.sum()),rejected

    def close(self):
        self.hands.close()
        if self.face: self.face.close()
