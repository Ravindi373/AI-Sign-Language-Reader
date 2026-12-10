import cv2
from .hand_tracking import HandTracker
from .config import CAMERA_INDEX

def main():
    tracker = HandTracker()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame, features, count = tracker.detect(cv2.flip(frame,1))
            cv2.putText(frame,f'Hands: {count} | Features: {len(features)}',(10,35),0,.8,(0,255,0),2)
            cv2.imshow('Hand detection',frame)
            if cv2.waitKey(1)&255 == ord('q'): break
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()

if __name__ == '__main__': main()
