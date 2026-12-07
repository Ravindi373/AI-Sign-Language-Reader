import cv2
import numpy as np
import joblib
import time
from collections import deque
from config import *
from hand_tracking import HandTracker

def main():
    static=joblib.load(MODEL_DIR/'static_model.pkl') if (MODEL_DIR/'static_model.pkl').exists() else None
    dynamic=None; encoder=None
    if (MODEL_DIR/'dynamic_model.keras').exists() and (MODEL_DIR/'dynamic_labels.pkl').exists():
        import tensorflow as tf
        dynamic=tf.keras.models.load_model(MODEL_DIR/'dynamic_model.keras'); encoder=joblib.load(MODEL_DIR/'dynamic_labels.pkl')
    if static is None and dynamic is None: raise RuntimeError('Train at least one model first')
    mode='STATIC' if static is not None else 'DYNAMIC'; sentence=''; seq=deque(maxlen=SEQUENCE_LENGTH); last=0
    cap=cv2.VideoCapture(CAMERA_INDEX); tracker=HandTracker()
    try:
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame,features,hands=tracker.detect(cv2.flip(frame,1)); label=''; confidence=0
            if hands:
                if mode=='STATIC':
                    p=static.predict_proba(features[None,:])[0]; i=p.argmax(); label=static.classes_[i]; confidence=p[i]
                else:
                    now=time.monotonic()
                    if now-last>=.05: seq.append(features); last=now
                    if len(seq)==SEQUENCE_LENGTH:
                        p=dynamic(np.asarray(seq)[None,...],training=False).numpy()[0]; i=p.argmax(); label=encoder.classes_[i]; confidence=p[i]
            else: seq.clear()
            if confidence<.85: label=''
            cv2.rectangle(frame,(0,0),(frame.shape[1],140),(30,30,30),-1)
            for j,text in enumerate([f'Mode: {mode}',f'Letter: {label} | {confidence:.1%}',f'Text: {sentence[-35:]}','S/D: mode | A: add | B: delete | Q: quit']):
                cv2.putText(frame,text,(10,25+j*32),0,.6,(255,255,255),2)
            cv2.imshow('AI Sign Language Reader',frame); key=cv2.waitKey(1)&255
            if key==ord('q'): break
            if key==ord('s') and static is not None: mode='STATIC'; seq.clear()
            elif key==ord('d') and dynamic is not None: mode='DYNAMIC'; seq.clear()
            elif key==ord('a') and label: sentence+=label; seq.clear()
            elif key==ord(' '): sentence+=' '
            elif key==ord('b'): sentence=sentence[:-1]
            elif key==ord('c'): sentence=''
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()

if __name__=='__main__': main()
