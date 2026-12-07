import cv2
import numpy as np
import time
import uuid
from config import *
from hand_tracking import HandTracker

def collect(dynamic=False):
    letter = input('Letter: ').strip().upper()
    if letter not in (DYNAMIC_LETTERS if dynamic else STATIC_LETTERS): raise ValueError('Invalid letter')
    participant = input('Participant ID: ').strip()
    if not participant.isalnum(): raise ValueError('Use an alphanumeric participant ID')
    target = int(input('Number of samples/sequences: '))
    if target < 1: raise ValueError('Target must be positive')
    folder = (DYNAMIC_DIR if dynamic else STATIC_DIR)/letter/participant
    folder.mkdir(parents=True,exist_ok=True)
    cap = cv2.VideoCapture(CAMERA_INDEX); tracker = HandTracker()
    active=False; count=0; last=0; seq=[]; frames=[]
    try:
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        while count < target:
            ok, frame = cap.read()
            if not ok: break
            frame=cv2.flip(frame,1); raw=frame.copy()
            frame, features, hands=tracker.detect(frame)
            now=time.monotonic()
            if active and now-last >= (.05 if dynamic else .2):
                last=now
                if dynamic:
                    seq.append(features); frames.append(raw)
                    if len(seq)==SEQUENCE_LENGTH:
                        stem=folder/uuid.uuid4().hex
                        np.save(stem.with_suffix('.npy'),np.asarray(seq))
                        h,w=raw.shape[:2]
                        writer=cv2.VideoWriter(str(stem.with_suffix('.avi')),cv2.VideoWriter_fourcc(*'MJPG'),20,(w,h))
                        if writer.isOpened():
                            for image in frames: writer.write(image)
                        else: print('Warning: raw video could not be saved')
                        writer.release(); count+=1; active=False; seq=[]; frames=[]
                elif hands == (1 if letter=='C' else 2):
                    stem=folder/uuid.uuid4().hex
                    cv2.imwrite(str(stem.with_suffix('.jpg')),raw)
                    np.save(stem.with_suffix('.npy'),features); count+=1
            cv2.putText(frame,f'{letter}: {count}/{target} | Frames: {len(seq)}',(10,30),0,.7,(0,255,0),2)
            cv2.putText(frame,('Recording' if active else 'Paused')+' | '+('R: record' if dynamic else 'S: start/pause')+' | Q: quit',(10,65),0,.6,(255,255,255),2)
            cv2.imshow('Data collection',frame)
            key=cv2.waitKey(1)&255
            if key==ord('q'): break
            if dynamic and key==ord('r') and not active: active=True; seq=[]; frames=[]; last=0
            if not dynamic and key==ord('s'): active=not active
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()
    print(f'Collected {count} samples for {letter}')
