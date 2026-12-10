import time
import uuid
import cv2
import numpy as np
from . import config as c
from .hand_tracking import HandTracker


def collect(dynamic=False):
    letter = input('Letter: ').strip().upper()
    if letter not in (c.DYNAMIC_LETTERS if dynamic else c.STATIC_LETTERS):
        raise ValueError('Invalid letter')
    participant = input('Participant ID: ').strip()
    if not participant.isalnum():
        raise ValueError('Use an alphanumeric participant ID')
    target = int(input('Number of samples/sequences: '))
    if target < 1:
        raise ValueError('Target must be positive')
    folder = (c.DYNAMIC_DIR if dynamic else c.STATIC_DIR) / letter / participant
    folder.mkdir(parents=True, exist_ok=True)
    required = 1 if letter in getattr(c, 'SINGLE_HAND_LETTERS', ['C']) else 2
    fps = getattr(c, 'CAPTURE_FPS', 20)
    interval = 1 / fps if dynamic else .2
    tracker = HandTracker()
    cap = cv2.VideoCapture(c.CAMERA_INDEX)
    ready = time.monotonic() + 5
    stable = None
    last = -1e9
    count = 0
    seq, frames = [], []
    paused = False
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera unavailable')
        while count < target:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            raw = frame.copy()
            frame, features, hands = tracker.detect(frame)
            now = time.monotonic()
            if paused:
                status = 'Paused'
            elif now < ready:
                status = f'Prepare: {int(np.ceil(ready-now))}'
            elif hands != required:
                status = f'Show {required} hand(s)'
                stable = None
                if seq:
                    seq.clear(); frames.clear(); ready = now + 3
                    status = 'Tracking lost - retry'
            else:
                if stable is None:
                    stable = now
                status = 'Hold starting position'
                if now - stable >= .5:
                    status = 'MOVE NOW' if dynamic else 'Collecting'
                    if now-last >= interval:
                        last = now
                        if dynamic:
                            seq.append(features.copy()); frames.append(raw)
                            if len(seq) == c.SEQUENCE_LENGTH:
                                stem = folder / uuid.uuid4().hex
                                h,w = raw.shape[:2]
                                writer = cv2.VideoWriter(str(stem.with_suffix('.avi')), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w,h))
                                try:
                                    if not writer.isOpened():
                                        raise IOError('Video writer unavailable')
                                    for image in frames:
                                        writer.write(image)
                                finally:
                                    writer.release()
                                np.save(stem.with_suffix('.npy'), np.asarray(seq, dtype=np.float32))
                                count += 1; seq.clear(); frames.clear(); stable = None; ready = now + 3
                        else:
                            stem = folder / uuid.uuid4().hex
                            if not cv2.imwrite(str(stem.with_suffix('.jpg')), raw):
                                raise IOError('Image save failed')
                            np.save(stem.with_suffix('.npy'), features)
                            count += 1
            panel = np.zeros((140, frame.shape[1], 3), dtype=np.uint8)
            for i,line in enumerate([f'{letter} | {count}/{target} | Hands: {hands}/{required}', status, f'Frames: {len(seq)}/{c.SEQUENCE_LENGTH}' if dynamic else 'Automatic static capture', 'P: pause/resume | Q: quit']):
                cv2.putText(panel,line,(10,25+i*32),0,.6,(0,255,0) if i==1 else (255,255,255),1)
            cv2.imshow('Automatic data collection',np.vstack([panel,frame]))
            key = cv2.waitKey(1)&255
            if key == ord('q'): break
            if key == ord('p'):
                paused = not paused; seq.clear(); frames.clear(); stable = None; ready = now + 3
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()
    print(f'Collected {count} samples/sequences for {letter}')
