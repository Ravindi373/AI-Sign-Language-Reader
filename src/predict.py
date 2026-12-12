import time
import cv2
import joblib
import numpy as np
from . import config as c
from .hand_tracking import HandTracker

THRESHOLD = .85
HOLD = 0.5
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
