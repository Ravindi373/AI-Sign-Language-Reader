import argparse
import time
import uuid
from . import config as c

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",default="english")
    parser.add_argument("--mode",choices=["static","dynamic"])
    args=parser.parse_args()
    p=c.profile(args.profile)
    mode=args.mode or input("Mode (static/dynamic): ").strip().lower()
    if mode not in ("static","dynamic"): parser.error("Choose static or dynamic")
    labels=p[mode]+[c.UNKNOWN]
    print("Available labels:", ", ".join(labels))
    label=input("Letter/sign ID: ").strip().upper()
    if label not in labels: parser.error("Invalid sign ID")
    participant=input("Participant ID: ").strip().upper()
    if not participant.isalnum(): parser.error("Use an alphanumeric participant ID")
    target=int(input("Number of samples/sequences: "))
    if target<1: parser.error("Use a positive count")
    import cv2
    import numpy as np
    from .hand_tracking import HandTracker
    from .camera import open_camera,display
    root=c.data_dir(args.profile,mode)
    c.dataset_schema(root,create=True)
    folder=root/label/participant
    folder.mkdir(parents=True,exist_ok=True)
    required=1 if label in p.get("single_hand",[]) else 2
    tracker=HandTracker(p.get("face_filter",False) and label!=c.UNKNOWN)
    cap=None
    seq=[]; frames=[]; count=0; paused=False; stable=None; last=-1e9
    interval=1/c.CAPTURE_FPS if mode=="dynamic" else c.STATIC_INTERVAL
    try:
        cap=open_camera()
        ready=time.monotonic()+c.PREPARE_SECONDS
        while count<target:
            ok,frame=cap.read()
            if not ok: break
            raw_image=cv2.flip(frame,1)
            frame,raw,hands,rejected=tracker.detect(raw_image.copy())
            now=time.monotonic()
            valid=(hands>0 if label==c.UNKNOWN else hands==required and rejected==0)
            if paused or now<ready:
                stable=None
                status="Paused" if paused else f"Prepare: {max(0,ready-now):.1f}s"
            elif not valid:
                stable=None
                if seq:
                    seq.clear(); frames.clear(); ready=now+c.NEXT_SEQUENCE_SECONDS
                status="Show required hands / retry"
            else:
                if stable is None: stable=now
                status="Hold starting position"
                if now-stable>=.5:
                    status="MOVE NOW" if mode=="dynamic" else "Collecting automatically"
                    if now-last>=interval:
                        last=now
                        if mode=="static":
                            stem=folder/uuid.uuid4().hex
                            if not cv2.imwrite(str(stem.with_suffix(".jpg")),raw_image):
                                raise IOError("Image save failed")
                            np.save(stem.with_suffix(".npy"),raw)
                            count+=1
                        else:
                            seq.append(raw.copy()); frames.append(raw_image.copy())
                            if len(seq)==c.SEQUENCE_LENGTH:
                                stem=folder/uuid.uuid4().hex
                                h,w=frames[0].shape[:2]
                                writer=cv2.VideoWriter(str(stem.with_suffix(".avi")),cv2.VideoWriter_fourcc(*"MJPG"),c.CAPTURE_FPS,(w,h))
                                try:
                                    if not writer.isOpened(): raise IOError("Video writer unavailable")
                                    for image in frames: writer.write(image)
                                finally: writer.release()
                                np.save(stem.with_suffix(".npy"),np.stack(seq))
                                count+=1; seq.clear(); frames.clear(); stable=None
                                ready=now+c.NEXT_SEQUENCE_SECONDS
            key=display("Hands-free collection",frame,[f"{args.profile} | {label} | {participant}",
                f"Saved {count}/{target} | Hands {hands} | Face rejects {rejected}",status,
                f"Frames {len(seq)}/{c.SEQUENCE_LENGTH}" if mode=="dynamic" else "Vary pose and distance", "P: pause/resume | Q: quit"],count/target)
            if key in (ord("q"),ord("Q")): break
            if key in (ord("p"),ord("P")):
                paused=not paused; stable=None; seq.clear(); frames.clear(); ready=now+3
        print(f"Saved {count} to {folder}")
    finally:
        if cap is not None: cap.release()
        tracker.close(); cv2.destroyAllWindows()

if __name__=="__main__": main()
