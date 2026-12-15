def main():
    import cv2
    from .camera import open_camera,display
    from .hand_tracking import HandTracker
    tracker=HandTracker(); cap=None
    try:
        cap=open_camera()
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame,raw,hands,rejected=tracker.detect(cv2.flip(frame,1))
            if display("Camera test",frame,[f"Hands: {hands} | Face rejects: {rejected}",f"Raw features: {len(raw)}","Q: Quit"]) in (ord("q"),ord("Q")): break
    finally:
        if cap is not None: cap.release()
        tracker.close(); cv2.destroyAllWindows()
if __name__=="__main__": main()
