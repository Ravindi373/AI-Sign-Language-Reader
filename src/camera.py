import cv2
import numpy as np
from . import config as c

def open_camera():
    cap=cv2.VideoCapture(c.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,c.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,c.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,c.CAPTURE_FPS)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable")
    return cap

def display(name,frame,lines,progress=0.):
    w=frame.shape[1]
    panel=np.zeros((len(lines)*30+35,w,3),np.uint8)
    for i,line in enumerate(lines):
        cv2.putText(panel,line,(10,23+30*i),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    y=len(lines)*30+5
    cv2.rectangle(panel,(10,y),(w-10,y+14),(65,65,65),-1)
    if progress>0: cv2.rectangle(panel,(10,y),(10+int((w-20)*min(progress,1)),y+14),(0,220,0),-1)
    cv2.imshow(name,np.vstack([panel,frame]))
    return cv2.waitKey(1)&255
