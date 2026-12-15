import json
import time
import joblib
import numpy as np
from . import config as c
from .features import frame_features, sequence_features
from .rule_based_recognition import rule_scores, fuse

def load(name,mode,algorithm,kind):
    root=c.model_dir(name,mode,algorithm,kind)
    if not (root/"metadata.json").exists(): return None
    meta=json.loads((root/"metadata.json").read_text())
    if meta["schema"]!=c.SCHEMA or meta["features"]!=kind:
        raise ValueError("Incompatible model schema; retrain with the matching dataset")
    if kind=="sign":
        if meta.get("feature_version")!=c.FEATURE_VERSION:
            raise ValueError("V3 feature version differs; retrain")
        if meta.get("rule_version")!=c.RULE_VERSION or meta.get("rule_settings")!={"contact_scale":c.RULE_CONTACT_SCALE,"min_ai":c.RULE_MIN_AI,"max_ai_gap":c.RULE_MAX_AI_GAP}:
            raise ValueError("V3 rule settings changed; retrain/calibrate")
    if mode=="dynamic" and meta["capture_fps"]!=c.CAPTURE_FPS:
        raise ValueError("Capture rate changed; match training FPS")
    if mode=="static": model=joblib.load(root/"model.pkl")
    else:
        import tensorflow as tf
        model=tf.keras.models.load_model(root/"model.keras",compile=False)
    return model,meta["classes"],float(meta.get("rule_weight",0.))

def main(profile="english",features=c.DEFAULT_FEATURES,dynamic_model="tcn",start_mode=None,no_rules=False):
    import cv2
    from .camera import open_camera,display
    from .hand_tracking import HandTracker
    p=c.profile(profile)
    models={}
    for m,alg in (("static","rf"),("dynamic",dynamic_model)):
        try:
            loaded=load(profile,m,alg,features)
            if loaded is not None: models[m]=loaded
        except Exception as e: print(f"{m} unavailable: {e}")
    if not models: raise RuntimeError("Train a model first (V3 default: python -m src.train)")
    mode=start_mode or ("static" if "static" in models else "dynamic")
    if mode not in models: raise RuntimeError(f"{mode} model unavailable")
    tracker=HandTracker(p.get("face_filter",False)); cap=None
    sentence=""; candidate=""; since=None; last_added=""
    stable=None; release=None; seq=[]; locked=False; last=-1e9
    frozen=("",0.,""); notice=""; notice_until=0.
    mapping=p.get("output",{})
    def append_text(text,label):
        output=mapping.get(label,label)
        # Multi-character outputs are treated as words.
        return text+(" " if len(output)>1 and text and not text.endswith(" ") else "")+output+(" " if len(output)>1 else "")
    try:
        cap=open_camera()
        cv2.namedWindow("AI Sign Language Reader V3",cv2.WINDOW_NORMAL)
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame,raw,hands,rejected=tracker.detect(cv2.flip(frame,1))
            now=time.monotonic(); label=""; confidence=0.; progress=0.; status="Show sign"
            model,classes,weight=models[mode]
            if no_rules: weight=0.
            detail=""
            if hands==0 or rejected:
                candidate=""; since=None; stable=None; seq.clear()
                if hands==0 and not rejected:
                    if release is None: release=now
                    if now-release>=c.RELEASE_SECONDS: locked=False; last_added=""; frozen=("",0.,"")
                else: release=None; status="Face-like detection rejected"
            else:
                release=None
                if mode=="static":
                    probs=model.predict_proba(frame_features(raw,features)[None,:])[0]
                    original=classes[int(probs.argmax())]
                    if weight>0:
                        evidence=rule_scores(raw,classes,"static")
                        probs=fuse(probs,evidence,classes,weight)
                    i=int(probs.argmax()); label=classes[i]; confidence=float(probs[i])
                    detail=f"AI: {original} | Final: {label} | Rule w: {weight:g}"
                    required=1 if label in p.get("single_hand",[]) else 2
                    if label==c.UNKNOWN or label not in p["static"] or hands!=required:
                        status="Unknown / incorrect hand count"; candidate=""; since=None
                    elif confidence<c.STATIC_CONFIDENCE:
                        status="Low confidence"; candidate=""; since=None
                    elif label==last_added:
                        status="Already added; change sign or lower hands"; progress=1.; candidate=""; since=None
                    else:
                        if candidate!=label or since is None: candidate=label; since=now
                        progress=min((now-since)/c.HOLD_SECONDS,1.)
                        status=f"Hold {label}: {max(0,c.HOLD_SECONDS-(now-since)):.1f}s"
                        if now-since>=c.HOLD_SECONDS:
                            sentence=append_text(sentence,label); last_added=label; candidate=""; since=None
                            status="Added "+label; print("Text:",sentence)
                elif locked:
                    label,confidence,status=frozen; status+=" | Lower hands"; progress=1.
                else:
                    # English H/J are two-handed. For custom profiles allow either
                    # count present in configured dynamic labels; validate prediction after capture.
                    counts={1 if x in p.get("single_hand",[]) else 2 for x in p["dynamic"]}
                    if hands not in counts:
                        stable=None; seq.clear(); status="Show required hands"
                    else:
                        if stable is None: stable=now
                        status="Hold starting position"
                        if now-stable>=.5:
                            if now-last>=1/c.CAPTURE_FPS: last=now; seq.append(raw.copy())
                            progress=len(seq)/c.SEQUENCE_LENGTH
                            status=f"MOVE NOW: {len(seq)}/{c.SEQUENCE_LENGTH}"
                            if len(seq)==c.SEQUENCE_LENGTH:
                                data=sequence_features(np.stack(seq),features)
                                probs=model(data[None,...],training=False).numpy()[0]
                                original=classes[int(probs.argmax())]
                                if weight>0:
                                    evidence=rule_scores(np.stack(seq),classes,"dynamic")
                                    probs=fuse(probs,evidence,classes,weight)
                                i=int(probs.argmax()); label=classes[i]; confidence=float(probs[i])
                                detail=f"AI: {original} | Final: {label} | Rule w: {weight:g}"
                                expected=1 if label in p.get("single_hand",[]) else 2
                                if label in p["dynamic"] and hands==expected and confidence>=c.DYNAMIC_CONFIDENCE:
                                    sentence=append_text(sentence,label); status="Added "+label; print("Text:",sentence)
                                else: status="Unknown / uncertain - retry"
                                frozen=(label,confidence,status); seq.clear(); locked=True
            # OpenCV's default font is ASCII only. Unicode mapping is printed in terminal.
            preview=sentence[-36:].encode("ascii","replace").decode()
            key=display("AI Sign Language Reader V3",frame,[f"Mode: {mode.upper()} | {profile} | Hands: {hands}",
                f"Sign: {label or '-'} | Score: {confidence:.1%}",detail or f"Rule weight: {weight:g}",f"Text: {preview}",
                notice if now<notice_until else status,"S: Static | D: Dynamic | SPACE: Space | B: Delete | C: Clear | Q: Quit"],progress)
            if key in (ord("q"),ord("Q")): break
            if key in (ord("s"),ord("S"),ord("d"),ord("D")):
                wanted="static" if key in (ord("s"),ord("S")) else "dynamic"
                if wanted not in models: notice=wanted+" model unavailable"; notice_until=now+3
                elif wanted!=mode:
                    mode=wanted; candidate=""; since=None; last_added=""; stable=None; release=None
                    seq.clear(); locked=False; frozen=("",0.,""); last=-1e9
            elif key==ord(" "): sentence+=" "
            elif key in (ord("b"),ord("B")): sentence=sentence[:-1]
            elif key in (ord("c"),ord("C")): sentence=""
            if cv2.getWindowProperty("AI Sign Language Reader V3",cv2.WND_PROP_VISIBLE)<1: break
    finally:
        if cap is not None: cap.release()
        tracker.close(); cv2.destroyAllWindows()
