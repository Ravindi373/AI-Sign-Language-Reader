import argparse
import json
import time
import joblib
import numpy as np
from . import config as c
from .features import frame_features, sequence_features, names
from .training_data import load_data,split
from .rule_based_recognition import rule_scores, fuse, choose_weight

def train(name,mode,algorithm,kind,demo,epochs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report,ConfusionMatrixDisplay,accuracy_score,f1_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p=c.profile(name)
    raw,y,g=load_data(name,mode,p)
    a,v,t,policy=split(y,g,demo)
    print("Split:",policy,"sizes:",len(a),len(v),len(t))
    print("Groups:",[sorted(set(g[i])) for i in (a,v,t)])
    f=frame_features if mode=="static" else sequence_features
    X=np.stack([f(r,kind) for r in raw])
    classes=sorted(set(y))
    labels=np.asarray(classes)
    out=c.model_dir(name,mode,algorithm,kind)
    out.mkdir(parents=True,exist_ok=True)
    (out/"metadata.json").unlink(missing_ok=True)
    start=time.perf_counter()
    if mode=="static":
        model=RandomForestClassifier(n_estimators=250,class_weight="balanced",random_state=42,n_jobs=-1)
        model.fit(X[a],y[a])
        elapsed=time.perf_counter()-start
        pv=model.predict_proba(X[v])
        start=time.perf_counter()
        pt=model.predict_proba(X[t])
        latency=(time.perf_counter()-start)/len(t)*1000
        if list(model.classes_)!=classes: raise RuntimeError("Class order mismatch")
        joblib.dump(model,out/"model.pkl")
        rng=np.random.default_rng(42)
        # Include at least one held-out example per class, then fill remaining budget.
        chosen=[int(rng.choice(t[y[t]==label])) for label in classes]
        more=np.setdiff1d(t,chosen)
        if len(more): chosen+=list(rng.choice(more,min(len(more),max(0,128-len(chosen))),replace=False))
        np.savez_compressed(out/"shap_inputs.npz",X=X[chosen],y=y[chosen],raw=raw[chosen])
    else:
        import tensorflow as tf
        from sklearn.utils.class_weight import compute_class_weight
        from .models import temporal_model
        tf.keras.utils.set_random_seed(42)
        encoded=np.array([classes.index(k) for k in y])
        model=temporal_model(X.shape[1:],len(classes),algorithm)
        weights=compute_class_weight("balanced",classes=np.arange(len(classes)),y=encoded[a])
        history=model.fit(X[a],encoded[a],validation_data=(X[v],encoded[v]),epochs=epochs,batch_size=32,
            class_weight=dict(enumerate(weights)),callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",patience=10,restore_best_weights=True)])
        elapsed=time.perf_counter()-start
        pv=model.predict(X[v],verbose=0)
        start=time.perf_counter()
        pt=model.predict(X[t],verbose=0)
        latency=(time.perf_counter()-start)/len(t)*1000
        (out/"history.json").write_text(json.dumps(history.history,indent=2))
        model.save(out/"model.keras")
        restored=tf.keras.models.load_model(out/"model.keras",compile=False)
        np.testing.assert_allclose(model(X[t[:1]],training=False).numpy(),
            restored(X[t[:1]],training=False).numpy(),rtol=1e-4,atol=1e-5)
    pure=labels[pt.argmax(axis=1)]
    weight=0.; validation_f1=None
    # Rules apply only to the user's supplied English reference. Other profiles remain AI only.
    if name=="english" and kind=="sign":
        print("Calibrating soft rule weight on validation samples ...")
        rv=np.stack([rule_scores(raw[i],classes,mode) for i in v])
        weight,validation_f1=choose_weight(pv,rv,classes,y[v])
        if weight>0:
            rt=np.stack([rule_scores(raw[i],classes,mode) for i in t])
            hybrid=np.stack([fuse(prob,r,classes,weight) for prob,r in zip(pt,rt)])
        else: hybrid=pt
    else: hybrid=pt
    pred=labels[hybrid.argmax(axis=1)]
    report=classification_report(y[t],pred,labels=classes,zero_division=0,output_dict=True)
    print(classification_report(y[t],pred,labels=classes,zero_division=0))
    print("AI-only macro F1:",f1_score(y[t],pure,average="macro",zero_division=0),
          "| Chosen rule weight:",weight)
    metrics={"accuracy":accuracy_score(y[t],pred),"macro_f1":f1_score(y[t],pred,average="macro",zero_division=0),
             "ai_only_accuracy":accuracy_score(y[t],pure),"ai_only_macro_f1":f1_score(y[t],pure,average="macro",zero_division=0),
             "training_seconds":elapsed,"batch_prediction_ms_per_sample":latency,
             "rule_weight":weight,"validation_macro_f1":validation_f1,
             "evaluation_note":"Closed-set argmax comparison; live hand-count, confidence and hold-time rejection not measured.",
             "split_policy":policy,"sizes":[len(a),len(v),len(t)],
             "participants":[sorted(set(g[i])) for i in (a,v,t)],"classification_report":report}
    (out/"evaluation.json").write_text(json.dumps(metrics,indent=2))
    for suffix,values in (("",pred),("_ai_only",pure)):
        fig,ax=plt.subplots(figsize=(12,10))
        ConfusionMatrixDisplay.from_predictions(y[t],values,labels=classes,ax=ax,xticks_rotation=90,cmap="Blues",colorbar=False)
        fig.tight_layout(); fig.savefig(out/("confusion_matrix"+suffix+".png"),dpi=150); plt.close(fig)
    metadata={"schema":c.SCHEMA,"profile":name,"mode":mode,"algorithm":algorithm,"features":kind,
              "input_shape":list(X.shape[1:]),"classes":classes,"capture_fps":c.CAPTURE_FPS,
              "feature_version":c.FEATURE_VERSION if kind=="sign" else "v2",
              "rule_version":c.RULE_VERSION,"rule_weight":weight,
              "rule_settings":{"contact_scale":c.RULE_CONTACT_SCALE,"min_ai":c.RULE_MIN_AI,"max_ai_gap":c.RULE_MAX_AI_GAP}}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print("Saved model and evaluation:",out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",default="english")
    parser.add_argument("--mode",choices=["static","dynamic","both"],default="both")
    parser.add_argument("--features",choices=["coordinates","advanced","sign"],default=c.DEFAULT_FEATURES)
    parser.add_argument("--dynamic-model",choices=["tcn","lstm"],default="tcn")
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--epochs",type=int,default=100)
    args=parser.parse_args()
    if args.epochs<1: parser.error("epochs must be positive")
    if args.mode in ("static","both"): train(args.profile,"static","rf",args.features,args.demo,args.epochs)
    if args.mode in ("dynamic","both"): train(args.profile,"dynamic",args.dynamic_model,args.features,args.demo,args.epochs)

if __name__=="__main__": main()
