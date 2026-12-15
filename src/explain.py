"""Offline, class-specific TreeSHAP explanations for the Random Forest."""
import argparse
import json
import joblib
import numpy as np
from . import config as c
from .features import names

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",default="english")
    parser.add_argument("--features",choices=["coordinates","advanced","sign"],default=c.DEFAULT_FEATURES)
    parser.add_argument("--letter",help="Class ID to explain; defaults to first class")
    args=parser.parse_args()
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=c.model_dir(args.profile,"static","rf",args.features)
    meta=json.loads((root/"metadata.json").read_text())
    model=joblib.load(root/"model.pkl")
    with np.load(root/"shap_inputs.npz",allow_pickle=False) as saved:
        X=saved["X"]
        raw=saved["raw"] if "raw" in saved.files else None
        y=saved["y"]
    classes=list(model.classes_)
    label=args.letter.upper() if args.letter else classes[0]
    if label not in classes: parser.error("Unknown class ID")
    j=classes.index(label)
    values=shap.TreeExplainer(model).shap_values(X)
    vals=values[j] if isinstance(values,list) else np.asarray(values)[:,:,j]
    importance=np.abs(vals).mean(axis=0)
    feature_names=names(args.features)
    if len(feature_names)!=len(importance): raise ValueError("Feature names mismatch; retrain")
    order=np.argsort(importance)[-20:]
    fig,ax=plt.subplots(figsize=(10,7))
    ax.barh([feature_names[i] for i in order],importance[order])
    ax.set_xlabel("Mean absolute SHAP value"); ax.set_title(f"Random Forest | Class {label}")
    fig.tight_layout(); fig.savefig(root/("shap_"+label+".png"),dpi=180); plt.close(fig)
    (root/("shap_"+label+".json")).write_text(json.dumps(
        {feature_names[i]:float(importance[i]) for i in np.argsort(importance)[::-1]},indent=2))
    # Separate rule audit, not SHAP of the hybrid decision.
    if raw is not None and args.profile=="english" and args.features=="sign":
        from .rule_based_recognition import rule_scores,fuse
        weight=float(meta.get("rule_weight",0.))
        rul=[]
        subset=np.flatnonzero(y==label)
        for idx in subset:
            probs=model.predict_proba(X[idx:idx+1])[0]
            e=rule_scores(raw[idx],classes,"static")
            hybrid=fuse(probs,e,classes,weight)
            rul.append({"true_label":str(y[idx]),"ai_label":classes[int(probs.argmax())],
                        "hybrid_label":classes[int(hybrid.argmax())],
                        "ai_score_for_class":float(probs[j]),"rule_evidence_for_class":float(e[j]),
                        "hybrid_score_for_class":float(hybrid[j])})
        (root/("rule_audit_"+label+".json")).write_text(json.dumps({"rule_weight":weight,
            "note":"TreeSHAP explains RF only. Rule audit describes separate fusion.","samples":rul},indent=2))
    print("Saved class-specific SHAP report to",root)

if __name__=="__main__": main()
