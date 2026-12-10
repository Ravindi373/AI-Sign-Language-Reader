import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from .config import *
from .training_data import load_data, split

def main():
    X,y,g=load_data(STATIC_DIR,(FEATURE_SIZE,),STATIC_LETTERS)
    a,b=split(X,y,g)
    model=RandomForestClassifier(n_estimators=200,random_state=42,class_weight='balanced',n_jobs=-1)
    model.fit(X[a],y[a]); pred=model.predict(X[b])
    print(classification_report(y[b],pred,zero_division=0))
    joblib.dump(model,MODEL_DIR/'static_model.pkl')
    ConfusionMatrixDisplay.from_predictions(y[b],pred,xticks_rotation=90,cmap='Blues')
    plt.tight_layout(); plt.savefig(MODEL_DIR/'static_confusion_matrix.png',dpi=300); plt.close()

if __name__=='__main__': main()
