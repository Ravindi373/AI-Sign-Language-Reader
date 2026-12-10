import numpy as np
import joblib
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from .config import *
from .training_data import load_data, split

def main():
    tf.keras.utils.set_random_seed(42)
    X,y,g=load_data(DYNAMIC_DIR,(SEQUENCE_LENGTH,FEATURE_SIZE),DYNAMIC_LETTERS)
    encoder=LabelEncoder(); y=encoder.fit_transform(y)
    a,test=split(X,y,g); tr,va=split(X[a],y[a],g[a]); train,val=a[tr],a[va]
    model=tf.keras.Sequential([tf.keras.layers.Input((SEQUENCE_LENGTH,FEATURE_SIZE)),tf.keras.layers.LSTM(64,return_sequences=True),tf.keras.layers.Dropout(.3),tf.keras.layers.LSTM(64),tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dense(len(encoder.classes_),activation='softmax')])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    model.fit(X[train],y[train],validation_data=(X[val],y[val]),epochs=100,batch_size=32,callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True)])
    pred=model.predict(X[test]).argmax(axis=1)
    print(classification_report(y[test],pred,labels=np.arange(len(encoder.classes_)),target_names=encoder.classes_,zero_division=0))
    model.save(MODEL_DIR/'dynamic_model.keras')
    joblib.dump(encoder,MODEL_DIR/'dynamic_labels.pkl')

if __name__=='__main__': main()
