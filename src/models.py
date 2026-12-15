def temporal_model(shape, nclasses, algorithm):
    import tensorflow as tf
    L=tf.keras.layers
    inputs=L.Input(shape=shape)
    if algorithm=="lstm":
        x=L.LSTM(64,return_sequences=True)(inputs)
        x=L.Dropout(.25)(x)
        x=L.LSTM(64)(x)
    elif algorithm=="tcn":
        x=inputs
        for dilation in (1,2,4,8):
            skip=L.Conv1D(64,1,padding="same")(x)
            z=L.Conv1D(64,3,padding="causal",dilation_rate=dilation,activation="relu")(x)
            z=L.Dropout(.15)(z)
            z=L.Conv1D(64,3,padding="causal",dilation_rate=dilation)(z)
            x=L.Activation("relu")(L.Add()([skip,z]))
        x=L.GlobalAveragePooling1D()(x)
    else: raise ValueError(algorithm)
    x=L.Dense(64,activation="relu")(x)
    x=L.Dropout(.25)(x)
    model=tf.keras.Model(inputs,L.Dense(nclasses,activation="softmax")(x))
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model
