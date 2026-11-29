import keras
import numpy as np
from keras import layers


def build_lenet5(num_classes=14):
    # классическая lenet-5: 28x28 добиваем нулями до 32x32, tanh и average pooling как в статье
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Rescaling(1 / 255),
            layers.ZeroPadding2D(2),
            layers.Conv2D(6, 5, activation="tanh"),
            layers.AveragePooling2D(2),
            layers.Conv2D(16, 5, activation="tanh"),
            layers.AveragePooling2D(2),
            layers.Flatten(),
            layers.Dense(120, activation="tanh"),
            layers.Dense(84, activation="tanh"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="lenet5",
    )
    return _compile(model)


def build_simple_cnn(num_classes=14, dropout=0.3):
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Rescaling(1 / 255),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="simple_cnn",
    )
    return _compile(model)


def balanced_class_weight(y):
    # вес класса обратно пропорционален его частоте, как class_weight="balanced" в sklearn
    counts = np.bincount(y)
    present = np.nonzero(counts)[0]
    return {int(c): len(y) / (len(present) * counts[c]) for c in present}


def fit_cnn(model, x, y, x_val, y_val, epochs=8, batch_size=128, class_weight=None):
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    hist = model.fit(
        x[..., None],
        y,
        validation_data=(x_val[..., None], y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[stop],
        class_weight=class_weight,
        verbose=0,
    )
    return hist.history


def predict_classes(model, x, batch_size=512):
    return model.predict(x[..., None], batch_size=batch_size, verbose=0).argmax(axis=1)


def _compile(model):
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
