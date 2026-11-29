import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def split_dataset(df, seed=42, val=0.15, test=0.15):
    train, rest = train_test_split(df, test_size=val + test, stratify=df["label"], random_state=seed)
    valid, test_df = train_test_split(
        rest, test_size=test / (val + test), stratify=rest["label"], random_state=seed
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test_df.reset_index(drop=True)


def train_tfidf_logreg(texts, y, max_features=50_000):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=1000, C=4.0),
    )
    return model.fit(texts, y)


def top_logreg_words(model, k=15):
    vec, clf = model.steps[0][1], model.steps[-1][1]
    words = vec.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    return pd.DataFrame(
        {
            "человек": words[order[:k]],
            "вес_человек": coef[order[:k]].round(2),
            "ИИ": words[order[::-1][:k]],
            "вес_ИИ": coef[order[::-1][:k]].round(2),
        }
    )


def _string_input():
    return keras.Input(shape=(1,), dtype="string")


def _vectorizer(texts, max_tokens, **kwargs):
    vec = layers.TextVectorization(max_tokens=max_tokens, **kwargs)
    vec.adapt(tf.constant(list(texts)))
    return vec


def _finish(inp, x, name):
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name=name)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def build_avgpool_model(texts, max_tokens=20_000, seq_len=400, emb_dim=64):
    # самый простой вариант: эмбеддинги слов и среднее по тексту
    vec = _vectorizer(texts, max_tokens, output_sequence_length=seq_len)
    inp = _string_input()
    x = layers.Embedding(max_tokens, emb_dim)(vec(inp))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    return _finish(inp, x, "embedding_avgpool")


def build_conv1d_model(texts, max_tokens=20_000, seq_len=400, emb_dim=64, filters=128):
    # свёртка по словам ловит короткие фразы из 3-5 слов
    vec = _vectorizer(texts, max_tokens, output_sequence_length=seq_len)
    inp = _string_input()
    x = layers.Embedding(max_tokens, emb_dim)(vec(inp))
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(filters, 5, activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    return _finish(inp, x, "conv1d")


def build_tfidf_mlp(texts, max_tokens=20_000, hidden=64):
    vec = _vectorizer(texts, max_tokens, output_mode="tf_idf")
    inp = _string_input()
    x = layers.Dense(hidden, activation="relu")(vec(inp))
    x = layers.Dropout(0.4)(x)
    return _finish(inp, x, "tfidf_mlp")


def to_tensor(texts):
    return tf.constant(list(texts))[:, None]


def fit_text_model(model, train_texts, y_train, val_texts, y_val, epochs=10, batch_size=128):
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    return model.fit(
        to_tensor(train_texts),
        np.asarray(y_train, dtype="float32"),
        validation_data=(to_tensor(val_texts), np.asarray(y_val, dtype="float32")),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[stop],
        verbose=0,
    )


def predict_proba(model, texts, batch_size=512):
    # и для keras, и для sklearn-пайплайна возвращаем вероятность класса "ИИ"
    if hasattr(model, "predict_proba"):
        return model.predict_proba(list(texts))[:, 1]
    return model.predict(to_tensor(texts), batch_size=batch_size, verbose=0).ravel()


def binary_metrics(y_true, prob, threshold=0.5):
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
    }


# типографские знаки, которые в датасете ставит почти только ИИ
TYPOGRAPHY = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-"}
_TYPO_TABLE = str.maketrans(TYPOGRAPHY)


def ascii_typography(texts):
    # для проверки: не держится ли модель за ’ и — вместо слов
    return [str(t).translate(_TYPO_TABLE) for t in texts]


def has_typography(texts):
    return np.array([any(ch in TYPOGRAPHY for ch in str(t)) for t in texts])


def truncate_words(texts, n):
    return [" ".join(str(t).split()[:n]) for t in texts]


def metrics_by_length(y_true, prob, n_words, bins):
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(prob), "n": np.asarray(n_words)})
    df["bucket"] = pd.cut(df["n"], bins=bins)
    rows = []
    for bucket, part in df.groupby("bucket", observed=True):
        pred = (part["p"] >= 0.5).astype(int)
        rows.append({"длина": str(bucket), "текстов": len(part), "accuracy": (pred == part["y"]).mean()})
    return pd.DataFrame(rows)
