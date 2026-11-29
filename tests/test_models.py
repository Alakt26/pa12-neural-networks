import numpy as np
import pandas as pd
import pytest

from nn_assistant import cnn, text_models

TEXTS = [
    "the electoral college is a vital institution",
    "i dont like cars they are loud and smell bad",
    "in conclusion technology improves education",
    "my mom says i should go to bed early but i dont",
] * 6
LABELS = np.array([1, 0, 1, 0] * 6)


@pytest.mark.parametrize("builder", [cnn.build_lenet5, cnn.build_simple_cnn])
def test_cnn_builders(builder):
    model = builder(num_classes=14)
    x = np.random.default_rng(0).integers(0, 255, (8, 28, 28, 1)).astype("float32")
    y = np.arange(8) % 14
    model.fit(x, y, epochs=1, verbose=0)
    assert model.predict(x[:2], verbose=0).shape == (2, 14)


def test_fit_and_predict_classes():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, (16, 28, 28)).astype("uint8")
    y = np.arange(16) % 14
    model = cnn.build_lenet5()
    hist = cnn.fit_cnn(model, x, y, x[:4], y[:4], epochs=1, batch_size=8)
    assert "val_accuracy" in hist
    pred = cnn.predict_classes(model, x[:5])
    assert pred.shape == (5,) and pred.max() < 14


def test_split_dataset():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(100)], "label": [0, 1] * 50})
    train, val, test = text_models.split_dataset(df)
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    assert train["label"].mean() == 0.5


def test_tfidf_logreg_and_top_words():
    model = text_models.train_tfidf_logreg(TEXTS, LABELS)
    prob = text_models.predict_proba(model, TEXTS[:4])
    assert prob.shape == (4,)
    top = text_models.top_logreg_words(model, k=3)
    assert list(top.columns) == ["человек", "вес_человек", "ИИ", "вес_ИИ"]
    assert len(top) == 3


@pytest.mark.parametrize(
    "builder",
    [
        lambda t: text_models.build_avgpool_model(t, max_tokens=100, seq_len=12, emb_dim=4),
        lambda t: text_models.build_conv1d_model(t, max_tokens=100, seq_len=12, emb_dim=4, filters=4),
        lambda t: text_models.build_tfidf_mlp(t, max_tokens=100, hidden=4),
    ],
)
def test_keras_text_models(builder):
    model = builder(TEXTS)
    hist = text_models.fit_text_model(model, TEXTS, LABELS, TEXTS[:8], LABELS[:8], epochs=2, batch_size=8)
    assert "val_loss" in hist.history
    prob = text_models.predict_proba(model, TEXTS[:3])
    assert prob.shape == (3,) and ((prob >= 0) & (prob <= 1)).all()


def test_binary_metrics():
    m = text_models.binary_metrics([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.2])
    assert m["accuracy"] == 0.75 and m["precision"] == 1.0 and m["recall"] == 0.5
    assert m["roc_auc"] == 1.0


def test_truncate_and_length_metrics():
    assert text_models.truncate_words(["a b c d", "x"], 2) == ["a b", "x"]
    res = text_models.metrics_by_length([0, 1, 1, 0], [0.1, 0.9, 0.2, 0.8], [10, 15, 300, 400], [0, 100, 1000])
    assert res["accuracy"].tolist() == [1.0, 0.0]
    assert res["текстов"].tolist() == [2, 2]


def test_balanced_class_weight_and_fit(monkeypatch):
    assert cnn.balanced_class_weight(np.array([0, 0, 0, 2])) == {0: 4 / 6, 2: 2.0}
    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, (16, 28, 28)).astype("uint8")
    y = np.arange(16) % 14
    model = cnn.build_lenet5()
    seen = {}
    real_fit = model.fit

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(model, "fit", spy)
    weights = cnn.balanced_class_weight(y)
    hist = cnn.fit_cnn(model, x, y, x[:4], y[:4], epochs=1, batch_size=8, class_weight=weights)
    assert seen["class_weight"] == weights
    assert len(hist["loss"]) == 1
    cnn.fit_cnn(model, x, y, x[:4], y[:4], epochs=1, batch_size=8)
    assert seen["class_weight"] is None


def test_typography_helpers():
    texts = ["It’s “fine” — really", "plain text"]
    assert text_models.ascii_typography(texts) == ['It\'s "fine" - really', "plain text"]
    assert text_models.has_typography(texts).tolist() == [True, False]
