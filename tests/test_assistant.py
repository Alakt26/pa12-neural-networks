import keras
import numpy as np
import pytest

from nn_assistant import SYMBOL_TO_ID, SYMBOLS
from nn_assistant.assistant import (
    MathAssistant,
    load_assistant,
    save_for_inference,
    score_expressions,
    wilson_interval,
)
from nn_assistant.cnn import build_lenet5
from nn_assistant.segmentation import compose_expression


class ScriptedModel:
    # «модель», которая по очереди отвечает заранее заданными символами
    def __init__(self, answer):
        self.answer = answer

    def predict(self, batch, verbose=0):
        assert batch.shape[1:] == (28, 28, 1)
        probs = np.zeros((len(batch), len(SYMBOLS)))
        for i, ch in enumerate(self.answer[: len(batch)]):
            probs[i, SYMBOL_TO_ID[ch]] = 0.9
        return probs


class TextStub:
    def __init__(self, prob):
        self.prob = prob

    def predict_proba(self, texts):
        return np.array([[1 - self.prob, self.prob]] * len(texts))


def _tile():
    t = np.zeros((28, 28), np.uint8)
    t[6:22, 10:16] = 255
    return t


def _image(n, rng):
    return compose_expression([_tile()] * n, rng)


def test_solve_ok(rng):
    bot = MathAssistant(ScriptedModel("7+3×2"))
    ans = bot.solve(_image(5, rng))
    assert ans.expression == "7+3×2" and ans.value == 13
    assert ans.text == "Распознал: 7+3×2 = 13"
    assert ans.confidences == [0.9] * 5


def test_solve_empty_image():
    ans = MathAssistant(ScriptedModel("")).solve(np.zeros((36, 50), np.uint8))
    assert ans.expression == "" and ans.value is None and "не нашёл" in ans.text


def test_solve_bad_expression(rng):
    ans = MathAssistant(ScriptedModel("5÷0")).solve(_image(3, rng))
    assert ans.value is None and "деление на ноль" in ans.text


def test_check_text_and_handle(rng):
    with pytest.raises(RuntimeError):
        MathAssistant(ScriptedModel("")).check_text("hi")
    ai = MathAssistant(ScriptedModel("1+1"), TextStub(0.93))
    assert ai.check_text("text")["prob_ai"] == 0.93
    assert ai.handle("text").startswith("скорее написал ИИ")
    assert ai.handle(_image(3, rng)) == "Распознал: 1+1 = 2"
    human = MathAssistant(ScriptedModel(""), TextStub(0.1))
    assert human.handle("text").startswith("скорее написал человек")
    with pytest.raises(TypeError):
        ai.handle(42)


def test_score_expressions(rng):
    bot = MathAssistant(ScriptedModel("1+2"))
    scores, answers = score_expressions(bot, [_image(3, rng), _image(3, rng)], ["1+2", "1×2"])
    assert scores["сегментация верная"] == 1.0 and scores["символы"] == 5 / 6
    assert scores["выражение целиком"] == 0.5 and scores["ответ верный"] == 0.5
    assert len(answers) == 2
    # нарезка не совпала по длине ни разу — посимвольную точность считать не из чего
    scores, _ = score_expressions(bot, [_image(3, rng)], ["12+3"])
    assert scores["символы"] == 0.0 and scores["сегментация верная"] == 0.0


def test_load_assistant(tmp_path):
    inp = keras.Input(shape=(28, 28, 1))
    out = keras.layers.Dense(len(SYMBOLS), activation="softmax")(keras.layers.Flatten()(inp))
    keras.Model(inp, out).save(tmp_path / "cnn.keras")
    txt_in = keras.Input(shape=(1,), dtype="string")
    vec = keras.layers.TextVectorization(max_tokens=10, output_mode="multi_hot")
    vec.adapt(["a b c"])
    keras.Model(txt_in, keras.layers.Dense(1, activation="sigmoid")(vec(txt_in))).save(tmp_path / "text.keras")
    only_cnn = load_assistant(tmp_path / "cnn.keras")
    assert only_cnn.text_model is None
    full = load_assistant(tmp_path / "cnn.keras", tmp_path / "text.keras")
    assert 0 <= full.check_text("a b")["prob_ai"] <= 1


def test_solve_black_on_white_rgb(rng):
    # тёмные символы на чисто белом фоне, три канала (скан или скриншот; фото с серым фоном не тянем)
    img = 255 - _image(3, rng)
    rgb = np.repeat(img[..., None], 3, axis=2)
    ans = MathAssistant(ScriptedModel("1+2")).solve(rgb)
    assert ans.text == "Распознал: 1+2 = 3"


def test_wilson_interval():
    lo, hi = wilson_interval(9, 10)
    assert round(lo, 3) == 0.596 and round(hi, 3) == 0.982
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(6, 6)[1] == 1.0
    assert wilson_interval(0, 11)[0] == 0.0


def test_save_for_inference_drops_optimizer(tmp_path):
    inp = keras.Input(shape=(28, 28, 1))
    out = keras.layers.Dense(len(SYMBOLS), activation="softmax")(keras.layers.Flatten()(inp))
    model = keras.Model(inp, out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    x = np.random.default_rng(0).random((8, 28, 28, 1)).astype("float32")
    model.fit(x, np.arange(8), epochs=1, verbose=0)
    model.save(tmp_path / "full.keras")
    save_for_inference(model, tmp_path / "light.keras")
    assert (tmp_path / "light.keras").stat().st_size < (tmp_path / "full.keras").stat().st_size / 2
    light = keras.saving.load_model(tmp_path / "light.keras")
    assert np.allclose(light.predict(x, verbose=0), model.predict(x, verbose=0))
    assert getattr(light, "optimizer", None) is None


def test_save_for_inference_sequential(tmp_path):
    model = build_lenet5()
    x = np.random.default_rng(1).integers(0, 255, (8, 28, 28, 1)).astype("float32")
    model.fit(x, np.arange(8), epochs=1, verbose=0)
    save_for_inference(model, tmp_path / "lenet.keras")
    light = keras.saving.load_model(tmp_path / "lenet.keras")
    assert getattr(light, "optimizer", None) is None
    assert np.allclose(light.predict(x, verbose=0), model.predict(x, verbose=0))
