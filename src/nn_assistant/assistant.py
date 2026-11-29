from dataclasses import dataclass, field

import keras
import numpy as np

from nn_assistant import SYMBOLS
from nn_assistant.expression import ExpressionError, evaluate, format_number
from nn_assistant.images import normalize_input, to_mnist_format
from nn_assistant.segmentation import segment_symbols
from nn_assistant.text_models import predict_proba


@dataclass
class MathAnswer:
    expression: str
    value: object
    text: str
    confidences: list = field(default_factory=list)


class MathAssistant:
    def __init__(self, symbol_model, text_model=None, symbols=None):
        self.symbol_model = symbol_model
        self.text_model = text_model
        self.symbols = symbols or SYMBOLS

    def read_symbols(self, image):
        crops = segment_symbols(image)
        if not crops:
            return "", []
        batch = np.stack([to_mnist_format(c) for c in crops])[..., None]
        probs = self.symbol_model.predict(batch, verbose=0)
        ids = probs.argmax(axis=1)
        expr = "".join(self.symbols[i] for i in ids)
        return expr, probs.max(axis=1).round(3).tolist()

    def solve(self, image):
        expr, conf = self.read_symbols(normalize_input(image))
        if not expr:
            return MathAnswer("", None, "На картинке не нашёл ни одного символа", conf)
        try:
            value = evaluate(expr)
        except ExpressionError as err:
            return MathAnswer(expr, None, f"Распознал: {expr}, но посчитать не получилось ({err})", conf)
        return MathAnswer(expr, value, f"Распознал: {expr} = {format_number(value)}", conf)

    def check_text(self, text, threshold=0.5):
        if self.text_model is None:
            raise RuntimeError("модель для проверки текста не загружена")
        prob = float(predict_proba(self.text_model, [text])[0])
        who = "скорее написал ИИ" if prob >= threshold else "скорее написал человек"
        return {"prob_ai": round(prob, 3), "verdict": f"{who} (вероятность ИИ {prob:.0%})"}

    def handle(self, message):
        # одна точка входа: картинка -> считаем пример, строка -> проверяем текст
        if isinstance(message, np.ndarray):
            return self.solve(message).text
        if isinstance(message, str):
            return self.check_text(message)["verdict"]
        raise TypeError("ассистент понимает только картинку (numpy) или текст")


def score_expressions(assistant, images, truth):
    # проверка на готовых выражениях: где ошиблись — в нарезке, в символе или в ответе
    answers = [assistant.solve(img) for img in images]
    pairs = [(a.expression, t) for a, t in zip(answers, truth, strict=True)]
    chars = [c1 == c2 for e, t in pairs if len(e) == len(t) for c1, c2 in zip(e, t, strict=True)]
    right = [a.value is not None and a.value == evaluate(t) for a, t in zip(answers, truth, strict=True)]
    scores = {
        "сегментация верная": float(np.mean([len(e) == len(t) for e, t in pairs])),
        "символы": float(np.mean(chars)) if chars else 0.0,
        "выражение целиком": float(np.mean([e == t for e, t in pairs])),
        "ответ верный": float(np.mean(right)),
    }
    return scores, answers


def wilson_interval(successes, n, z=1.96):
    # 95 % интервал для доли. на маленьких выборках он честнее, чем p ± 2 сигмы
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # при 6 из 6 верх по формуле ровно 1, но во float выходит 0.9999999999999999, и усы на графике
    # уезжают в минус. крайние случаи задаём явно, остальное просто держим внутри [0, 1]
    lo = 0.0 if successes == 0 else max(0.0, float(center - half))
    hi = 1.0 if successes == n else min(1.0, float(center + half))
    return lo, hi


def save_for_inference(model, path):
    # состояние adam нужно только чтобы доучивать модель, а места занимает больше самих весов.
    # обёртка без compile сохраняется без оптимизатора, предсказания те же
    keras.Model(model.inputs, model.outputs, name=model.name).save(path)
    return path


def load_assistant(symbol_model_path, text_model_path=None):
    symbol_model = keras.saving.load_model(symbol_model_path)
    text_model = keras.saving.load_model(text_model_path) if text_model_path else None
    return MathAssistant(symbol_model, text_model)
