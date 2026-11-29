import io
import os
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from textgen import noisy_copy, random_texts  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def text_zip(tmp_path):
    # маленькая копия AI_Human.csv с дублями, почти-копиями, пустым и слишком коротким текстом
    gen = np.random.default_rng(1)
    human, ai = random_texts(gen, 30), random_texts(gen, 30)
    rows = [{"text": t, "generated": 0.0} for t in human]
    rows += [{"text": t, "generated": 1.0} for t in ai]
    rows += [
        {"text": ", ".join(human[0].upper().split()) + " and a new tail", "generated": 0.0},
        {"text": noisy_copy(human[1]), "generated": 0.0},
        {"text": noisy_copy(ai[3]), "generated": 0.0},  # тот же текст, но с меткой «человек»
        {"text": human[5], "generated": 0.0},
        {"text": "too short", "generated": 1.0},
        {"text": None, "generated": 1.0},
    ]
    path = tmp_path / "ai.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("AI_Human.csv", pd.DataFrame(rows).to_csv(index=False))
    return path


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def hasy_zip(tmp_path):
    rows = [
        ("hasy-data/v2-00000.png", 1, "-", 1),
        ("hasy-data/v2-00001.png", 2, "A", 1),
        ("hasy-data/v2-00002.png", 3, "\\times", 2),
    ]
    path = tmp_path / "hasy.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "hasy-data-labels.csv",
            pd.DataFrame(rows, columns=["path", "symbol_id", "latex", "user_id"]).to_csv(index=False),
        )
        for k, (p, *_) in enumerate(rows):
            img = np.full((32, 32), 255, np.uint8)
            img[15:17, 4 + k : 28] = 0
            z.writestr(p, _png(img))
    return path
