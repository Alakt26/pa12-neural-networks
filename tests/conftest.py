import io
import os
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def text_zip(tmp_path):
    # маленькая копия AI_Human.csv: дубль, пустой текст и слишком короткий текст
    long_h = "i think that cars are bad for the city and people should walk more often " * 3
    long_ai = "in conclusion the electoral college remains a vital part of democracy today " * 3
    rows = []
    for i in range(30):
        rows.append({"text": f"{long_h} number {i}", "generated": 0.0})
        rows.append({"text": f"{long_ai} item {i}", "generated": 1.0})
    rows.append({"text": f"{long_h} number 0", "generated": 0.0})
    rows.append({"text": "too short", "generated": 1.0})
    rows.append({"text": None, "generated": 1.0})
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
    img = np.full((32, 32), 255, np.uint8)
    img[15:17, 4:28] = 0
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
        for p, *_ in rows:
            z.writestr(p, _png(img))
    return path
