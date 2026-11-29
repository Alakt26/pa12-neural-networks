import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
AI_HUMAN_SLUG = "shanegerami/ai-vs-human-text"
HASY_SLUG = "guru001/hasyv2"


def download_kaggle(slug, dest, session=None):
    # публичные датасеты kaggle отдаёт без ключа, скачиваем один раз и дальше берём из кэша
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    http = session or requests
    part = dest.with_name(dest.name + ".part")
    with http.get(KAGGLE_URL.format(slug=slug), stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(part, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    part.rename(dest)
    return dest


def normalize_text(text):
    return " ".join(str(text).lower().split())


def iter_text_chunks(zip_path, chunksize=50_000, member="AI_Human.csv"):
    # csv больше гигабайта, поэтому только кусками
    with zipfile.ZipFile(zip_path) as z, z.open(member) as f:
        yield from pd.read_csv(f, chunksize=chunksize)


def scan_text_stats(zip_path, chunksize=50_000):
    seen_raw, seen_norm = set(), set()
    dup_raw = dup_norm = 0
    parts = []
    for chunk in iter_text_chunks(zip_path, chunksize):
        chunk = chunk.dropna(subset=["text"])
        for text in chunk["text"]:
            h = hashlib.md5(text.encode()).digest()
            hn = hashlib.md5(normalize_text(text).encode()).digest()
            dup_raw += h in seen_raw
            dup_norm += hn in seen_norm
            seen_raw.add(h)
            seen_norm.add(hn)
        parts.append(
            pd.DataFrame(
                {
                    "label": chunk["generated"].astype(int).to_numpy(),
                    "n_words": chunk["text"].str.split().str.len().to_numpy(),
                }
            )
        )
    lengths = pd.concat(parts, ignore_index=True)
    return {
        "n_rows": len(lengths),
        "class_counts": lengths["label"].value_counts().sort_index().to_dict(),
        "duplicates_exact": dup_raw,
        "duplicates_normalized": dup_norm,
        "lengths": lengths,
    }


def load_text_sample(zip_path, per_class, seed=42, keep_frac=0.2, min_words=20, chunksize=50_000):
    # сначала берём случайную долю каждого куска, потом чистим и балансируем
    rng = np.random.default_rng(seed)
    kept = []
    for chunk in iter_text_chunks(zip_path, chunksize):
        mask = rng.random(len(chunk)) < keep_frac
        kept.append(chunk.loc[mask, ["text", "generated"]])
    df = pd.concat(kept, ignore_index=True).dropna(subset=["text"])
    df["label"] = df.pop("generated").astype(int)
    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"] >= min_words]
    # дубли выкидываем до разбиения, иначе одинаковый текст попадёт и в train, и в test
    df = df.loc[~df["text"].map(normalize_text).duplicated()]
    out = []
    for label in (0, 1):
        part = df[df["label"] == label]
        if len(part) < per_class:
            raise ValueError(f"класса {label} набралось только {len(part)}, увеличь keep_frac")
        out.append(part.sample(per_class, random_state=seed))
    return pd.concat(out).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_hasy(zip_path, latex_symbols):
    with zipfile.ZipFile(zip_path) as z:
        labels = pd.read_csv(z.open("hasy-data-labels.csv"))
        labels = labels[labels["latex"].isin(latex_symbols)].reset_index(drop=True)
        images = np.stack(
            [np.array(Image.open(io.BytesIO(z.read(p))).convert("L")) for p in labels["path"]]
        )
    return images, labels
