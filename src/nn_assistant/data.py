import hashlib
import io
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
AI_HUMAN_SLUG = "shanegerami/ai-vs-human-text"
HASY_SLUG = "guru001/hasyv2"

# архивы, на которых считались результаты в ноутбуках. если kaggle их обновит, будет предупреждение
KNOWN_SHA256 = {
    AI_HUMAN_SLUG: "1cb4ba66b364bd49a0212d4acb62f99304105ef6bec281b926f46b4f5a6e20ef",
    HASY_SLUG: "67e2571c2d533ed67361935d93cdbe26ceb44b2f22c7d90a88e0074f242219e4",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_kaggle(slug, dest, session=None):
    # публичные датасеты kaggle отдаёт без ключа, скачиваем один раз и дальше берём из кэша
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    http = session or requests
    part = dest.with_name(dest.name + ".part")
    try:
        with http.get(KAGGLE_URL.format(slug=slug), stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(part, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
        # вместо архива может прийти html со страницей ошибки
        if not zipfile.is_zipfile(part):
            raise ValueError(f"{slug}: скачался не zip-архив")
        expected = KNOWN_SHA256.get(slug)
        if expected and sha256_file(part) != expected:
            warnings.warn(f"{slug}: архив не тот, на котором считались результаты", stacklevel=2)
        part.rename(dest)
    finally:
        # недокачанный файл не оставляем, иначе в следующий раз он сойдёт за готовый
        part.unlink(missing_ok=True)
    return dest


def normalize_text(text):
    return " ".join(str(text).lower().split())


def text_words(text):
    return re.sub("[^a-z0-9]+", " ", str(text).lower()).split()


def dedup_key(text, n_words=50):
    # регистр, пунктуация и хвост не важны: копию почти всегда выдают первые 50 слов
    return " ".join(text_words(text)[:n_words])


def _md5(data):
    return hashlib.md5(data, usedforsecurity=False).digest()


def iter_text_chunks(zip_path, chunksize=50_000, member="AI_Human.csv"):
    # csv больше гигабайта, поэтому только кусками
    with zipfile.ZipFile(zip_path) as z, z.open(member) as f:
        yield from pd.read_csv(f, chunksize=chunksize)


def scan_text_stats(zip_path, chunksize=50_000):
    seen = {"exact": set(), "normalized": set(), "key": set()}
    dups = dict.fromkeys(seen, 0)
    parts = []
    for chunk in iter_text_chunks(zip_path, chunksize):
        chunk = chunk.dropna(subset=["text"])
        for text in chunk["text"]:
            for kind, value in (
                ("exact", text),
                ("normalized", normalize_text(text)),
                ("key", dedup_key(text)),
            ):
                h = _md5(value.encode())
                dups[kind] += h in seen[kind]
                seen[kind].add(h)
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
        "duplicates_exact": dups["exact"],
        "duplicates_normalized": dups["normalized"],
        "duplicates_key": dups["key"],
        "lengths": lengths,
    }


def _shingles(docs, n):
    vec = HashingVectorizer(
        analyzer="word",
        ngram_range=(n, n),
        n_features=2**24,
        token_pattern=r"\S+",
        lowercase=False,
        alternate_sign=False,
        norm=None,
    )
    return (vec.transform(docs) > 0).astype(np.float32).tocsr()


def _similar_pairs(x, min_share, max_df, block=20_000):
    # пары текстов, у которых совпадает заметная доля шинглов.
    # частые шинглы (цитаты из задания, шаблонные фразы) не считаем, иначе свяжется всё со всем.
    # долю берём от большего текста: короткий текст с цитатой иначе «копирует» все длинные
    per_doc = np.diff(x.indptr)
    df = np.diff(x.tocsc().indptr)
    rare = x[:, np.nonzero((df >= 2) & (df <= max_df))[0]].tocsr()
    rows, cols = [np.empty(0, int)], [np.empty(0, int)]
    for start in range(0, rare.shape[0], block):
        prod = (rare[start : start + block] @ rare.T).tocoo()
        r = prod.row + start
        share = prod.data / np.maximum(per_doc[r], per_doc[prod.col]).clip(min=1)
        keep = (prod.col > r) & (share >= min_share)
        rows.append(r[keep])
        cols.append(prod.col[keep])
    return np.concatenate(rows), np.concatenate(cols)


def near_duplicate_groups(texts, min_share=0.2, max_df=200):
    # одно эссе лежит в датасете в нескольких вариантах: с опечатками, заменёнными словами и буквами.
    # сравниваю по двум отпечаткам: 8 слов подряд и длины 12 слов подряд (замена буквы длину слова
    # не меняет). тексты, связанные хотя бы через один, считаю одной группой
    words = [text_words(t) for t in texts]
    as_words = [" ".join(w) for w in words]
    as_lengths = [" ".join(chr(97 + min(len(t), 25)) for t in w) for w in words]
    rows, cols = [], []
    for x in (_shingles(as_words, 8), _shingles(as_lengths, 12)):
        r, c = _similar_pairs(x, min_share, max_df)
        rows.append(r)
        cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(words), len(words)))
    return connected_components(graph, directed=False)[1]


def twins_in_train(train_texts, *other_parts):
    # для каждой из остальных частей: у каких текстов есть почти-копия в train
    parts = [list(train_texts), *map(list, other_parts)]
    groups = near_duplicate_groups([t for p in parts for t in p])
    part_id = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    in_train = np.unique(groups[part_id == 0])
    return [np.isin(groups[part_id == k], in_train) for k in range(1, len(parts))]


def load_text_sample(zip_path, per_class, seed=42, keep_frac=0.25, min_words=20, chunksize=50_000):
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
    info = {"pool": len(df)}
    # дубли выкидываем до разбиения, иначе одно эссе попадёт и в train, и в test.
    # сначала дешёвый ключ, потом поиск почти-копий
    df = df.loc[~df["text"].map(dedup_key).duplicated()].reset_index(drop=True)
    info["after_key"] = len(df)
    group = pd.Series(near_duplicate_groups(df["text"].tolist()))
    # если в группе есть и «человек», и «ИИ», непонятно, чему верить, такие группы не берём
    mixed = (df.groupby(group)["label"].transform("nunique") > 1).to_numpy()
    info["groups"] = int(group.nunique())
    info["mixed_groups"] = int(group[mixed].nunique())
    df = df.loc[~group.duplicated().to_numpy() & ~mixed]
    out = []
    for label in (0, 1):
        part = df[df["label"] == label]
        if len(part) < per_class:
            raise ValueError(f"класса {label} набралось только {len(part)}, увеличь keep_frac")
        out.append(part.sample(per_class, random_state=seed))
    sample = pd.concat(out).sample(frac=1, random_state=seed).reset_index(drop=True)
    return sample, info


def load_hasy(zip_path, latex_symbols):
    with zipfile.ZipFile(zip_path) as z:
        with z.open("hasy-data-labels.csv") as f:
            labels = pd.read_csv(f)
        labels = labels[labels["latex"].isin(latex_symbols)].reset_index(drop=True)
        images = []
        for p in labels["path"]:
            with z.open(p) as f:
                images.append(np.array(Image.open(io.BytesIO(f.read())).convert("L")))
    return np.stack(images), labels


def drop_duplicate_images(images, labels, label_col="latex"):
    # одинаковые картинки оставляем по одной, иначе копия может попасть и в train, и в test.
    # если у одинаковых картинок разные метки, выкидываем все
    md5 = pd.Series([_md5(a.tobytes()) for a in images])
    conflict = (labels[label_col].groupby(md5.to_numpy()).transform("nunique") > 1).to_numpy()
    keep = ~md5.duplicated().to_numpy() & ~conflict
    return images[keep], labels[keep].reset_index(drop=True)


def _pick_fold(idx, y, groups, seed, n_splits):
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    total = np.bincount(y[idx])
    present = total > 0

    def badness(part):
        share = np.bincount(y[part], minlength=len(total))[present] / total[present]
        return float(((share - 1 / n_splits) ** 2).sum())

    options = [(idx[a], idx[b]) for a, b in folds.split(idx, y[idx], groups[idx])]
    return min(options, key=lambda fold: badness(fold[1]))


def split_by_author(y, groups, seed=42, n_splits=5):
    # train / val / test без общих авторов. stratifiedgroupkfold даёт n_splits вариантов теста,
    # беру тот, где доля каждого класса ближе всего к 1/n_splits. в hasy почти все × и ÷ нарисовал
    # один человек, и если он целиком уйдёт в test, учиться будет не на чем
    y, groups = np.asarray(y), np.asarray(groups)
    rest, test = _pick_fold(np.arange(len(y)), y, groups, seed, n_splits)
    train, val = _pick_fold(rest, y, groups, seed, n_splits)
    return train, val, test
