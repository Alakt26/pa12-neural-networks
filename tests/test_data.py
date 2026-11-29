import hashlib
import io
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
from textgen import noisy_copy, random_texts

from nn_assistant import data
from nn_assistant.text_models import split_dataset


def _zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "hello")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, chunks, fail=None):
        self.chunks = chunks
        self.fail = fail
        self.checked = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        self.checked = True

    def iter_content(self, size):
        yield from self.chunks
        if self.fail:
            raise self.fail  # связь оборвалась посреди загрузки


class FakeSession:
    def __init__(self, chunks, fail=None):
        self.chunks, self.fail = chunks, fail
        self.urls, self.responses = [], []

    def get(self, url, **kwargs):
        self.urls.append(url)
        self.responses.append(FakeResponse(self.chunks, self.fail))
        return self.responses[-1]


def test_download_kaggle_downloads_once(tmp_path):
    payload = _zip_bytes()
    session = FakeSession([payload[:10], payload[10:]])
    dest = tmp_path / "sub" / "ds.zip"
    assert data.download_kaggle("owner/slug", dest, session=session) == dest
    assert dest.read_bytes() == payload
    assert session.urls == ["https://www.kaggle.com/api/v1/datasets/download/owner/slug"]
    assert session.responses[0].checked
    assert not (tmp_path / "sub" / "ds.zip.part").exists()
    # второй раз берём из кэша, в сеть не ходим
    data.download_kaggle("owner/slug", dest, session=session)
    assert len(session.urls) == 1


def test_download_kaggle_rejects_html(tmp_path):
    dest = tmp_path / "ds.zip"
    with pytest.raises(ValueError, match="не zip"):
        data.download_kaggle("owner/slug", dest, session=FakeSession([b"<html>rate limit</html>"]))
    assert not dest.exists() and not (tmp_path / "ds.zip.part").exists()


def test_download_kaggle_cleans_part_on_error(tmp_path):
    session = FakeSession([b"half of the file"], fail=ConnectionError("reset"))
    with pytest.raises(ConnectionError):
        data.download_kaggle("owner/slug", tmp_path / "ds.zip", session=session)
    assert list(tmp_path.iterdir()) == []


def test_download_kaggle_checks_sha256(tmp_path, monkeypatch):
    payload = _zip_bytes()
    monkeypatch.setitem(data.KNOWN_SHA256, "owner/slug", "0" * 64)
    with pytest.warns(UserWarning, match="не тот"):
        data.download_kaggle("owner/slug", tmp_path / "a.zip", session=FakeSession([payload]))
    monkeypatch.setitem(data.KNOWN_SHA256, "owner/slug", hashlib.sha256(payload).hexdigest())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data.download_kaggle("owner/slug", tmp_path / "b.zip", session=FakeSession([payload]))
    assert data.sha256_file(tmp_path / "b.zip") == hashlib.sha256(payload).hexdigest()


def test_normalize_text_and_keys():
    assert data.normalize_text("  Hello\n\nWORLD  ") == "hello world"
    assert data.text_words("It's 2 CARS!") == ["it", "s", "2", "cars"]
    base = " ".join(f"w{i}" for i in range(60))
    variant = ", ".join(base.upper().split()) + " and a new tail"
    assert data.dedup_key(base) == data.dedup_key(variant)
    assert data.dedup_key(base, n_words=3) == "w0 w1 w2"


def test_near_duplicate_groups(rng):
    a, b = random_texts(rng, 2)
    groups = data.near_duplicate_groups([a, noisy_copy(a), b, b.upper() + "!", "short text"])
    assert groups[0] == groups[1] and groups[2] == groups[3]
    assert len({groups[0], groups[2], groups[4]}) == 3


def test_twins_in_train(rng):
    a, b, c = random_texts(rng, 3)
    val, test = data.twins_in_train([a, b], [noisy_copy(a), c], [c])
    assert val.tolist() == [True, False] and test.tolist() == [False]


def test_short_text_with_quote_is_not_a_copy(rng):
    # короткий текст цитирует 40 слов длинного эссе: это не копия, группы разные
    (essay,) = random_texts(rng, 1, n_words=300)
    (own,) = random_texts(rng, 1, n_words=20)
    short = own + " " + " ".join(essay.split()[:40])
    groups = data.near_duplicate_groups([essay, short])
    assert groups[0] != groups[1]


def test_scan_text_stats(text_zip):
    stats = data.scan_text_stats(text_zip, chunksize=10)
    assert stats["n_rows"] == 65
    assert stats["class_counts"] == {0: 34, 1: 31}
    assert stats["duplicates_exact"] == 1
    assert stats["duplicates_normalized"] == 1
    assert stats["duplicates_key"] == 2
    assert set(stats["lengths"].columns) == {"label", "n_words"}


def test_load_text_sample_is_balanced_and_clean(text_zip):
    df, info = data.load_text_sample(text_zip, per_class=20, keep_frac=1.0, chunksize=7)
    assert info == {"pool": 64, "after_key": 62, "groups": 60, "mixed_groups": 1}
    assert df["label"].value_counts().to_dict() == {0: 20, 1: 20}
    assert df["n_words"].min() >= 20
    assert not df["text"].map(data.dedup_key).duplicated().any()
    # после чистки почти-копий между частями сплита нет
    train, val, test = split_dataset(df, seed=0)
    assert [m.sum() for m in data.twins_in_train(train.text, val.text, test.text)] == [0, 0]


def test_load_text_sample_not_enough(text_zip):
    with pytest.raises(ValueError, match="keep_frac"):
        data.load_text_sample(text_zip, per_class=30, keep_frac=1.0)


def test_load_hasy(hasy_zip):
    images, labels = data.load_hasy(hasy_zip, ["-", "\\times"])
    assert images.shape == (2, 32, 32)
    assert labels["latex"].tolist() == ["-", "\\times"]


def test_drop_duplicate_images():
    a, b, c = (np.full((4, 4), v, np.uint8) for v in (1, 2, 3))
    images = np.stack([a, a, b, c, c])
    labels = pd.DataFrame({"latex": ["-", "-", "+", "1", "2"], "user_id": [1, 2, 3, 4, 5]})
    kept, kept_labels = data.drop_duplicate_images(images, labels)
    # у c разные метки, такие картинки не берём совсем
    assert kept_labels["latex"].tolist() == ["-", "+"]
    assert kept_labels["user_id"].tolist() == [1, 3]
    assert len(kept) == 2


def test_split_by_author():
    groups = np.repeat(np.arange(25), 8)
    y = np.tile(np.arange(4), 50)
    # один автор нарисовал почти все картинки класса 3, как с × и ÷ в hasy
    y = np.concatenate([y, np.full(100, 3)])
    groups = np.concatenate([groups, np.full(100, 99)])
    train, val, test = data.split_by_author(y, groups, seed=0)
    assert sorted(np.concatenate([train, val, test]).tolist()) == list(range(len(y)))
    authors = [set(groups[p]) for p in (train, val, test)]
    assert not authors[0] & authors[1] and not authors[0] & authors[2] and not authors[1] & authors[2]
    assert 99 in authors[0]
    assert set(y[val]) == set(y[test]) == {0, 1, 2, 3}


def test_similar_pairs_block_does_not_matter(rng):
    texts = random_texts(rng, 5)
    texts += [noisy_copy(texts[0]), texts[2].upper()]
    x = data._shingles([" ".join(data.text_words(t)) for t in texts], 8)

    def pairs(block):
        rows, cols = data._similar_pairs(x, 0.2, 200, block=block)
        return sorted(zip(rows.tolist(), cols.tolist(), strict=True))

    assert pairs(2) == pairs(20_000)
    assert (2, 6) in pairs(20_000)
