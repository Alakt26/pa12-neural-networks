import pytest

from nn_assistant import data


class FakeResponse:
    def __init__(self, chunks):
        self.chunks = chunks
        self.checked = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        self.checked = True

    def iter_content(self, size):
        yield from self.chunks


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return FakeResponse([b"abc", b"def"])


def test_download_kaggle_downloads_once(tmp_path):
    session = FakeSession()
    dest = tmp_path / "sub" / "ds.zip"
    assert data.download_kaggle("owner/slug", dest, session=session) == dest
    assert dest.read_bytes() == b"abcdef"
    assert session.urls == ["https://www.kaggle.com/api/v1/datasets/download/owner/slug"]
    # второй раз берём из кэша, в сеть не ходим
    data.download_kaggle("owner/slug", dest, session=session)
    assert len(session.urls) == 1


def test_normalize_text():
    assert data.normalize_text("  Hello\n\nWORLD  ") == "hello world"


def test_scan_text_stats(text_zip):
    stats = data.scan_text_stats(text_zip, chunksize=10)
    assert stats["n_rows"] == 62
    assert stats["class_counts"] == {0: 31, 1: 31}
    assert stats["duplicates_exact"] == 1
    assert stats["duplicates_normalized"] == 1
    assert set(stats["lengths"].columns) == {"label", "n_words"}


def test_load_text_sample_is_balanced_and_clean(text_zip):
    df = data.load_text_sample(text_zip, per_class=20, keep_frac=1.0, chunksize=7)
    assert df["label"].value_counts().to_dict() == {0: 20, 1: 20}
    assert df["n_words"].min() >= 20
    assert not df["text"].duplicated().any()


def test_load_text_sample_not_enough(text_zip):
    with pytest.raises(ValueError, match="keep_frac"):
        data.load_text_sample(text_zip, per_class=100, keep_frac=1.0)


def test_load_hasy(hasy_zip):
    images, labels = data.load_hasy(hasy_zip, ["-", "\\times"])
    assert images.shape == (2, 32, 32)
    assert labels["latex"].tolist() == ["-", "\\times"]
