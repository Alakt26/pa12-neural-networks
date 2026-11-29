import numpy as np
from scipy import ndimage

from nn_assistant.images import (
    as_assistant_sees,
    augment,
    normalize_input,
    oversample_with_augmentation,
    to_mnist_format,
)
from nn_assistant.segmentation import compose_expression, segment_symbols


def test_to_mnist_format_empty():
    assert to_mnist_format(np.zeros((32, 32))).sum() == 0


def test_to_mnist_format_inverts_and_centers():
    img = np.full((32, 32), 255, np.uint8)
    img[2:10, 2:6] = 0  # чёрный прямоугольник в углу
    out = to_mnist_format(img, invert=True, thicken=1)
    assert out.shape == (28, 28) and out.dtype == np.uint8
    cy, cx = ndimage.center_of_mass(out)
    assert abs(cy - 13.5) < 1 and abs(cx - 13.5) < 1
    rows = np.nonzero(out.any(axis=1))[0]
    assert rows.max() - rows.min() <= 22  # вписали примерно в 20 пикселей


def test_augment_shapes(rng):
    imgs = np.zeros((3, 28, 28), np.uint8)
    imgs[:, 10:18, 12:16] = 255
    out = augment(imgs, 5, rng, p_thick=1.0)
    assert out.shape == (5, 28, 28) and out.dtype == np.uint8
    assert out.sum() > 0


def test_oversample(rng):
    x = np.zeros((13, 28, 28), np.uint8)
    y = np.array([0] * 10 + [1] * 3)
    x2, y2 = oversample_with_augmentation(x, y, classes=[0, 1, 2], target=8, rng=rng)
    counts = np.bincount(y2, minlength=3)
    # класс 0 уже больше target и не трогается, класса 2 нет совсем
    assert counts.tolist() == [10, 8, 0]
    assert len(x2) == len(y2)


def test_normalize_input():
    white_on_black = np.zeros((10, 10), np.uint8)
    white_on_black[2:5, 2:5] = 200
    assert (normalize_input(white_on_black) == white_on_black).all()
    # чёрное на белом, rgb и float 0..1 приводятся к тому же виду
    rgb = np.repeat((255 - white_on_black)[..., None], 3, axis=2)
    assert (normalize_input(rgb) == 255 - (255 - white_on_black)).all()
    rgba = np.concatenate([rgb, np.full((10, 10, 1), 255, np.uint8)], axis=2)
    assert (normalize_input(rgba) == normalize_input(rgb)).all()
    as_float = white_on_black / 255.0
    assert np.abs(normalize_input(as_float).astype(int) - white_on_black).max() <= 1


def test_as_assistant_sees_matches_segmentation(rng):
    tile = np.zeros((28, 28), np.uint8)
    tile[5:23, 9:13] = 120
    tile[5:9, 9:20] = 250
    crop = segment_symbols(compose_expression([tile], rng))[0]
    assert (as_assistant_sees(tile) == to_mnist_format(crop)).all()
    assert as_assistant_sees(np.zeros((28, 28), np.uint8)).sum() == 0


def test_normalize_input_transparent_png():
    # чёрный штрих на прозрачном фоне: прозрачное должно стать белым, потом всё инвертируется
    stroke = np.zeros((10, 10), bool)
    stroke[2:8, 4:6] = True
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., 3] = np.where(stroke, 255, 0)
    out = normalize_input(rgba)
    assert (out[stroke] == 255).all() and (out[~stroke] == 0).all()
    gray_alpha = np.stack([np.zeros((10, 10), np.uint8), rgba[..., 3]], axis=2)
    assert (normalize_input(gray_alpha) == out).all()
    # то же во float 0..1
    assert (normalize_input(rgba / 255.0) == out).all()
