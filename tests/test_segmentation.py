import numpy as np

from nn_assistant.expression import evaluate
from nn_assistant.segmentation import (
    column_segments,
    compose_expression,
    make_expression_images,
    random_expression,
    segment_symbols,
)


def test_column_segments_touching_edge():
    img = np.zeros((5, 10), np.uint8)
    img[1:3, 1:3] = 255
    img[1:3, 7:10] = 255
    assert column_segments(img) == [(1, 3), (7, 10)]


def test_segment_symbols_drops_specks():
    img = np.zeros((28, 40), np.uint8)
    img[5:20, 2:8] = 255  # нормальный символ
    img[10, 20] = 255  # одиночная точка
    crops = segment_symbols(img)
    assert len(crops) == 1 and crops[0].shape == (28, 6)


def test_compose_expression_with_empty_tile(rng):
    tile = np.zeros((28, 28), np.uint8)
    tile[6:22, 10:14] = 255
    img = compose_expression([tile, np.zeros((28, 28), np.uint8), tile], rng)
    assert img.shape[0] == 36
    assert len(column_segments(img)) == 2


def test_random_expression_never_divides_by_zero():
    rng = np.random.default_rng(1)
    for _ in range(300):
        evaluate(random_expression(rng, max_numbers=4))


def test_make_expression_images(rng):
    tile = np.zeros((28, 28), np.uint8)
    tile[6:22, 10:16] = 255
    pools = {s: np.stack([tile]) for s in "0123456789+-×÷"}
    images, labels = make_expression_images(3, pools, rng)
    assert len(images) == len(labels) == 3
    for img, expr in zip(images, labels, strict=True):
        assert len(segment_symbols(img)) == len(expr)
