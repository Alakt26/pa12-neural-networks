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


def test_division_sign_is_one_segment():
    img = np.zeros((28, 30), np.uint8)
    img[13:15, 4:20] = 255  # черта
    img[6:9, 11:14] = 255  # точка сверху
    img[19:22, 10:13] = 255  # точка снизу чуть левее
    assert column_segments(img) == [(4, 20)]


def test_broken_plus_is_glued():
    img = np.zeros((28, 30), np.uint8)
    img[13:15, 4:9] = 255  # левая половина черты
    img[6:22, 10:12] = 255  # вертикаль, между ними один пустой столбец
    img[13:15, 12:18] = 255
    assert column_segments(img) == [(4, 18)]
    assert len(segment_symbols(img)) == 1
    # без склейки это два символа
    assert column_segments(img, merge_gap=0) == [(4, 9), (10, 18)]


def test_generator_gap_is_wider_than_merge_gap():
    tile = np.zeros((28, 28), np.uint8)
    tile[6:22, 10:14] = 255
    for seed in range(50):
        img = compose_expression([tile, tile], np.random.default_rng(seed))
        assert len(column_segments(img)) == 2
