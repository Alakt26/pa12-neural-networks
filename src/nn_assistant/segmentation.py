import numpy as np

from nn_assistant.expression import OPERATORS


def column_segments(image, ink=40, merge_gap=2):
    # граница между символами — столбец, где нет ни одного яркого пикселя.
    # у ÷ точки и черта в одних и тех же столбцах, поэтому он не разваливается на части
    filled = (np.asarray(image) > ink).any(axis=0)
    segments, start = [], None
    for x, on in enumerate(filled):
        if on and start is None:
            start = x
        elif not on and start is not None:
            segments.append((start, x))
            start = None
    if start is not None:
        segments.append((start, len(filled)))
    # у рукописного + черты иногда не касаются, между ними 1-2 пустых столбца.
    # такие куски склеиваем, между символами генератор оставляет заметно больше
    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)
    return merged


def segment_symbols(image, ink=40, min_pixels=12, merge_gap=2):
    a = np.asarray(image)
    crops = []
    for x0, x1 in column_segments(a, ink, merge_gap):
        crop = a[:, x0:x1]
        if (crop > ink).sum() >= min_pixels:  # мелкие точки-кляксы пропускаем
            crops.append(crop)
    return crops


def compose_expression(tiles, rng, gap=(5, 10), pad=4, jitter=2):
    # склеиваем картинки 28x28 в одну строку, как будто выражение написано от руки
    parts = []
    for tile in tiles:
        cols = np.nonzero((tile > 40).any(axis=0))[0]
        parts.append(tile[:, cols.min() : cols.max() + 1] if len(cols) else tile)
    gaps = rng.integers(gap[0], gap[1] + 1, len(parts))
    width = sum(p.shape[1] for p in parts) + int(gaps.sum()) + pad
    canvas = np.zeros((28 + 2 * pad, width), np.uint8)
    x = pad
    for part, g in zip(parts, gaps, strict=True):
        y = pad + int(rng.integers(-jitter, jitter + 1))
        canvas[y : y + 28, x : x + part.shape[1]] = np.maximum(canvas[y : y + 28, x : x + part.shape[1]], part)
        x += part.shape[1] + int(g)
    return canvas


def random_expression(rng, max_numbers=3):
    ops = sorted(OPERATORS)
    count = int(rng.integers(2, max_numbers + 1))
    pieces = []
    for i in range(count):
        if i:
            pieces.append(ops[int(rng.integers(len(ops)))])
        low = 1 if pieces and pieces[-1] == "÷" else 0  # на ноль не делим
        pieces.append(str(int(rng.integers(low, 100))))
    return "".join(pieces)


def make_expression_images(n, pools, rng, max_numbers=3):
    # pools: символ -> массив картинок 28x28, берём оттуда случайный экземпляр
    images, labels = [], []
    for _ in range(n):
        expr = random_expression(rng, max_numbers)
        tiles = [pools[ch][int(rng.integers(len(pools[ch])))] for ch in expr]
        images.append(compose_expression(tiles, rng))
        labels.append(expr)
    return images, labels
