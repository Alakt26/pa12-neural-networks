import numpy as np
from PIL import Image
from scipy import ndimage


def normalize_input(image):
    # ассистенту могут дать цветную картинку, png с прозрачностью, float от 0 до 1 или чёрное на белом.
    # приводим к тому, на чём училась сеть: серое, 0-255, светлый штрих на тёмном фоне
    raw = np.asarray(image)
    a = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.floating) and a.max() <= 1.0:
        a = a * 255
    if a.ndim == 3:
        if a.shape[2] in (2, 4):
            # яркость+альфа или rgba: кладём на белый фон, прозрачное становится белым
            alpha = a[..., -1:] / 255
            a = a[..., :-1] * alpha + 255 * (1 - alpha)
        a = a[..., :3].mean(axis=2)
    if np.median(a) > 127:
        a = 255 - a
    return np.clip(a, 0, 255).astype(np.uint8)


def to_mnist_format(img, invert=False, thicken=0, threshold=30):
    # как в mnist: белое на чёрном, символ вписан в 20x20, центр масс в середине 28x28
    a = np.asarray(img, dtype=np.float32)
    if invert:
        a = 255.0 - a
    if thicken:
        a = ndimage.grey_dilation(a, size=(2 * thicken + 1, 2 * thicken + 1))
    ys, xs = np.nonzero(a > threshold)
    if len(ys) == 0:
        return np.zeros((28, 28), np.uint8)
    a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = a.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(a.astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = np.zeros((28, 28), np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top : top + nh, left : left + nw] = np.asarray(small, np.float32)
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (13.5 - cy, 13.5 - cx), order=1, mode="constant")
    return np.clip(canvas, 0, 255).astype(np.uint8)


def as_assistant_sees(tile, ink=40):
    # ассистент вырезает символ по столбцам и ещё раз прогоняет через to_mnist_format.
    # картинка от этого заметно меняется, поэтому сеть учим и проверяем на таком же виде
    cols = np.nonzero((np.asarray(tile) > ink).any(axis=0))[0]
    crop = tile[:, cols.min() : cols.max() + 1] if len(cols) else tile
    return to_mnist_format(crop)


def augment(images, n, rng, max_rotation=15, max_shift=2.0, scale_range=(0.85, 1.15), p_thick=0.3):
    # повороты, сдвиги, масштаб и иногда штрих потолще
    out = np.empty((n, 28, 28), np.uint8)
    center = np.array([13.5, 13.5])
    for k, i in enumerate(rng.integers(0, len(images), n)):
        angle = np.deg2rad(rng.uniform(-max_rotation, max_rotation))
        s = rng.uniform(*scale_range)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) / s
        shift = rng.uniform(-max_shift, max_shift, 2)
        offset = center - rot @ (center + shift)
        img = ndimage.affine_transform(
            images[i].astype(np.float32), rot, offset=offset, order=1, mode="constant"
        )
        if rng.random() < p_thick:
            img = ndimage.grey_dilation(img, size=(2, 2))
        out[k] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def oversample_with_augmentation(x, y, classes, target, rng):
    # редкие классы добиваем аугментированными копиями до target штук
    xs, ys = [x], [y]
    for c in classes:
        have = int((y == c).sum())
        if 0 < have < target:
            xs.append(augment(x[y == c], target - have, rng))
            ys.append(np.full(target - have, c, dtype=y.dtype))
    x_new, y_new = np.concatenate(xs), np.concatenate(ys)
    order = rng.permutation(len(y_new))
    return x_new[order], y_new[order]
