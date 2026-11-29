import numpy as np
from scipy import ndimage

from nn_assistant.images import augment, oversample_with_augmentation, to_mnist_format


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
