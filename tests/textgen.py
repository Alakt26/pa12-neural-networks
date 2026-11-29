import numpy as np


def random_texts(rng, n, n_words=60):
    # слова из случайных букв разной длины: у разных текстов не совпадут ни 8 слов подряд, ни длины слов
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    vocab = ["".join(rng.choice(letters, size=int(k))) for k in rng.integers(2, 12, 300)]
    return [" ".join(rng.choice(vocab, size=n_words)) for _ in range(n)]


def noisy_copy(text):
    # как в датасете: буквы заменены, а длина слов та же
    return " ".join("z" + w[1:] for w in text.split())
