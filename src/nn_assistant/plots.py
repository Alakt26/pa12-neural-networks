import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve


def _save(fig, path):
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_histories(histories, metric="accuracy", title="Кривые обучения", path=None):
    # histories: имя модели -> history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, hist in histories.items():
        epochs = np.arange(1, len(hist["loss"]) + 1)
        for ax, key in zip(axes, ("loss", metric), strict=True):
            line = ax.plot(epochs, hist[key], label=f"{name} train")[0]
            ax.plot(epochs, hist[f"val_{key}"], "--", color=line.get_color(), label=f"{name} val")
    for ax, key in zip(axes, ("loss", metric), strict=True):
        ax.set_title(f"{title}: {key}")
        ax.set_xlabel("эпоха")
        ax.set_ylabel(key)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(cm, labels, title="Матрица ошибок", normalize=False, path=None):
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    size = max(4, 0.55 * len(labels) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else ".0f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "доля" if normalize else "штук"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("на самом деле")
    fig.tight_layout()
    return _save(fig, path)


def plot_roc(curves, title="ROC-кривые на тесте", path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, prob) in curves.items():
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k:", label="случайное угадывание")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_bars(values, title, xlabel, ylabel, path=None, ylim=None, color="#4c72b0"):
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(values) + 2), 4))
    ax.bar([str(k) for k in values], list(values.values()), color=color, label=ylabel)
    for i, v in enumerate(values.values()):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def show_images(images, titles=None, ncols=10, title=None, path=None, size=1.3):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.1), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, img in enumerate(images):
        ax = axes.ravel()[i]
        ax.imshow(img, cmap="gray")
        if titles is not None:
            ax.set_title(str(titles[i]), fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)
