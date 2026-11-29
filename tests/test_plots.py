import matplotlib.pyplot as plt
import numpy as np

from nn_assistant import plots


def test_plot_histories(tmp_path):
    hist = {"loss": [1, 0.5], "val_loss": [1.1, 0.7], "accuracy": [0.5, 0.8], "val_accuracy": [0.4, 0.7]}
    fig = plots.plot_histories({"m": hist}, path=tmp_path / "h.png")
    assert (tmp_path / "h.png").exists() and len(fig.axes) == 2
    plt.close("all")


def test_plot_confusion(tmp_path):
    cm = [[5, 1], [0, 4]]
    plots.plot_confusion(cm, ["a", "b"], normalize=True, path=tmp_path / "c.png")
    fig = plots.plot_confusion(cm, ["a", "b"])
    assert fig.axes[0].get_title() == "Матрица ошибок"
    plt.close("all")


def test_plot_roc_and_bars(tmp_path):
    plots.plot_roc({"m": ([0, 1, 0, 1], [0.1, 0.8, 0.3, 0.9])}, path=tmp_path / "r.png")
    plots.plot_bars({"a": 0.5, "b": 0.9}, "t", "x", "y", ylim=(0, 1))
    plots.plot_bars({"a": 0.5}, "t", "x", "y")
    assert (tmp_path / "r.png").exists()
    plt.close("all")


def test_show_images(tmp_path):
    imgs = [np.zeros((28, 28))] * 3
    plots.show_images(imgs, titles=["a", "b", "c"], ncols=2, title="T", path=tmp_path / "s.png")
    fig = plots.show_images(imgs)
    assert len(fig.axes) == 10
    plt.close("all")
