"""Task 4 extension: replay saved classifier states to answer
"how does the decision boundary emerge during training?".

No retraining is performed. Each saved (W, b) is a 2-input / 3-class softmax
linear model trained on standardized petal features [length, width]. We map
the coefficients back to raw cm units so the frames share the axes of Task 1,
then draw the decision regions with tasks.draw_frame and combine the frames
with the recorded accuracy history.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from PIL import Image
from tasks import draw_frame

OUT = Path("outputs")


def load_setup():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])
    states = np.load("data/learning_states.npz")
    weights, biases = states["weights"], states["biases"]  # (301,2,3), (301,3)
    history = list(csv.DictReader(open("data/learning_history.csv")))
    return iris, X, y, train, val, scaler, weights, biases, history


def to_cm(W, b, scaler):
    """Convert standardized-space coefficients to raw cm feature space.

    logit = z @ W + b,  z = (x - mean) / scale
          = x @ (W / scale) + (b - (mean / scale) @ W)
    """
    W_cm = W / scaler.scale_[:, None]
    b_cm = b - (scaler.mean_ / scaler.scale_) @ W
    return W_cm, b_cm


def make_grid():
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def key_frames(X, y, train, scaler, weights, biases, history, xx, yy, grid):
    """Static evidence: six epochs spanning underfit to converged."""
    picks = [0, 1, 5, 20, 80, 300]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, e in zip(axes.ravel(), picks):
        W_cm, b_cm = to_cm(weights[e], biases[e], scaler)
        draw_frame(ax, (W_cm, b_cm), grid, xx.shape, X[train], y[train])
        tr = float(history[e]["train_accuracy"])
        va = float(history[e]["val_accuracy"])
        ax.set_title(
            "epoch {:d}  train {:.1%} / val {:.1%}".format(e, tr, va), fontsize=10
        )
    fig.suptitle(
        "Evolution of the 3-class decision regions (saved states, no retraining)",
        fontsize=13,
    )
    fig.savefig(OUT / "extension_frames.png", dpi=150)
    plt.close(fig)


def accuracy_curve(history, picks=(0, 1, 5, 20, 80, 300)):
    epochs = np.array([float(r["epoch"]) for r in history])
    tr = np.array([float(r["train_accuracy"]) for r in history])
    va = np.array([float(r["val_accuracy"]) for r in history])
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(epochs, tr, label="training", color="#1f77b4", lw=1.8)
    ax.plot(epochs, va, label="validation", color="#ff7f0e", lw=1.8)
    for e in picks:
        ax.axvline(e, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Accuracy of the saved 3-class linear model")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "extension_accuracy.png", dpi=150)
    plt.close(fig)


def animation(X, y, train, scaler, weights, biases, xx, yy, grid):
    """Replay every 5th epoch as an animated GIF using only saved states."""
    frames = []
    tmp = Path("outputs/_frames")
    tmp.mkdir(parents=True, exist_ok=True)
    for e in range(0, 301, 5):
        fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
        W_cm, b_cm = to_cm(weights[e], biases[e], scaler)
        draw_frame(ax, (W_cm, b_cm), grid, xx.shape, X[train], y[train])
        ax.set_title("epoch {:d}".format(e), fontsize=11)
        p = tmp / ("f{:03d}.png".format(e))
        fig.savefig(p, dpi=90)
        plt.close(fig)
        frames.append(Image.open(p).convert("RGB"))
    frames[0].save(
        OUT / "extension_training.gif", save_all=True,
        append_images=frames[1:], duration=90, loop=0,
    )
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    iris, X, y, train, val, scaler, weights, biases, history = load_setup()
    xx, yy, grid = make_grid()
    key_frames(X, y, train, scaler, weights, biases, history, xx, yy, grid)
    accuracy_curve(history)
    animation(X, y, train, scaler, weights, biases, xx, yy, grid)
    print("Task 4 extension outputs written to", OUT)


if __name__ == "__main__":
    main()
