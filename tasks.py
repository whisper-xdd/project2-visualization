"""Complete the four original visualization tasks. Keep plotting separate from fitting.

Implementations by the student. Plotting code only: fitting and probing are done in
main.py / extension.py, so that a figure can be reproduced from a fixed model state.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Shared visual encoding: three species keep the same color/marker everywhere.
SPECIES_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
SPECIES_MARKERS = ["o", "s", "^"]
REGION_COLORS = ["#cfe3f2", "#fbe2c4", "#d8efd6"]


def _scatter_samples(ax, X, y, names=("setosa", "versicolor", "virginica")):
    """Overlay the observed flowers on a 2D axis using a fixed encoding."""
    for k in range(3):
        m = y == k
        ax.scatter(
            X[m, 0], X[m, 1], c=SPECIES_COLORS[k], marker=SPECIES_MARKERS[k],
            edgecolor="k", linewidth=0.5, s=34, label=names[k], zorder=3,
        )


# Task #1, slides 15-21 -- 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions (contourf) and the measured flowers (scatter)."""
    cmap = ListedColormap(REGION_COLORS)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.85)
    _scatter_samples(ax, X, y)
    ax.set_xlabel("Petal length x3 (cm)")
    ax.set_ylabel("Petal width x4 (cm)")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax.set_title("Predicted class regions and observed flowers")


# Task #1, slides 47-49 -- probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species; common 0-1 color scale and a colorbar each."""
    levels = np.linspace(0.0, 1.0, 21)
    for k, ax in enumerate(axes):
        cf = ax.contourf(
            xx, yy, probabilities[..., k], levels=levels,
            cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.set_title("P({})".format(class_names[k]))
        ax.set_xlabel("Petal length x3 (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        if k == 0:
            ax.set_ylabel("Petal width x4 (cm)")
        cb = plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_label("probability", fontsize=9)


# Task #2, slides 50-52 -- binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed versicolor/virginica flowers plus the P(virginica)=0.5 plane."""
    names = ("versicolor", "virginica")
    for k in (0, 1):
        m = y == k + 1  # classes_ == [1, 2]
        ax.scatter(
            X[m, 0], X[m, 1], X[m, 2], c=SPECIES_COLORS[k + 1],
            marker=SPECIES_MARKERS[k + 1], edgecolor="k", linewidth=0.4,
            s=34, label=names[k], depthshade=False,
        )
    # LogisticRegression: P=0.5 iff w.x + b = 0. Solve for the petal-width axis.
    w, b = model.coef_[0], model.intercept_[0]
    g2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 30)
    g3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 30)
    G2, G3 = np.meshgrid(g2, g3)
    G4 = -(b + w[0] * G2 + w[1] * G3) / w[2]
    ax.plot_surface(G2, G3, G4, color="#7f8c8d", alpha=0.5, edgecolor="none")
    ax.set_xlabel("Sepal width x2 (cm)")
    ax.set_ylabel("Petal length x3 (cm)")
    ax.set_zlabel("Petal width x4 (cm)")
    ax.set_title("Binary decision plane: P(virginica) = 0.5")
    ax.legend(loc="upper left")
    ax.view_init(elev=24, azim=-58)


# Task #3, slide 53 -- probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color a 3D probe grid by P(virginica) on a fixed 0-1 scale, plus observations."""
    g2 = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 9)
    g3 = np.linspace(X[:, 1].min() - 0.05, X[:, 1].max() + 0.05, 9)
    g4 = np.linspace(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05, 9)
    G2, G3, G4 = np.meshgrid(g2, g3, g4, indexing="ij")
    probes = np.c_[G2.ravel(), G3.ravel(), G4.ravel()]
    j_vir = list(model.classes_).index(2)  # classes_ == [1, 2]
    p_vir = model.predict_proba(probes)[:, j_vir]
    sc = ax.scatter(
        G2.ravel(), G3.ravel(), G4.ravel(), c=p_vir, cmap="RdYlBu_r",
        vmin=0.0, vmax=1.0, s=26, alpha=0.55, marker="s", depthshade=False,
    )
    for k in (0, 1):
        m = y == k + 1
        ax.scatter(
            X[m, 0], X[m, 1], X[m, 2], c=SPECIES_COLORS[k + 1],
            marker=SPECIES_MARKERS[k + 1], edgecolor="k", linewidth=0.4,
            s=40, label=("versicolor", "virginica")[k], depthshade=False,
        )
    ax.set_xlabel("Sepal width x2 (cm)")
    ax.set_ylabel("Petal length x3 (cm)")
    ax.set_zlabel("Petal width x4 (cm)")
    ax.set_title("P(virginica) probes in the 3-feature space")
    ax.legend(loc="upper left")
    ax.view_init(elev=24, azim=-58)
    cb = plt.colorbar(sc, ax=ax, shrink=0.62, pad=0.12)
    cb.set_label("P(virginica)", fontsize=9)


# Task #4, slides 54-57 -- optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Render one saved (W, b) state as a 2D decision map.

    `state` is (W, b) expressed in the same units as `grid`, so the saved
    standardized coefficients are converted back to cm in extension.py first.
    `shape` is the mesh shape used to reshape the flat `grid` predictions.
    """
    W, b = state
    logits = grid @ W + b                      # (N, 3), one score per species
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    region = probs.argmax(axis=1).reshape(shape)
    gx, gy = grid[:, 0].reshape(shape), grid[:, 1].reshape(shape)
    cmap = ListedColormap(REGION_COLORS)
    ax.contourf(gx, gy, region, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.75)
    _scatter_samples(ax, X, y)
    ax.set_xlabel("Petal length x3 (cm)")
    ax.set_ylabel("Petal width x4 (cm)")
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
