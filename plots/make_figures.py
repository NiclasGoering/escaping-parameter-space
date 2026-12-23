"""Draw Figures 1b, 2, 3 and 4 from saved results.

    python plots/make_figures.py                      # the paper's results
    python plots/make_figures.py --results outputs    # your own runs
    python plots/make_figures.py --only figure2
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter

from repbound.plotting import BLUE, DARK, GREY, RED, save, use_paper_style
from repbound.training import read_json

ACTIVATION_NAMES = {"relu": "ReLU", "silu": "SiLU", "gelu": "GELU", "tanh": "tanh"}


# ----------------------------------------------------------------------------------------------
# Figure 1b: the certificate tightens with the size of the training set
# ----------------------------------------------------------------------------------------------
# The paper draws the Q1, Q2 and Q3 bars at two thirds of their value so that they stay clear of
# the curves. Set to 1 to read them off the axis.
FIGURE1B_BAR_SCALE = 2.0 / 3.0


def figure1b(results: list[dict]) -> plt.Figure:
    by_size = defaultdict(list)
    for r in results:
        best = r["best"]
        by_size[r["n"]].append((r["test_error"], best["bound"], best["q1"], best["q2"], best["q3"]))
    sizes = sorted(by_size)
    runs = {n: np.array(by_size[n]) for n in sizes}  # seeds x quantities
    test_error, bound, *terms = np.array([runs[n].mean(axis=0) for n in sizes]).T

    use_paper_style()
    fig, ax = plt.subplots(figsize=(5.8, 3.04))
    x = np.arange(len(sizes))

    for offset, term, label, shade in zip((-0.18, 0.0, 0.18), terms, ("Q1", "Q2", "Q3"), ("0.30", "0.55", "0.78")):
        heights = FIGURE1B_BAR_SCALE * term
        ax.bar(x + offset, heights, width=0.18, color=shade, alpha=0.75, edgecolor="black", linewidth=0.8, label=label)

    ax.fill_between(x, test_error, bound, color="#F3E6A1", alpha=0.45, linewidth=0)
    for column, values, color, label in ((1, bound, RED, "Bound"), (0, test_error, BLUE, "Test error")):
        low = [runs[n][:, column].min() for n in sizes]
        high = [runs[n][:, column].max() for n in sizes]
        ax.fill_between(x, low, high, color=color, alpha=0.28, linewidth=0)  # range over seeds
        ax.plot(x, values, color=color, marker="o", linewidth=2.2, markersize=4, label=label)

    for xi, low, high in zip(x, test_error, bound):
        arrow = {"arrowstyle": "<->", "linewidth": 0.9, "shrinkA": 0, "shrinkB": 0, "alpha": 0.85}
        ax.annotate("", xy=(xi, high), xytext=(xi, low), arrowprops=arrow)
        ax.text(xi + 0.06, (low + high) / 2, f"{100 * (high - low):.1f} pp", fontsize=8, va="center")

    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlabel("Train set size n")
    ax.set_ylabel("Error / bound")
    ax.set_title("ResNet18 on CIFAR-10", pad=6)
    entries = dict(zip(*reversed(ax.get_legend_handles_labels())))
    entries[""] = Line2D([], [], linestyle="none")  # fills the first column: curves left, bars right
    order = ("Bound", "Test error", "", "Q1", "Q2", "Q3")
    ax.legend([entries[name] for name in order], order, ncol=2, loc="upper right")
    return fig


# ----------------------------------------------------------------------------------------------
# Figure 2: double descent lives in the readout (Q2), not in the representation (Q1)
# ----------------------------------------------------------------------------------------------
def figure2(results: list[dict]) -> plt.Figure:
    runs = defaultdict(list)
    for r in results:
        runs[r["label_noise"], r["width"]].append((r["test_error"], r["q1"], r["q2"]))
    widths = np.array(sorted({width for _, width in runs}))

    use_paper_style()
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.15), sharex=True)
    styles = {0.0: "-", 0.1: "--", 0.2: ":"}
    for noise, style in styles.items():
        # mean over seeds; q1 and q2 are shown relative to the widest network
        test_error, q1, q2 = np.array([np.mean(runs[noise, width], axis=0) for width in widths]).T
        curves = ((test_error, DARK), (q1 + q2, GREY), (q1 - q1[-1], RED), (q2 - q2[-1], BLUE))
        for ax, (values, color) in zip(axes, curves):
            ax.plot(widths, values, color=color, linestyle=style, linewidth=3.375)

    titles = ("Test Error", "Bound", "Representation Quality", "Network Classifier Agreement")
    ylabels = ("Test error", r"$Q_1 + Q_2$", r"$\Delta Q_1$", r"$\Delta Q_2$")
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16, 32])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Width")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, pad=4)
    for ax in axes[2:]:
        ax.axhline(0.0, color=DARK, linewidth=0.9, alpha=0.7)
    # Q1 and Q2 share one scale so that their sizes can be compared.
    limits = [ax.get_ylim() for ax in axes[2:]]
    for ax in axes[2:]:
        ax.set_ylim(min(low for low, _ in limits), max(high for _, high in limits))

    handles = [Line2D([], [], color="black", linestyle=s, linewidth=2) for s in styles.values()]
    axes[3].legend(handles, [f"label noise = {noise}" for noise in styles], loc="upper right", fontsize=9)
    fig.tight_layout(w_pad=0.8, pad=0.25)
    return fig


# ----------------------------------------------------------------------------------------------
# Figure 3: destroying local class geometry destroys generalisation
# ----------------------------------------------------------------------------------------------
def moving_average(values: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Centred moving mean and standard deviation. Missing evaluations (NaN) are ignored."""
    half = window // 2
    windows = [values[max(0, i - half) : i + half + 1] for i in range(len(values))]
    windows = [w[np.isfinite(w)] for w in windows]
    means = [w.mean() if len(w) else np.nan for w in windows]
    stds = [w.std() if len(w) else np.nan for w in windows]
    return np.array(means), np.array(stds)


def figure3(results: list[dict]) -> plt.Figure:
    use_paper_style()
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.15), sharex=True, sharey=True)
    histories = {r["activation"]: r["history"] for r in results}
    for ax, (activation, name) in zip(axes, ACTIVATION_NAMES.items()):
        history = histories[activation]
        epochs = np.array([row["epoch"] for row in history])
        for key, color in (("train_accuracy", RED), ("test_accuracy", BLUE)):
            mean, std = moving_average(np.array([row[key] for row in history]))
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
            ax.plot(epochs, mean, color=color, linewidth=3.375)
        # The k-NN curve is evaluated less often than the network.
        mean, _ = moving_average(np.array([row.get("knn_accuracy", np.nan) for row in history], dtype=float))
        shown = np.isfinite(mean)
        ax.plot(epochs[shown], mean[shown], color=DARK, linewidth=2.7)

        ax.set_xscale("log", base=2)
        ax.set_xlim(1, epochs[-1])
        ax.set_xticks([tick for tick in (100, 1000, 5000) if tick <= epochs[-1]])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(name, fontsize=11, pad=4)
    axes[0].set_ylim(None, 1.0)
    handles = [Line2D([], [], color=color, linewidth=3) for color in (RED, BLUE, DARK)]
    axes[0].legend(handles, ["train acc", "test acc", "Q1"], loc="upper right", fontsize=9)
    fig.tight_layout(w_pad=0.8, pad=0.25)
    return fig


# ----------------------------------------------------------------------------------------------
# Figure 4: weight noise breaks the readout before the representation
# ----------------------------------------------------------------------------------------------
FIGURE4_SIGMA = 0.01  # noise level of panel b


def figure4(results: list[dict]) -> plt.Figure:
    curves = {r["network"]: r["curve"] for r in results}
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.8, 2.35), gridspec_kw={"width_ratios": [1.15, 1.25]})

    # a) accuracy against noise level for the ReLU network
    rows = [row for row in curves["relu"] if 0 < row["sigma"] <= 0.1]
    sigma = [row["sigma"] for row in rows]
    knn = [row["knn_accuracy"] for row in rows]
    network = [row["network_accuracy"] for row in rows]
    ax_a.fill_between(sigma, network, knn, color=BLUE, alpha=0.12)
    ax_a.plot(sigma, knn, "o-", color=BLUE, markersize=3, linewidth=1.5, label="$k$-NN in repr. space")
    ax_a.plot(sigma, network, "s--", color=RED, markersize=3, linewidth=1.5, label="Network predictions")
    for left, right, color, name, x in (
        (1e-4, 4e-3, "#22AA22", "intact", 7e-4),
        (4e-3, 0.018, "#DD8800", "transition", 8.5e-3),
        (0.018, 0.12, "#CC2222", "collapsed", 0.055),
    ):
        ax_a.axvspan(left, right, color=color, alpha=0.05, zorder=0)
        ax_a.text(x, 0.04, name, fontsize=6.5, color=color, ha="center", style="italic")
    ax_a.set_xscale("log")
    ax_a.set_xlim(8e-5, 0.12)
    ax_a.set_ylim(-0.02, 1.05)
    ax_a.set_xlabel(r"Weight noise $\sigma$")
    ax_a.set_ylabel("Accuracy")
    ax_a.legend(loc="center left", bbox_to_anchor=(0.01, 0.55), fontsize=7.5)

    # b) all networks at one noise level
    names = {
        "gelu": "GELU", "silu": "SiLU", "relu": "ReLU", "tanh": "tanh",
        "relu_corrupt10": "10%", "relu_corrupt20": "20%", "relu_corrupt40": "40%",
    }  # fmt: skip
    positions = [0, 1, 2, 3, 4.3, 5.3, 6.3]
    for x, network_name in zip(positions, names):
        row = next(row for row in curves[network_name] if np.isclose(row["sigma"], FIGURE4_SIGMA))
        knn_accuracy, network_accuracy = row["knn_accuracy"], row["network_accuracy"]
        first = x == 0
        ax_b.bar(x - 0.17, knn_accuracy, 0.34, color=BLUE, alpha=0.85, label="$k$-NN (repr.)" if first else None)
        ax_b.bar(x + 0.17, network_accuracy, 0.34, color=RED, alpha=0.85, label="Network (head)" if first else None)
        gap = f"{100 * (knn_accuracy - network_accuracy):+.0f}"
        ax_b.text(x, max(knn_accuracy, network_accuracy) + 0.03, gap, fontsize=7, ha="center", fontweight="bold")
        if network_name == "relu":
            ax_a.text(0.016, (knn_accuracy + network_accuracy) / 2, f"{gap} pp", fontsize=7.5, fontweight="bold")
    ax_b.axvline(3.65, color="#AAAAAA", linewidth=0.6, linestyle=":")
    for x, text in ((1.5, "activation functions"), (5.3, "label noise (ReLU)")):
        ax_b.text(x, -0.22, text, fontsize=7, ha="center", style="italic", transform=ax_b.get_xaxis_transform())
    ax_b.set_xticks(positions, names.values())
    ax_b.set_xlim(-0.6, 7.0)
    ax_b.set_ylim(0, 1.2)
    ax_b.set_ylabel(rf"Accuracy at $\sigma={FIGURE4_SIGMA}$")
    ax_b.legend(loc="upper right", fontsize=6.5, borderaxespad=0.1)

    for ax, title in ((ax_a, "a)"), (ax_b, "b)")):
        ax.set_title(title, fontweight="bold", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    return fig


FIGURES = {"figure1b": figure1b, "figure2": figure2, "figure3": figure3, "figure4": figure4}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    for name in args.only:
        path = args.results / f"{name}.json"
        if path.exists():
            save(FIGURES[name](read_json(path)), args.out / name)
        else:
            print(f"{path} not found, skipped")


if __name__ == "__main__":
    main()
