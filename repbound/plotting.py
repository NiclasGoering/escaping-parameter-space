"""Matplotlib style shared by the figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RED = "#FE004D"
BLUE = "#0D26BF"
DARK = "#404040"
GREY = "#A6A6A6"


def use_paper_style() -> None:
    """Computer Modern fonts and thin inward ticks (Figures 1b, 2 and 3)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10", "Computer Modern Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "legend.handlelength": 1.0,
            "legend.handletextpad": 0.5,
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    """Save as PDF (for the paper) and PNG (for a quick look)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {path.with_suffix('.pdf')} and .png")
