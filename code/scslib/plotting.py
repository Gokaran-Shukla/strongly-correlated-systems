"""Plotting helpers: every lab saves its figures into docs/figures/chXX/."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({"figure.dpi": 110, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3})


def figdir(chapter: int) -> Path:
    d = ROOT / "docs" / "figures" / f"ch{chapter:02d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def savefig(fig, chapter: int, name: str) -> Path:
    path = figdir(chapter) / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    if os.environ.get("SCS_QUIET") is None:
        print(f"saved {path.relative_to(ROOT)}")
    return path


def bandplot(ax, x, E, ticks, labels, **kw):
    ax.plot(x, E, **kw)
    ax.set_xticks(ticks)
    ax.set_xticklabels([l.replace("G", r"$\Gamma$") for l in labels])
    ax.set_xlim(x[0], x[-1])
    for t in ticks:
        ax.axvline(t, color="k", lw=0.5)
