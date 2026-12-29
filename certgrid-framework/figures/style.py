"""Shared look of all figures: one blue for our gate, greys for everything else, plain labels."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from certgrid.paths import RESULTS

BLUE, ORANGE, AQUA, GREY, LIGHT, INK, SOFT = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#d9d9d9", "#191919", "#666666"
OUT = RESULTS / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.fontsize": 7.5, "figure.dpi": 100, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42, "axes.axisbelow": True, "grid.color": "#eeeeee", "grid.linewidth": 0.6})
COL, WIDE = 3.45, 7.1                   # column and page width of the journal, in inches


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("figure", name, flush=True)


def bars(ax, names, values, colors, of=None, fmt="{:.0f}"):
    """Horizontal bars with the number at the end. The first name is on top."""
    y = range(len(names))[::-1]
    ax.barh(y, values, 0.62, color=colors)
    for a, v in zip(y, values):
        ax.text(v + (of or max(values)) * 0.015, a, fmt.format(v), va="center", fontsize=7.5)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, (of or max(values)) * 1.1)
    ax.grid(axis="x")
