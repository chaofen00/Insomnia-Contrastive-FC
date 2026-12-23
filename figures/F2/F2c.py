from pathlib import Path
import os
_CODE = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('INSOMNIA_DATA', _CODE.parent / 'Data')).expanduser().resolve()
_OUT = Path(os.environ.get('INSOMNIA_OUTPUT', _CODE / 'rendered')).expanduser().resolve()

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns

# Absolute paths: this panel can be run from any working directory.
SOURCE_FILE = _DATA / 'panels/F2c.csv'
OUTPUT_STEM = _OUT / 'F2c'
CONFIG = {'letter': 'C', 'kind': 'heatmap', 'title': 'Conditional domain mapping', 'index': 'row', 'cbar_label': 'Standardized beta', 'vmin': -0.45, 'vmax': 0.45, 'annotate': True, 'figsize': [2.65, 2.4]}
RANDOM_SEED = 20260822

PALETTE = {
    "mist": "#E7F0E8", "blue": "#1F5A3A", "lavender": "#6BAF45",
    "pink": "#F28C18", "green": "#A8D23B", "violet": "#EACB22",
    "indigo": "#1E2A39", "text": "#1E2A39", "gray": "#69756F",
}
CMAP = LinearSegmentedColormap.from_list(
    "nature_div", [PALETTE["blue"], "#FFFFFF", PALETTE["pink"]]
)

sns.set_theme(style="white", rc={"axes.grid": False})
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.2,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.7,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
np.random.seed(RANDOM_SEED)


def panel_label(fig):
    fig.text(
        0.012, 0.985, CONFIG["letter"].lower(), ha="left", va="top",
        fontsize=8.2, fontweight="bold", color="black"
    )


def style_axes(ax, zero=False):
    ax.set_facecolor("white")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(PALETTE["text"])
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(
        axis="both", which="major", direction="out", length=3.0, width=0.7,
        colors=PALETTE["text"], bottom=True, left=True, top=False, right=False, pad=2
    )
    if zero:
        ax.axvline(0, color=PALETTE["gray"], lw=0.75, ls="--", zorder=0)


def save_figure(fig):
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=int(os.environ.get("INSOMNIA_DPI", "300")), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(
        OUTPUT_STEM.with_suffix(".tiff"), dpi=int(os.environ.get("INSOMNIA_DPI", "300")), bbox_inches="tight", pad_inches=0.035,
        pil_kwargs={"compression": "tiff_lzw"}
    )
    plt.close(fig)


def color_vector(frame):
    if "highlight" not in frame:
        return [PALETTE["blue"]] * len(frame)
    return [PALETTE["pink"] if bool(value) else PALETTE["blue"] for value in frame["highlight"]]


def load_source():
    if SOURCE_FILE is None:
        return None
    if not SOURCE_FILE.is_absolute():
        raise AssertionError(f"SOURCE_FILE must be absolute: {SOURCE_FILE}")
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)
    if SOURCE_FILE.name.lower().endswith(".csv"):
        return pd.read_csv(SOURCE_FILE)
    return SOURCE_FILE


def main():
    if not OUTPUT_STEM.is_absolute():
        raise AssertionError(f"OUTPUT_STEM must be absolute: {OUTPUT_STEM}")
    kind = CONFIG["kind"]
    figsize = CONFIG.get("figsize", [2.6, 2.3])
    source = load_source()

    frame = source
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    panel_label(fig)
    if CONFIG.get("title"):
        ax.set_title(CONFIG["title"], loc="left", fontweight="bold", pad=4)

    matrix = frame.set_index(CONFIG["index"])
    vmin = CONFIG.get("vmin", -np.nanmax(np.abs(matrix)))
    vmax = CONFIG.get("vmax", np.nanmax(np.abs(matrix)))
    sns.heatmap(
        matrix, ax=ax, cmap=CMAP, center=0, vmin=vmin, vmax=vmax, linewidths=0,
        annot=CONFIG.get("annotate", False), fmt=".2f", annot_kws={"fontsize": 5.0},
        cbar_kws={"label": CONFIG.get("cbar_label", "Effect"), "shrink": 0.7, "pad": 0.02}
    )
    replacements = {
        "sleep efficiency": "Sleep eff.", "total sleep time": "Total sleep",
        "brain_score": "Brain score", "sleep_duration_impairment": "Sleep duration",
        "sleep_efficiency_impairment": "Sleep efficiency",
        "regularized_partial_correlation": "Regularized partial",
        "shrinkage_correlation": "Shrinkage",
    }
    clean = lambda value: replacements.get(str(value), str(value).replace("_", " "))
    ax.set_xticklabels([clean(value) for value in matrix.columns], rotation=38, ha="right", rotation_mode="anchor", fontsize=5.2)
    ax.set_yticklabels([clean(value) for value in matrix.index], rotation=0, fontsize=5.2)
    if ax.collections and ax.collections[0].colorbar is not None:
        colorbar = ax.collections[0].colorbar
        colorbar.ax.tick_params(labelsize=5.0, length=2, direction="out")
        colorbar.set_label(CONFIG.get("cbar_label", "Effect"), fontsize=5.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", which="major", direction="out", length=3, width=0.7, bottom=True, left=True, top=False, right=False, pad=2, colors=PALETTE["text"])

    fig.tight_layout(pad=0.8)
    save_figure(fig)


if __name__ == "__main__":
    main()
