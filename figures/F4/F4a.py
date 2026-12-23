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
SOURCE_FILE = None
OUTPUT_STEM = _OUT / 'F4a'
CONFIG = {'letter': 'A', 'kind': 'workflow', 'title': '', 'items': ['AAL3 and\nMorel nuclei', 'Family x Yeo7\neffect maps', 'Thalamic gradient\ncoupling', 'Direct cortical-\nthalamic test', 'Conditional\ncontributions'], 'colors': ['indigo', 'blue', 'green', 'gray', 'pink'], 'figsize': [6.8, 0.72]}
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

    ax.set_axis_off()
    items = CONFIG["items"]
    colors = CONFIG["colors"]
    positions = np.linspace(0.08, 0.92, len(items))
    for index, (x_value, item, role) in enumerate(zip(positions, items, colors)):
        box = FancyBboxPatch(
            (x_value - 0.072, 0.32), 0.144, 0.36,
            boxstyle="round,pad=.012,rounding_size=.012",
            facecolor="white", edgecolor=PALETTE[role], linewidth=1.0
        )
        ax.add_patch(box)
        ax.text(x_value, 0.5, item, ha="center", va="center", fontsize=5.8, color=PALETTE["text"], linespacing=1.0)
        if index < len(items) - 1:
            ax.add_patch(FancyArrowPatch(
                (x_value + 0.078, 0.5), (positions[index + 1] - 0.078, 0.5),
                arrowstyle="-|>", mutation_scale=7, color=PALETTE["gray"], lw=0.75
            ))
    ax.set(xlim=(0, 1), ylim=(0, 1))

    fig.tight_layout(pad=0.8)
    save_figure(fig)


if __name__ == "__main__":
    main()
