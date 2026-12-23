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
SOURCE_FILE = _DATA / 'panels/F3b.nii.gz'
OUTPUT_STEM = _OUT / 'F3b'
CONFIG = {'letter': 'B', 'kind': 'surface', 'title': 'Cortical projection of signed loading', 'figsize': [4.2, 2.7]}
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

    if kind == "surface":
        from nilearn import datasets, plotting, surface

        fig = plt.figure(figsize=figsize, facecolor="white")
        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
        left_data = np.nan_to_num(
            surface.vol_to_surf(str(source), fsaverage["pial_left"], interpolation="nearest")
        )
        right_data = np.nan_to_num(
            surface.vol_to_surf(str(source), fsaverage["pial_right"], interpolation="nearest")
        )
        vmax = max(np.percentile(np.abs(np.r_[left_data, right_data]), 98), 1e-8)
        axes = []
        views = [
            ("left", "lateral", left_data, fsaverage["infl_left"], fsaverage["sulc_left"], "LH lateral"),
            ("left", "medial", left_data, fsaverage["infl_left"], fsaverage["sulc_left"], "LH medial"),
            ("right", "lateral", right_data, fsaverage["infl_right"], fsaverage["sulc_right"], "RH lateral"),
            ("right", "medial", right_data, fsaverage["infl_right"], fsaverage["sulc_right"], "RH medial"),
        ]
        for index, (hemi, view, data, mesh, sulc, label) in enumerate(views):
            ax = fig.add_subplot(2, 2, index + 1, projection="3d")
            plotting.plot_surf_stat_map(
                mesh, data, bg_map=sulc, hemi=hemi, view=view, axes=ax, figure=fig,
                cmap=CMAP, colorbar=False, vmin=-vmax, vmax=vmax,
                symmetric_cbar=True, threshold=1e-12, bg_on_data=True, title=None
            )
            ax.text2D(0.03, 0.93, label, transform=ax.transAxes, fontsize=5.7, color=PALETTE["text"])
            axes.append(ax)
        scalar = ScalarMappable(norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), cmap=CMAP)
        scalar.set_array([])
        colorbar = fig.colorbar(scalar, ax=axes, shrink=0.55, fraction=0.025, pad=0.005)
        colorbar.set_label("Signed parcel loading", fontsize=6)
        colorbar.ax.tick_params(labelsize=5.5, length=2, direction="out")
        fig.suptitle(CONFIG["title"], x=0.05, y=0.985, ha="left", fontsize=7.2, fontweight="bold")
        panel_label(fig)
        fig.subplots_adjust(left=0.01, right=0.9, top=0.9, bottom=0.01, wspace=0.0, hspace=0.0)
        for ax in fig.axes:
            for surface_artist in ax.collections:
                surface_artist.set_rasterized(True)
        save_figure(fig)
        return



if __name__ == "__main__":
    main()
