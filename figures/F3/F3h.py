"""Standalone participant-level residual scatter for manuscript Figure 3h.

The script reads only the frozen local source-data snapshot and writes all
publication exports to absolute paths. It can be run from any working directory.
"""

from pathlib import Path
import os
_CODE = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('INSOMNIA_DATA', _CODE.parent / 'Data')).expanduser().resolve()
_OUT = Path(os.environ.get('INSOMNIA_OUTPUT', _CODE / 'rendered')).expanduser().resolve()

if not os.environ.get('INSOMNIA_SCATTERS'):
    raise SystemExit('Restricted panel: individual residuals are not included. See README.md.')


import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


SOURCE_FILE = Path(os.environ['INSOMNIA_SCATTERS']).expanduser().resolve() / 'F3h.csv'
OUTPUT_STEM = _OUT / 'F3h'

FOREST_GREEN = "#1F5A3A"
TREE_FROG_ORANGE = "#F28C18"
DEEP_SLATE = "#1E2A39"
QUIET_GRAY = "#69756F"
EXPECTED_N = 90
EXPECTED_R = -0.3323940365492345
RANDOM_SEED = 20260831

sns.set_theme(style="white", rc={"axes.grid": False})
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.linewidth": 0.7,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_and_validate() -> pd.DataFrame:
    if not SOURCE_FILE.is_absolute() or not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Missing absolute source-data file: {SOURCE_FILE}")
    frame = pd.read_csv(SOURCE_FILE)
    required = {
        "subject_id",
        "brain_score_residual",
        "G1_deviation_residual",
        "age",
        "female",
        "Education_years",
        "mean_fd",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing source-data columns: {missing}")
    if len(frame) != EXPECTED_N or frame["subject_id"].duplicated().any():
        raise AssertionError(
            f"Expected {EXPECTED_N} unique participants, found {len(frame)} rows"
        )
    observed = stats.pearsonr(
        frame["brain_score_residual"], frame["G1_deviation_residual"]
    ).statistic
    if not np.isclose(observed, EXPECTED_R, atol=5e-10):
        raise AssertionError(
            f"Residual correlation changed: observed={observed:.12f}, expected={EXPECTED_R:.12f}"
        )
    return frame


def style_axes(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(DEEP_SLATE)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.7,
        colors=DEEP_SLATE,
        bottom=True,
        left=True,
        top=False,
        right=False,
        pad=2,
    )
    ax.axhline(0, color=QUIET_GRAY, lw=0.55, alpha=0.45, zorder=0)
    ax.axvline(0, color=QUIET_GRAY, lw=0.55, alpha=0.45, zorder=0)


def save_figure(fig: plt.Figure) -> None:
    if not OUTPUT_STEM.is_absolute():
        raise AssertionError(f"OUTPUT_STEM must be absolute: {OUTPUT_STEM}")
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    common = {"bbox_inches": "tight", "pad_inches": 0.035, "facecolor": "white"}
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=int(os.environ.get("INSOMNIA_DPI", "300")), **common)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), **common)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), **common)
    fig.savefig(
        OUTPUT_STEM.with_suffix(".tiff"),
        dpi=int(os.environ.get("INSOMNIA_DPI", "300")),
        pil_kwargs={"compression": "tiff_lzw"},
        **common,
    )
    plt.close(fig)


def main() -> None:
    frame = load_and_validate()
    x = "brain_score_residual"
    y = "G1_deviation_residual"

    fig, ax = plt.subplots(figsize=(2.55, 2.25), facecolor="white")
    fig.text(0.012, 0.985, "h", ha="left", va="top", fontsize=8.2, fontweight="bold")

    ax.scatter(
        frame[x],
        frame[y],
        s=17,
        color=FOREST_GREEN,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.35,
        zorder=3,
    )
    sns.regplot(
        data=frame,
        x=x,
        y=y,
        scatter=False,
        ci=95,
        n_boot=3000,
        seed=RANDOM_SEED,
        truncate=False,
        color=TREE_FROG_ORANGE,
        line_kws={"lw": 1.35, "zorder": 4},
        ax=ax,
    )

    ax.set_title("Participant G1 organization", loc="left", fontweight="bold", pad=4)
    ax.set_xlabel("Contrastive brain score residual")
    ax.set_ylabel("G1 deviation residual")
    ax.text(
        0.96,
        0.96,
        "partial r = -0.332\nPperm = 0.0018, q = 0.0072\nn = 90",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.35,
        color=DEEP_SLATE,
        linespacing=1.12,
    )
    style_axes(ax)
    fig.tight_layout(pad=0.85)
    save_figure(fig)


if __name__ == "__main__":
    main()
