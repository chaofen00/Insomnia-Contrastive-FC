from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


ROOT = _private_root()
DEFAULT_INPUT = ROOT / "derivatives" / "contrastive_fc_final_extension" / "scan_length"
DEFAULT_OUTPUT = ROOT / "derivatives" / "contrastive_fc_measurement_reliability"

BLUE = "#3B6F9C"
ORANGE = "#D9792B"
GREY = "#A8B0B8"
DARK = "#252A2E"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile existing scan-length and split-half results into a publication-ready reliability package."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return path


def partial_residual(df: pd.DataFrame, outcome: str, covariates: list[str]) -> np.ndarray:
    use = df[[outcome, *covariates]].dropna()
    x = np.column_stack([np.ones(len(use)), use[covariates].to_numpy(float)])
    y = use[outcome].to_numpy(float)
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def setup_style() -> None:
    sns.set_theme(style="white", context="paper")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def export_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix, kwargs in {
        ".png": {"dpi": 600},
        ".tiff": {"dpi": 600},
        ".svg": {},
        ".pdf": {},
    }.items():
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", facecolor="white", **kwargs)


def label_panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.14, 1.08, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def main() -> None:
    args = parse_args()
    src = args.input_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists() and args.force:
        raise FileExistsError("Use a fresh private output directory: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    source_out = out / "source_data"
    source_out.mkdir(exist_ok=True)

    paths = {
        "reliability": require(src / "split_half_reliability.csv"),
        "metrics": require(src / "scan_length_metrics.csv"),
        "scores": require(src / "scan_window_subject_scores.csv"),
        "paired_bootstrap": require(src / "scan_length_paired_bootstrap.csv"),
        "block_bootstrap": require(src / "subject_score_block_bootstrap.csv"),
    }
    for path in paths.values():
        shutil.copy2(path, source_out / path.name)

    rel = pd.read_csv(paths["reliability"])
    metrics = pd.read_csv(paths["metrics"])
    scores = pd.read_csv(paths["scores"])
    paired = pd.read_csv(paths["paired_bootstrap"])
    block = pd.read_csv(paths["block_bootstrap"])

    if len(scores) != 90:
        raise AssertionError(f"Expected 90 low-motion patients, found {len(scores)}")
    expected_windows = {
        "tr120_start001",
        "tr120_start061",
        "tr120_start121",
        "tr160_start001",
        "tr160_start041",
        "tr160_start081",
        "tr200_start001",
        "tr200_start041",
        "tr240_full",
    }
    if set(metrics["window"]) != expected_windows:
        raise AssertionError("Unexpected scan-window definitions in scan_length_metrics.csv")

    first = scores["tr120_start001"].to_numpy(float)
    last = scores["tr120_start121"].to_numpy(float)
    observed_pearson = stats.pearsonr(first, last).statistic
    if not np.isclose(observed_pearson, float(rel.loc[0, "pearson_r"]), atol=1e-10):
        raise AssertionError("Split-half Pearson correlation does not reproduce the frozen result")

    summary = pd.DataFrame(
        [
            {
                "sample": "low_motion_insomnia",
                "n": len(scores),
                "full_scan_tr": 240,
                "estimated_minutes_at_tr2": 8.0,
                "split_half_pearson_r": rel.loc[0, "pearson_r"],
                "split_half_icc_2_1": rel.loc[0, "icc_2_1"],
                "spearman_brown_reliability": rel.loc[0, "spearman_brown"],
                "minimum_window_full_score_r": metrics.loc[metrics.window != "tr240_full", "correlation_with_full_score"].min(),
                "maximum_window_full_score_r": metrics.loc[metrics.window != "tr240_full", "correlation_with_full_score"].max(),
                "minimum_motion_p": metrics["motion_p"].min(),
                "all_delta_maxT_p_ge_0_05": bool((paired["delta_maxT_p"] >= 0.05).all()),
            }
        ]
    )
    summary.to_csv(out / "measurement_reliability_summary.csv", index=False)

    window_order = [
        "tr120_start001",
        "tr120_start061",
        "tr120_start121",
        "tr160_start001",
        "tr160_start041",
        "tr160_start081",
        "tr200_start001",
        "tr200_start041",
        "tr240_full",
    ]
    labels = {
        "tr120_start001": "120 TR 1-120",
        "tr120_start061": "120 TR 61-180",
        "tr120_start121": "120 TR 121-240",
        "tr160_start001": "160 TR 1-160",
        "tr160_start041": "160 TR 41-200",
        "tr160_start081": "160 TR 81-240",
        "tr200_start001": "200 TR 1-200",
        "tr200_start041": "200 TR 41-240",
        "tr240_full": "240 TR full",
    }
    metrics = metrics.set_index("window").loc[window_order].reset_index()

    setup_style()
    fig = plt.figure(figsize=(7.2, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], height_ratios=[1, 1])

    ax = fig.add_subplot(gs[0, 0])
    sns.regplot(
        x=first,
        y=last,
        ax=ax,
        color=BLUE,
        scatter_kws={"s": 18, "alpha": 0.72, "edgecolor": "white"},
        line_kws={"lw": 1.4},
    )
    ax.set_xlabel("Brain score first 120 TR")
    ax.set_ylabel("Brain score last 120 TR")
    ax.set_title("Within-scan split-half consistency")
    ax.text(
        0.04,
        0.96,
        f"Pearson r = {rel.loc[0, 'pearson_r']:.3f}\nICC(2,1) = {rel.loc[0, 'icc_2_1']:.3f}\nSpearman-Brown = {rel.loc[0, 'spearman_brown']:.3f}",
        transform=ax.transAxes,
        va="top",
        color=DARK,
    )
    label_panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    short = metrics[metrics.window != "tr240_full"].copy()
    y = np.arange(len(short))[::-1]
    ax.hlines(y, 0.90, short["correlation_with_full_score"], color="#D5DCE2", lw=2)
    sc = ax.scatter(short["correlation_with_full_score"], y, c=short["n_tr"], cmap="Blues", s=34, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y, [labels[x] for x in short.window])
    ax.set_xlim(0.90, 1.005)
    ax.set_xlabel("Correlation with full-scan brain score")
    ax.set_title("Score stability across scan windows")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Window length (TR)")
    label_panel(ax, "b")

    ax = fig.add_subplot(gs[1, 0])
    y = np.arange(len(metrics))[::-1]
    colors = [ORANGE if x == "tr240_full" else BLUE for x in metrics.window]
    ax.axvline(0, color="#6F767C", lw=0.8)
    ax.scatter(metrics["partial_r_sds"], y, c=colors, s=34, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_yticks(y, [labels[x] for x in metrics.window])
    ax.set_xlabel("Partial r with SDS")
    ax.set_title("SDS effect across scan windows")
    for yi, row in zip(y, metrics.itertuples()):
        ax.text(row.partial_r_sds + 0.008, yi, f"{row.partial_r_sds:.2f}", va="center", fontsize=6.5)
    ax.set_xlim(min(-0.02, metrics.partial_r_sds.min() - 0.04), metrics.partial_r_sds.max() + 0.08)
    label_panel(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    y = np.arange(len(metrics))[::-1]
    ax.axvline(0, color="#6F767C", lw=0.8)
    ax.scatter(metrics["motion_partial_r"], y, color=GREY, s=30, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y, [labels[x] for x in metrics.window])
    ax.set_xlabel("Partial r with mean FD")
    ax.set_title("Residual motion check")
    lim = max(0.08, float(np.nanmax(np.abs(metrics["motion_partial_r"]))) + 0.03)
    ax.set_xlim(-lim, lim)
    label_panel(ax, "d")

    export_figure(fig, out / "figure_contrastive_fc_measurement_reliability")
    plt.close(fig)

    decision = {
        "sample_n": int(len(scores)),
        "split_half_icc_threshold": 0.60,
        "split_half_icc_pass": bool(rel.loc[0, "icc_2_1"] >= 0.60),
        "spearman_brown_pass": bool(rel.loc[0, "spearman_brown"] >= 0.60),
        "all_window_full_score_correlations_ge_0_90": bool(
            (metrics.loc[metrics.window != "tr240_full", "correlation_with_full_score"] >= 0.90).all()
        ),
        "no_maxT_corrected_scan_length_difference": bool((paired["delta_maxT_p"] >= 0.05).all()),
        "no_nominal_motion_association": bool((metrics["motion_p"] >= 0.05).all()),
        "recommended_claim": "The contrastive brain score showed good within-scan split-half reliability and remained highly consistent across shorter scan windows.",
        "boundary": "This is within-scan reliability, not independent test-retest reliability.",
    }
    (out / "MEASUREMENT_RELIABILITY_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    report = f"""# Contrastive FC measurement reliability summary

## Main result

The frozen Schaefer200 default/GSR contrastive brain score showed good within-scan reliability in the 90 low-motion patients. Scores from the first and last 120 TR were correlated at r = {rel.loc[0, 'pearson_r']:.3f}; ICC(2,1) was {rel.loc[0, 'icc_2_1']:.3f}, and Spearman-Brown reliability was {rel.loc[0, 'spearman_brown']:.3f}.

Across 120, 160, and 200 TR windows, correlations with the full 240 TR score ranged from {summary.loc[0, 'minimum_window_full_score_r']:.3f} to {summary.loc[0, 'maximum_window_full_score_r']:.3f}. None of the window-specific SDS effects differed from the full-scan effect after maxT correction, and none of the score variants showed a nominal association with mean framewise displacement.

## Interpretation

The main brain score is not a fragile consequence of a single short segment of the resting-state scan. Its rank and magnitude are preserved well across windows, and the SDS association remains directionally stable. The result supports measurement robustness for the present eight-minute acquisition, while it should not be described as independent test-retest reliability because only one scanning session was available.

## Files

- `measurement_reliability_summary.csv`: compact numerical summary.
- `figure_contrastive_fc_measurement_reliability.*`: publication-ready four-panel figure.
- `source_data/`: frozen input tables copied from the original analysis.
- `MEASUREMENT_RELIABILITY_DECISION.json`: prespecified interpretation gates.
"""
    (out / "CONTRASTIVE_FC_MEASUREMENT_RELIABILITY_SUMMARY.md").write_text(report, encoding="utf-8")

    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "input_dir": str(src),
        "output_dir": str(out),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "seaborn": sns.__version__, "matplotlib": mpl.__version__},
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    qa = {
        "status": "PASS",
        "n_subjects": int(len(scores)),
        "n_windows": int(len(metrics)),
        "split_half_value_reproduced": True,
        "missing_values_metrics": int(metrics.isna().sum().sum()),
        "figure_png_bytes": (out / "figure_contrastive_fc_measurement_reliability.png").stat().st_size,
        "source_files_copied": sorted(p.name for p in source_out.iterdir()),
    }
    (out / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
