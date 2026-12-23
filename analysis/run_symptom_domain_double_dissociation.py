from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from statsmodels.stats.multitest import multipletests


ROOT = _private_root()
INPUT = ROOT / "derivatives" / "contrastive_fc_symptom_variance_partition"
REPRESENTATION = ROOT / "derivatives" / "contrastive_fc_symptom_representation_extension"
OUT = ROOT / "derivatives" / "symptom_domain_double_dissociation"
SOURCE = OUT / "source_data"

DATA_PATH = INPUT / "domain_scores_and_analysis_dataset.csv"
PRIMARY_MODEL = INPUT / "primary_multivariable_model.csv"
SLEEP_MODELS = INPUT / "sleep_parameter_outcome_models.csv"
COMMONALITY = INPUT / "commonality_decomposition.csv"
DOMINANCE = REPRESENTATION / "total_dominance_analysis.csv"

DOMAINS = ["depression", "anxiety", "insomnia"]
OUTCOMES = ["brain_score", "sleep_efficiency_impairment", "sleep_duration_impairment"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
RAW_SCALES = ["SDS", "SAS", "HAMA", "ISI", "PSQI", "sleep efficiency", "total sleep time"]

BLUE = "#35688F"
MID_BLUE = "#6E97B3"
ORANGE = "#D97A24"
LIGHT = "#EEF3F6"
GREY = "#7A848C"
DARK = "#202428"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Symptom-domain double-dissociation analysis")
    parser.add_argument("--n-perm", type=int, default=10_000)
    parser.add_argument("--n-boot", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=20260814)
    return parser.parse_args()


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def zscore(values: np.ndarray | pd.Series) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Cannot standardize a constant variable")
    return (values - values.mean()) / sd


def prepare(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    depression = zscore(frame["SDS"])
    anxiety = zscore((zscore(frame["SAS"]) + zscore(frame["HAMA"])) / 2)
    insomnia = zscore((zscore(frame["ISI"]) + zscore(frame["PSQI"])) / 2)
    x = np.column_stack(
        [
            np.ones(len(frame)),
            zscore(frame["age"]),
            frame["female"].to_numpy(dtype=float),
            zscore(frame["Education_years"]),
            zscore(frame["mean_fd"]),
            depression,
            anxiety,
            insomnia,
        ]
    )
    y = np.column_stack(
        [
            zscore(frame["brain_score"]),
            -zscore(frame["sleep efficiency"]),
            -zscore(frame["total sleep time"]),
        ]
    )
    return x, y, ["intercept", *COVARIATES, *DOMAINS], OUTCOMES


def fit_multivariate(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return beta, y - x @ beta


def vectorize(beta: np.ndarray) -> np.ndarray:
    return beta.reshape(-1, order="F")


def make_contrasts(names: list[str], outcomes: list[str]) -> dict[str, np.ndarray]:
    p = len(names)
    m = len(outcomes)

    def c() -> np.ndarray:
        return np.zeros(p * m, dtype=float)

    def put(vector: np.ndarray, outcome: str, term: str, value: float) -> None:
        vector[outcomes.index(outcome) * p + names.index(term)] += value

    brain = c()
    put(brain, "brain_score", "depression", 1)
    put(brain, "brain_score", "anxiety", -0.5)
    put(brain, "brain_score", "insomnia", -0.5)

    sleep = c()
    for outcome in ["sleep_efficiency_impairment", "sleep_duration_impairment"]:
        put(sleep, outcome, "insomnia", 0.5)
        put(sleep, outcome, "depression", -0.25)
        put(sleep, outcome, "anxiety", -0.25)

    interaction = c()
    put(interaction, "brain_score", "depression", 1)
    put(interaction, "brain_score", "insomnia", -1)
    for outcome in ["sleep_efficiency_impairment", "sleep_duration_impairment"]:
        put(interaction, outcome, "depression", -0.5)
        put(interaction, outcome, "insomnia", 0.5)

    return {
        "brain_depression_vs_other_domains": brain,
        "sleep_impairment_insomnia_vs_other_domains": sleep,
        "brain_sleep_double_dissociation": interaction,
    }


def restricted_beta(x: np.ndarray, y: np.ndarray, contrast: np.ndarray) -> np.ndarray:
    beta, residual = fit_multivariate(x, y)
    p, m = beta.shape
    beta_vec = vectorize(beta)
    xtx_inv = np.linalg.pinv(x.T @ x)
    residual_covariance = residual.T @ residual / (len(y) - np.linalg.matrix_rank(x))
    covariance = np.kron(residual_covariance, xtx_inv)
    denominator = float(contrast @ covariance @ contrast)
    if denominator <= 0:
        raise ValueError("Invalid contrast denominator")
    restricted = beta_vec - covariance @ contrast * (float(contrast @ beta_vec) / denominator)
    return restricted.reshape((p, m), order="F")


def run_inference(
    frame: pd.DataFrame, n_perm: int, n_boot: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x, y, names, outcomes = prepare(frame)
    beta, _ = fit_multivariate(x, y)
    contrasts = make_contrasts(names, outcomes)
    rng = np.random.default_rng(seed)
    rows = []
    permutation_rows = []
    bootstrap_rows = []

    for contrast_index, (label, contrast) in enumerate(contrasts.items()):
        observed = float(contrast @ vectorize(beta))
        beta0 = restricted_beta(x, y, contrast)
        fitted0 = x @ beta0
        residual0 = y - fitted0
        null = np.empty(n_perm, dtype=float)
        for iteration in range(n_perm):
            signs = rng.choice(np.array([-1.0, 1.0]), size=len(frame))
            y_star = fitted0 + residual0 * signs[:, None]
            beta_star, _ = fit_multivariate(x, y_star)
            null[iteration] = float(contrast @ vectorize(beta_star))
        p_two = float((1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (n_perm + 1))
        for iteration, value in enumerate(null, start=1):
            permutation_rows.append({"contrast": label, "iteration": iteration, "null_value": value})

        boot = np.empty(n_boot, dtype=float)
        for iteration in range(n_boot):
            index = rng.integers(0, len(frame), len(frame))
            xb, yb, boot_names, boot_outcomes = prepare(frame.iloc[index].reset_index(drop=True))
            boot_contrast = make_contrasts(boot_names, boot_outcomes)[label]
            beta_boot, _ = fit_multivariate(xb, yb)
            boot[iteration] = float(boot_contrast @ vectorize(beta_boot))
        for iteration, value in enumerate(boot, start=1):
            bootstrap_rows.append({"contrast": label, "iteration": iteration, "bootstrap_value": value})
        rows.append(
            {
                "contrast": label,
                "estimate": observed,
                "bootstrap_ci025": float(np.quantile(boot, 0.025)),
                "bootstrap_ci975": float(np.quantile(boot, 0.975)),
                "wild_signflip_p_two_sided": p_two,
                "n": len(frame),
            }
        )

    results = pd.DataFrame(rows)
    results["fdr_q"] = multipletests(results["wild_signflip_p_two_sided"], method="fdr_bh")[1]
    coefficient_rows = []
    for outcome_index, outcome in enumerate(outcomes):
        for domain in DOMAINS:
            coefficient_rows.append(
                {
                    "outcome": outcome,
                    "domain": domain,
                    "standardized_beta": float(beta[names.index(domain), outcome_index]),
                    "n": len(frame),
                }
            )
    return results, pd.DataFrame(coefficient_rows), pd.DataFrame(permutation_rows), pd.DataFrame(bootstrap_rows)


def export_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=11, weight="bold", va="top")


def draw_workflow(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.02, "Observed totals", "SDS  SAS  HAMA\nISI  PSQI"),
        (0.27, "Correlated domains", "Depression\nAnxiety\nInsomnia"),
        (0.52, "Simultaneous model", "Shared variance\nmodeled together"),
        (0.77, "Divergent mapping", "Brain score\nSleep impairment"),
    ]
    for index, (x, title, body) in enumerate(boxes):
        face = "#FFF5EB" if index == 3 else LIGHT
        edge = ORANGE if index == 3 else "#C7D5DF"
        patch = FancyBboxPatch((x, 0.18), 0.19, 0.62, boxstyle="round,pad=0.012,rounding_size=0.02", facecolor=face, edgecolor=edge, linewidth=1.0)
        ax.add_patch(patch)
        ax.text(x + 0.095, 0.62, title, ha="center", va="center", fontsize=8.5, weight="bold", color=DARK)
        ax.text(x + 0.095, 0.39, body, ha="center", va="center", fontsize=7.8, color=GREY, linespacing=1.25)
        if index < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.195, 0.49), (boxes[index + 1][0] - 0.008, 0.49), arrowstyle="-|>", mutation_scale=9, linewidth=1, color=GREY))
    panel_label(ax, "a")


def build_figure(frame: pd.DataFrame, coefficients: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8,
    })
    fig = plt.figure(figsize=(7.2, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[0.72, 1.25, 1.15], width_ratios=[1, 1])
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[2, 0])
    ax_e = fig.add_subplot(grid[2, 1])
    draw_workflow(ax_a)

    corr = frame[RAW_SCALES].corr()
    labels = ["SDS", "SAS", "HAMA", "ISI", "PSQI", "SE", "TST"]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=sns.diverging_palette(235, 25, as_cmap=True), center=0, vmin=-0.7, vmax=0.7, annot=True, fmt=".2f", annot_kws={"fontsize": 6}, square=True, linewidths=0.5, linecolor="white", cbar_kws={"label": "Pearson r", "shrink": 0.72}, ax=ax_b)
    ax_b.set_xticklabels(labels, rotation=45, ha="right")
    ax_b.set_yticklabels(labels, rotation=0)
    ax_b.set_xlabel("")
    ax_b.set_ylabel("")
    ax_b.set_title("Observed symptom covariance", loc="left", weight="bold")
    panel_label(ax_b, "b")

    outcome_labels = {"brain_score": "Contrastive brain score", "sleep_efficiency_impairment": "Sleep efficiency impairment", "sleep_duration_impairment": "Sleep duration impairment"}
    matrix = coefficients.pivot(index="outcome", columns="domain", values="standardized_beta").loc[OUTCOMES, DOMAINS]
    sns.heatmap(matrix, cmap=sns.diverging_palette(235, 25, as_cmap=True), center=0, vmin=-0.45, vmax=0.45, annot=True, fmt=".2f", annot_kws={"fontsize": 7}, linewidths=1, linecolor="white", cbar_kws={"label": "Standardized beta", "shrink": 0.72}, ax=ax_c)
    ax_c.set_yticklabels([outcome_labels[x] for x in OUTCOMES], rotation=0)
    ax_c.set_xticklabels([x.capitalize() for x in DOMAINS], rotation=25, ha="right")
    ax_c.set_xlabel("")
    ax_c.set_ylabel("")
    ax_c.set_title("Conditional domain mapping", loc="left", weight="bold")
    panel_label(ax_c, "c")

    model = pd.read_csv(require(PRIMARY_MODEL))
    model["domain"] = model["term"].str.capitalize()
    colors = [ORANGE if x == "Depression" else BLUE for x in model.domain]
    for i, row in model.reset_index(drop=True).iterrows():
        ax_d.plot([row.bootstrap_ci025_beta, row.bootstrap_ci975_beta], [i, i], color="#B7C3CB", lw=2.2, zorder=1)
        ax_d.scatter(row.standardized_beta, i, s=42, color=colors[i], edgecolor="white", linewidth=0.7, zorder=2)
        ax_d.text(0.61, i, f"q={row.permutation_q:.3f}", va="center", fontsize=6.7, color=GREY)
    ax_d.axvline(0, color=GREY, lw=0.8)
    ax_d.set_yticks(range(len(model)), model.domain)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.55, 0.72)
    ax_d.set_xlabel("Standardized beta for brain score")
    ax_d.set_title("Independent domains in the brain-score model", loc="left", weight="bold")
    sns.despine(ax=ax_d)
    panel_label(ax_d, "d")

    plot = contrasts.copy()
    display = {
        "brain_depression_vs_other_domains": "Brain: depression > other domains",
        "sleep_impairment_insomnia_vs_other_domains": "Sleep: insomnia > other domains",
        "brain_sleep_double_dissociation": "Brain-sleep double dissociation",
    }
    plot["label"] = plot.contrast.map(display)
    for i, row in plot.iterrows():
        color = ORANGE if row.contrast == "brain_sleep_double_dissociation" else BLUE
        ax_e.plot([row.bootstrap_ci025, row.bootstrap_ci975], [i, i], color="#B7C3CB", lw=2.2, zorder=1)
        ax_e.scatter(row.estimate, i, s=46, color=color, edgecolor="white", linewidth=0.7, zorder=2)
        ax_e.text(1.18, i, f"q={row.fdr_q:.3g}", va="center", fontsize=6.7, color=GREY)
    ax_e.axvline(0, color=GREY, lw=0.8)
    ax_e.set_yticks(range(len(plot)), plot.label)
    ax_e.invert_yaxis()
    ax_e.set_xlim(min(-0.25, plot.bootstrap_ci025.min() - 0.08), max(1.32, plot.bootstrap_ci975.max() + 0.16))
    ax_e.set_xlabel("Predefined contrast estimate")
    ax_e.set_title("Paired domain-outcome contrasts", loc="left", weight="bold")
    sns.despine(ax=ax_e)
    panel_label(ax_e, "e")

    export_figure(fig, OUT / "Figure_symptom_domain_double_dissociation")
    plt.close(fig)


def image_qc(path: Path) -> dict[str, float | int | bool]:
    from PIL import Image
    with Image.open(path) as image:
        arr = np.asarray(image.convert("L"), dtype=float)
        return {"width": image.width, "height": image.height, "pixel_sd": float(arr.std()), "nonblank": bool(arr.std() > 3 and path.stat().st_size > 25_000)}


def main() -> None:
    args = parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(require(DATA_PATH))
    if len(frame) != 90 or frame.subject_id.duplicated().any():
        raise AssertionError("Expected 90 unique low-motion patients")
    required = RAW_SCALES + COVARIATES + ["brain_score"]
    if frame[required].isna().any().any():
        raise AssertionError("Missing required values")

    contrasts, coefficients, permutations, bootstraps = run_inference(frame, args.n_perm, args.n_boot, args.seed)
    correlations = frame[RAW_SCALES].corr().rename_axis("variable_1").reset_index().melt("variable_1", var_name="variable_2", value_name="pearson_r")
    contrasts.to_csv(OUT / "planned_domain_outcome_contrasts.csv", index=False)
    coefficients.to_csv(OUT / "domain_outcome_coefficients.csv", index=False)
    permutations.to_csv(OUT / "planned_contrast_permutation_nulls.csv", index=False)
    bootstraps.to_csv(OUT / "planned_contrast_bootstrap_distributions.csv", index=False)
    correlations.to_csv(OUT / "symptom_zero_order_correlations_long.csv", index=False)
    frame.to_csv(SOURCE / "analysis_dataset_n90.csv", index=False)
    for path in [PRIMARY_MODEL, SLEEP_MODELS, COMMONALITY, DOMINANCE]:
        pd.read_csv(require(path)).to_csv(SOURCE / path.name, index=False)
    contrasts.to_csv(SOURCE / "planned_domain_outcome_contrasts.csv", index=False)
    coefficients.to_csv(SOURCE / "domain_outcome_coefficients.csv", index=False)
    correlations.to_csv(SOURCE / "symptom_zero_order_correlations_long.csv", index=False)
    build_figure(frame, coefficients, contrasts)

    config = {"sample": "low-motion INSOMNIA", "n": 90, "covariates": COVARIATES, "domains": {"depression": "SDS", "anxiety": "mean z(SAS,HAMA)", "insomnia": "mean z(ISI,PSQI)"}, "outcomes": OUTCOMES, "n_permutations": args.n_perm, "n_bootstraps": args.n_boot, "seed": args.seed, "inference": "restricted multivariate regression with participant-level Rademacher residual sign flips"}
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    decision = {"double_dissociation_fdr_pass": bool(contrasts.loc[contrasts.contrast.eq("brain_sleep_double_dissociation"), "fdr_q"].iloc[0] < 0.05), "all_predefined_contrasts_positive": bool((contrasts.estimate > 0).all()), "claim": "The contrastive brain score and sleep parameters showed a domain-by-outcome double dissociation"}
    (OUT / "CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    qa = {"status": "PASS" if image_qc(OUT / "Figure_symptom_domain_double_dissociation.png")["nonblank"] else "FAIL", "sample_n": len(frame), "unique_subjects": int(frame.subject_id.nunique()), "finite_coefficients": bool(np.isfinite(coefficients.standardized_beta).all()), "finite_contrasts": bool(np.isfinite(contrasts[["estimate", "bootstrap_ci025", "bootstrap_ci975", "wild_signflip_p_two_sided", "fdr_q"]]).all().all()), "figure": image_qc(OUT / "Figure_symptom_domain_double_dissociation.png"), "versions": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__}, "runtime_seconds": time.time() - started}
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    summary = ["# 症状域与结局双重分离分析", "", "主样本为 90 名低头动失眠患者。抑郁域、焦虑域和失眠域同时进入模型，并控制 age、sex、education 和 meanFD。睡眠效率和总睡眠时间被反向编码为睡眠损害，使正系数均表示更严重的临床结局。", "", contrasts.to_markdown(index=False, floatfmt=".4f"), "", "置换使用受约束多元回归下的被试级 Rademacher 残差符号翻转，同时保留三个结局之间的被试配对与协方差结构。"]
    (OUT / "SYMPTOM_DOMAIN_DOUBLE_DISSOCIATION_SUMMARY_CN.md").write_text("\n".join(summary), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "contrasts": contrasts.to_dict(orient="records"), "qa": qa["status"]}, indent=2))


if __name__ == "__main__":
    main()
