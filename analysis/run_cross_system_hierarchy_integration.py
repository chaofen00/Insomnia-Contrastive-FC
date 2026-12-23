from __future__ import annotations

import argparse
import hashlib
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


ROOT = _private_root()
OUT = ROOT / "derivatives" / "cross_system_hierarchy_integration"
HALF_FILE = (
    ROOT / "derivatives" / "temporal_disjoint_hierarchy_validation"
    / "temporal_disjoint_subject_metrics.csv"
)
CANONICAL_CORTICAL_FILE = (
    ROOT / "derivatives" / "contrastive_fc_scale_stability_extension"
    / "canonical_g1" / "canonical_cortical_subject_metrics.csv"
)
CANONICAL_THALAMIC_FILE = (
    ROOT / "derivatives" / "contrastive_fc_scale_stability_extension"
    / "canonical_g1" / "canonical_thalamic_subject_coupling.csv"
)

COVARIATES = ["age", "female", "Education_years", "mean_fd"]
FAMILIES = [
    "anterior",
    "mediodorsal",
    "intralaminar_midline",
    "ventral_motor",
    "ventral_sensory",
    "lateral_posterior",
    "pulvinar",
    "geniculate",
]
ATLASES = ["aal3", "morel"]
SEED = 20260820


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Direct cortical-thalamic hierarchy coordination and conditional "
            "contribution analysis in low-motion insomnia."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--n-bootstrap", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    covariates = np.asarray(covariates, dtype=float)
    design = np.column_stack([np.ones(len(covariates)), covariates])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def corr_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    x /= np.maximum(np.sqrt(np.sum(x * x, axis=0, keepdims=True)), 1e-12)
    y /= np.maximum(np.sqrt(np.sum(y * y, axis=0, keepdims=True)), 1e-12)
    return x.T @ y


def fisher_mean(correlations: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.clip(np.asarray(correlations, dtype=float), -0.999999, 0.999999)
    return np.tanh(np.mean(np.arctanh(values), axis=axis))


def bh_fdr(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1]
    )[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    return restored


def inference_from_null(observed: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = np.asarray(observed, dtype=float)
    null = np.asarray(null, dtype=float)
    p_values = (1 + np.sum(np.abs(null) >= np.abs(observed), axis=0)) / (len(null) + 1)
    null_mean = null.mean(axis=0)
    null_sd = np.maximum(null.std(axis=0, ddof=1), 1e-12)
    observed_z = (observed - null_mean) / null_sd
    null_z = (null - null_mean) / null_sd
    max_abs_z = np.max(np.abs(null_z), axis=1)
    max_p = (1 + np.sum(max_abs_z[:, None] >= np.abs(observed_z)[None, :], axis=0)) / (
        len(null) + 1
    )
    return p_values, bh_fdr(p_values), max_p


def bootstrap_ci(
    arrays_x: list[np.ndarray],
    arrays_y: list[np.ndarray],
    n_bootstrap: int,
    rng: np.random.Generator,
    combine_pairs: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(arrays_x[0])
    n_features = arrays_y[0].shape[1]
    boot = np.empty((n_bootstrap, n_features), dtype=np.float32)
    for index in range(n_bootstrap):
        sample = rng.integers(0, n, n)
        effects = [corr_columns(x[sample], y[sample])[0] for x, y in zip(arrays_x, arrays_y)]
        if combine_pairs:
            effects = [fisher_mean(np.vstack(effects), axis=0)]
        boot[index] = fisher_mean(np.vstack(effects), axis=0)
    return np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)


def load_and_validate() -> tuple[pd.DataFrame, pd.DataFrame]:
    half = pd.read_csv(require(HALF_FILE))
    cortical = pd.read_csv(require(CANONICAL_CORTICAL_FILE))
    thalamic = pd.read_csv(require(CANONICAL_THALAMIC_FILE))

    if len(half) != 90 or half["subject_id"].nunique() != 90:
        raise ValueError(f"Expected 90 temporal-disjoint subjects, found {len(half)} rows")
    if len(cortical) != 90 or cortical["subject_id"].nunique() != 90:
        raise ValueError(f"Expected 90 canonical cortical subjects, found {len(cortical)} rows")
    if len(thalamic) != 90 * len(FAMILIES):
        raise ValueError(f"Expected 720 canonical thalamic rows, found {len(thalamic)}")
    if set(thalamic["family"]) != set(FAMILIES):
        raise ValueError("Canonical thalamic family labels differ from the frozen eight-family set")

    ids = set(half["subject_id"])
    if ids != set(cortical["subject_id"]) or ids != set(thalamic["subject_id"]):
        raise ValueError("Subject IDs do not match across temporal and canonical inputs")

    thal_wide = thalamic.pivot(index="subject_id", columns="family")
    thal_wide.columns = [f"{metric}_{family}" for metric, family in thal_wide.columns]
    thal_wide = thal_wide.reset_index()
    keep = [
        "subject_id",
        "brain_score_schaefer200_default_gsr_low_motion_cpc10",
        "canonical_G1_deviation",
        "local_HC_G1_deviation",
        "gradient_graph_disconnected_warning",
    ]
    full = cortical[keep].merge(thal_wide, on="subject_id", validate="one_to_one")
    full = full.merge(
        half[["subject_id", "SDS", *COVARIATES]],
        on="subject_id",
        validate="one_to_one",
    )
    if full.isna().any().any() or half.isna().any().any():
        raise ValueError("Missing values detected in the frozen analysis tables")
    return half.sort_values("subject_id").reset_index(drop=True), full.sort_values("subject_id").reset_index(drop=True)


def matrix_from_columns(frame: pd.DataFrame, prefix: str, suffix: str = "") -> np.ndarray:
    return frame[[f"{prefix}{family}{suffix}" for family in FAMILIES]].to_numpy(float)


def cross_half_coordination(
    half: pd.DataFrame,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    cov = half[COVARIATES].to_numpy(float)
    g1_first = residualize(half["G1_deviation_first120"].to_numpy(float), cov)
    g1_last = residualize(half["G1_deviation_last120"].to_numpy(float), cov)
    thal_first = {
        atlas: residualize(matrix_from_columns(half, f"gcc_{atlas}_", "_first120"), cov)
        for atlas in ATLASES
    }
    thal_last = {
        atlas: residualize(matrix_from_columns(half, f"gcc_{atlas}_", "_last120"), cov)
        for atlas in ATLASES
    }

    directional: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    atlas_joint: dict[str, np.ndarray] = {}
    for atlas in ATLASES:
        first_to_last = corr_columns(g1_first, thal_last[atlas])[0]
        last_to_first = corr_columns(g1_last, thal_first[atlas])[0]
        directional[atlas] = (first_to_last, last_to_first)
        atlas_joint[atlas] = fisher_mean(np.vstack([first_to_last, last_to_first]), axis=0)
    observed = fisher_mean(np.vstack([atlas_joint[atlas] for atlas in ATLASES]), axis=0)

    rng = np.random.default_rng(seed)
    null = np.empty((n_permutations, len(FAMILIES)), dtype=np.float32)
    for index in range(n_permutations):
        permutation = rng.permutation(len(half))
        atlas_effects = []
        for atlas in ATLASES:
            r_fl = corr_columns(g1_first[permutation], thal_last[atlas])[0]
            r_lf = corr_columns(g1_last[permutation], thal_first[atlas])[0]
            atlas_effects.append(fisher_mean(np.vstack([r_fl, r_lf]), axis=0))
        null[index] = fisher_mean(np.vstack(atlas_effects), axis=0)
    p_values, q_values, max_p = inference_from_null(observed, null)

    arrays_x: list[np.ndarray] = []
    arrays_y: list[np.ndarray] = []
    for atlas in ATLASES:
        arrays_x.extend([g1_first, g1_last])
        arrays_y.extend([thal_last[atlas], thal_first[atlas]])
    ci_low, ci_high = bootstrap_ci(arrays_x, arrays_y, n_bootstrap, rng)

    table = pd.DataFrame({
        "family": FAMILIES,
        "r_g1_first_to_gcc_last_aal3": directional["aal3"][0],
        "r_g1_last_to_gcc_first_aal3": directional["aal3"][1],
        "r_bidirectional_aal3": atlas_joint["aal3"],
        "r_g1_first_to_gcc_last_morel": directional["morel"][0],
        "r_g1_last_to_gcc_first_morel": directional["morel"][1],
        "r_bidirectional_morel": atlas_joint["morel"],
        "joint_cross_atlas_bidirectional_r": observed,
        "bootstrap_ci025": ci_low,
        "bootstrap_ci975": ci_high,
        "permutation_p": p_values,
        "fdr_q": q_values,
        "maxT_p": max_p,
        "n": len(half),
    })
    return table, null


def canonical_coordination(
    full: pd.DataFrame,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    cov = full[COVARIATES].to_numpy(float)
    g1 = residualize(full["canonical_G1_deviation"].to_numpy(float), cov)
    thal = {
        atlas: residualize(matrix_from_columns(full, f"canonical_gcc_{atlas}_"), cov)
        for atlas in ATLASES
    }
    atlas_r = {atlas: corr_columns(g1, thal[atlas])[0] for atlas in ATLASES}
    observed = fisher_mean(np.vstack([atlas_r[atlas] for atlas in ATLASES]), axis=0)

    rng = np.random.default_rng(seed)
    null = np.empty((n_permutations, len(FAMILIES)), dtype=np.float32)
    for index in range(n_permutations):
        permutation = rng.permutation(len(full))
        effects = [corr_columns(g1[permutation], thal[atlas])[0] for atlas in ATLASES]
        null[index] = fisher_mean(np.vstack(effects), axis=0)
    p_values, q_values, max_p = inference_from_null(observed, null)
    ci_low, ci_high = bootstrap_ci(
        [g1 for _ in ATLASES], [thal[atlas] for atlas in ATLASES], n_bootstrap, rng
    )
    table = pd.DataFrame({
        "family": FAMILIES,
        "partial_r_aal3": atlas_r["aal3"],
        "partial_r_morel": atlas_r["morel"],
        "joint_cross_atlas_r": observed,
        "bootstrap_ci025": ci_low,
        "bootstrap_ci975": ci_high,
        "permutation_p": p_values,
        "fdr_q": q_values,
        "maxT_p": max_p,
        "n": len(full),
    })
    return table, null


def r2_for_design(y: np.ndarray, design_values: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y)), np.asarray(design_values, dtype=float)])
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    sst = np.sum((y - y.mean()) ** 2)
    return float(1.0 - np.sum(residual * residual) / max(sst, 1e-12))


def conditional_contributions(
    full: pd.DataFrame,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    cov = full[COVARIATES].to_numpy(float)
    y = full["brain_score_schaefer200_default_gsr_low_motion_cpc10"].to_numpy(float)
    g1 = full["canonical_G1_deviation"].to_numpy(float)
    thal = {atlas: matrix_from_columns(full, f"canonical_gcc_{atlas}_") for atlas in ATLASES}

    y_after_g1 = residualize(y, np.column_stack([cov, g1]))
    thal_after_g1 = {
        atlas: residualize(thal[atlas], np.column_stack([cov, g1])) for atlas in ATLASES
    }
    thal_r_atlas = {
        atlas: corr_columns(y_after_g1, thal_after_g1[atlas])[0] for atlas in ATLASES
    }
    thal_joint = fisher_mean(np.vstack([thal_r_atlas[atlas] for atlas in ATLASES]), axis=0)

    y_after_thal: dict[str, np.ndarray] = {}
    g1_after_thal: dict[str, np.ndarray] = {}
    cortical_r_atlas: dict[str, np.ndarray] = {atlas: np.empty(len(FAMILIES)) for atlas in ATLASES}
    for atlas in ATLASES:
        y_after_thal[atlas] = np.empty((len(full), len(FAMILIES)))
        g1_after_thal[atlas] = np.empty((len(full), len(FAMILIES)))
        for family_index in range(len(FAMILIES)):
            reduced = np.column_stack([cov, thal[atlas][:, family_index]])
            y_after_thal[atlas][:, family_index] = residualize(y, reduced)
            g1_after_thal[atlas][:, family_index] = residualize(g1, reduced)
            cortical_r_atlas[atlas][family_index] = corr_columns(
                y_after_thal[atlas][:, family_index], g1_after_thal[atlas][:, family_index]
            )[0, 0]
    cortical_joint = fisher_mean(
        np.vstack([cortical_r_atlas[atlas] for atlas in ATLASES]), axis=0
    )

    delta_thal: dict[str, np.ndarray] = {atlas: np.empty(len(FAMILIES)) for atlas in ATLASES}
    delta_cort: dict[str, np.ndarray] = {atlas: np.empty(len(FAMILIES)) for atlas in ATLASES}
    collinearity: dict[str, np.ndarray] = {atlas: np.empty(len(FAMILIES)) for atlas in ATLASES}
    for atlas in ATLASES:
        for family_index in range(len(FAMILIES)):
            x_thal = thal[atlas][:, family_index]
            delta_thal[atlas][family_index] = r2_for_design(
                y, np.column_stack([cov, g1, x_thal])
            ) - r2_for_design(y, np.column_stack([cov, g1]))
            delta_cort[atlas][family_index] = r2_for_design(
                y, np.column_stack([cov, x_thal, g1])
            ) - r2_for_design(y, np.column_stack([cov, x_thal]))
            collinearity[atlas][family_index] = corr_columns(
                residualize(g1, cov), residualize(x_thal, cov)
            )[0, 0]

    rng = np.random.default_rng(seed)
    null_thal = np.empty((n_permutations, len(FAMILIES)), dtype=np.float32)
    null_cort = np.empty((n_permutations, len(FAMILIES)), dtype=np.float32)
    for index in range(n_permutations):
        permutation = rng.permutation(len(full))
        thal_effects = [
            corr_columns(y_after_g1[permutation], thal_after_g1[atlas])[0] for atlas in ATLASES
        ]
        null_thal[index] = fisher_mean(np.vstack(thal_effects), axis=0)
        cortical_effects = []
        for atlas in ATLASES:
            values = np.empty(len(FAMILIES))
            for family_index in range(len(FAMILIES)):
                values[family_index] = corr_columns(
                    y_after_thal[atlas][permutation, family_index],
                    g1_after_thal[atlas][:, family_index],
                )[0, 0]
            cortical_effects.append(values)
        null_cort[index] = fisher_mean(np.vstack(cortical_effects), axis=0)

    p_thal, q_thal, max_thal = inference_from_null(thal_joint, null_thal)
    p_cort, q_cort, max_cort = inference_from_null(cortical_joint, null_cort)

    boot_thal = np.empty((n_bootstrap, len(FAMILIES)), dtype=np.float32)
    boot_cort = np.empty((n_bootstrap, len(FAMILIES)), dtype=np.float32)
    for index in range(n_bootstrap):
        sample = rng.integers(0, len(full), len(full))
        boot_thal[index] = fisher_mean(
            np.vstack([
                corr_columns(y_after_g1[sample], thal_after_g1[atlas][sample])[0]
                for atlas in ATLASES
            ]),
            axis=0,
        )
        cortical_effects = []
        for atlas in ATLASES:
            values = np.empty(len(FAMILIES))
            for family_index in range(len(FAMILIES)):
                values[family_index] = corr_columns(
                    y_after_thal[atlas][sample, family_index],
                    g1_after_thal[atlas][sample, family_index],
                )[0, 0]
            cortical_effects.append(values)
        boot_cort[index] = fisher_mean(np.vstack(cortical_effects), axis=0)

    table = pd.DataFrame({
        "family": FAMILIES,
        "thal_given_cortical_partial_r_aal3": thal_r_atlas["aal3"],
        "thal_given_cortical_partial_r_morel": thal_r_atlas["morel"],
        "thal_given_cortical_joint_r": thal_joint,
        "thal_given_cortical_ci025": np.quantile(boot_thal, 0.025, axis=0),
        "thal_given_cortical_ci975": np.quantile(boot_thal, 0.975, axis=0),
        "thal_given_cortical_permutation_p": p_thal,
        "thal_given_cortical_fdr_q": q_thal,
        "thal_given_cortical_maxT_p": max_thal,
        "cortical_given_thal_partial_r_aal3": cortical_r_atlas["aal3"],
        "cortical_given_thal_partial_r_morel": cortical_r_atlas["morel"],
        "cortical_given_thal_joint_r": cortical_joint,
        "cortical_given_thal_ci025": np.quantile(boot_cort, 0.025, axis=0),
        "cortical_given_thal_ci975": np.quantile(boot_cort, 0.975, axis=0),
        "cortical_given_thal_permutation_p": p_cort,
        "cortical_given_thal_fdr_q": q_cort,
        "cortical_given_thal_maxT_p": max_cort,
        "delta_r2_thalamic_aal3": delta_thal["aal3"],
        "delta_r2_thalamic_morel": delta_thal["morel"],
        "delta_r2_thalamic_mean": np.mean(np.vstack([delta_thal[a] for a in ATLASES]), axis=0),
        "delta_r2_cortical_aal3": delta_cort["aal3"],
        "delta_r2_cortical_morel": delta_cort["morel"],
        "delta_r2_cortical_mean": np.mean(np.vstack([delta_cort[a] for a in ATLASES]), axis=0),
        "cortical_thalamic_partial_r_aal3": collinearity["aal3"],
        "cortical_thalamic_partial_r_morel": collinearity["morel"],
        "n": len(full),
    })
    return table, {"thal_given_cortical": null_thal, "cortical_given_thal": null_cort}


def direct_sds_associations(
    full: pd.DataFrame,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    cov = full[COVARIATES].to_numpy(float)
    sds = residualize(full["SDS"].to_numpy(float), cov)
    cortical = residualize(full["canonical_G1_deviation"].to_numpy(float), cov)
    thal = {
        atlas: residualize(matrix_from_columns(full, f"canonical_gcc_{atlas}_"), cov)
        for atlas in ATLASES
    }
    cortical_r = corr_columns(sds, cortical)[0, 0]
    thal_atlas_r = {atlas: corr_columns(sds, thal[atlas])[0] for atlas in ATLASES}
    thal_joint = fisher_mean(np.vstack([thal_atlas_r[a] for a in ATLASES]), axis=0)
    observed = np.concatenate([[cortical_r], thal_joint])

    rng = np.random.default_rng(seed)
    null = np.empty((n_permutations, 1 + len(FAMILIES)), dtype=np.float32)
    for index in range(n_permutations):
        permutation = rng.permutation(len(full))
        null[index, 0] = corr_columns(sds[permutation], cortical)[0, 0]
        atlas_effects = [corr_columns(sds[permutation], thal[a])[0] for a in ATLASES]
        null[index, 1:] = fisher_mean(np.vstack(atlas_effects), axis=0)
    p_values, q_values, max_p = inference_from_null(observed, null)

    boot = np.empty((n_bootstrap, 1 + len(FAMILIES)), dtype=np.float32)
    for index in range(n_bootstrap):
        sample = rng.integers(0, len(full), len(full))
        boot[index, 0] = corr_columns(sds[sample], cortical[sample])[0, 0]
        atlas_effects = [corr_columns(sds[sample], thal[a][sample])[0] for a in ATLASES]
        boot[index, 1:] = fisher_mean(np.vstack(atlas_effects), axis=0)

    table = pd.DataFrame({
        "system": ["cortical_G1"] + ["thalamic_GCC"] * len(FAMILIES),
        "family": ["cortical_G1"] + FAMILIES,
        "partial_r": observed,
        "bootstrap_ci025": np.quantile(boot, 0.025, axis=0),
        "bootstrap_ci975": np.quantile(boot, 0.975, axis=0),
        "permutation_p": p_values,
        "fdr_q_across_9": q_values,
        "maxT_p_across_9": max_p,
        "n": len(full),
    })
    table.loc[1:, "partial_r_aal3"] = thal_atlas_r["aal3"]
    table.loc[1:, "partial_r_morel"] = thal_atlas_r["morel"]
    return table, null


def format_family(value: str) -> str:
    return value.replace("_", " ").title().replace("And", "and")


def make_figures(
    output_dir: Path,
    cross_half: pd.DataFrame,
    canonical: pd.DataFrame,
    incremental: pd.DataFrame,
    sds: pd.DataFrame,
) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    labels = [format_family(f) for f in FAMILIES]
    colors = {"cross_half": "#2F6B8A", "canonical": "#D97832"}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1]})
    heat = np.vstack([
        cross_half["joint_cross_atlas_bidirectional_r"].to_numpy(),
        canonical["joint_cross_atlas_r"].to_numpy(),
    ])
    sns.heatmap(
        heat,
        ax=axes[0],
        cmap="vlag",
        center=0,
        vmin=-max(abs(heat.min()), abs(heat.max())),
        vmax=max(abs(heat.min()), abs(heat.max())),
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Partial r", "shrink": 0.7},
        xticklabels=labels,
        yticklabels=["Cross-half", "Canonical full scan"],
    )
    axes[0].tick_params(axis="x", rotation=50)
    axes[0].tick_params(axis="y", rotation=0)
    axes[0].set_title("Hierarchy coordination", loc="left", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")

    y = np.arange(len(FAMILIES))
    for offset, frame, column, color, label in [
        (-0.12, cross_half, "joint_cross_atlas_bidirectional_r", colors["cross_half"], "Cross-half"),
        (0.12, canonical, "joint_cross_atlas_r", colors["canonical"], "Canonical full scan"),
    ]:
        values = frame[column].to_numpy()
        low = frame["bootstrap_ci025"].to_numpy()
        high = frame["bootstrap_ci975"].to_numpy()
        axes[1].errorbar(
            values,
            y + offset,
            xerr=np.vstack([values - low, high - values]),
            fmt="o",
            color=color,
            ecolor=color,
            alpha=0.9,
            markersize=4,
            capsize=2,
            linewidth=1,
            label=label,
        )
    axes[1].axvline(0, color="#555555", linewidth=0.8)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Cross-atlas partial r")
    axes[1].set_title("Bootstrap estimates", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper right")
    sns.despine(ax=axes[1])
    fig.tight_layout()
    for extension in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(output_dir / f"figure1_cross_system_coordination.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True)
    y = np.arange(len(FAMILIES))
    axes[0].errorbar(
        incremental["thal_given_cortical_joint_r"],
        y - 0.1,
        xerr=np.vstack([
            incremental["thal_given_cortical_joint_r"] - incremental["thal_given_cortical_ci025"],
            incremental["thal_given_cortical_ci975"] - incremental["thal_given_cortical_joint_r"],
        ]),
        fmt="o",
        color="#2F6B8A",
        capsize=2,
        label="Thalamus | cortex",
    )
    axes[0].errorbar(
        incremental["cortical_given_thal_joint_r"],
        y + 0.1,
        xerr=np.vstack([
            incremental["cortical_given_thal_joint_r"] - incremental["cortical_given_thal_ci025"],
            incremental["cortical_given_thal_ci975"] - incremental["cortical_given_thal_joint_r"],
        ]),
        fmt="o",
        color="#D97832",
        capsize=2,
        label="Cortex | thalamus",
    )
    axes[0].axvline(0, color="#555555", linewidth=0.8)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Conditional partial r with brain score")
    axes[0].set_title("Conditional contributions", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    sns.despine(ax=axes[0])

    delta = incremental[["delta_r2_thalamic_mean", "delta_r2_cortical_mean"]].copy()
    delta.columns = ["Thalamic GCC", "Cortical G1"]
    delta.index = labels
    delta.plot.barh(ax=axes[1], color=["#2F6B8A", "#D97832"], width=0.72)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean incremental R2 across atlases")
    axes[1].set_ylabel("")
    axes[1].set_title("Incremental variance", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7)
    sns.despine(ax=axes[1])
    fig.tight_layout()
    for extension in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(output_dir / f"figure2_incremental_contributions.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    plot = sds.sort_values("partial_r").reset_index(drop=True)
    y = np.arange(len(plot))
    colors_sds = np.where(plot["system"].eq("cortical_G1"), "#D97832", "#6A8EAE")
    ax.hlines(y, 0, plot["partial_r"], color="#D5DADF", linewidth=1.2)
    ax.scatter(plot["partial_r"], y, c=colors_sds, s=28, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(y, [format_family(v) for v in plot["family"]])
    ax.set_xlabel("Partial r with SDS")
    ax.set_title("Direct clinical bridge", loc="left", fontweight="bold")
    sns.despine(ax=ax)
    fig.tight_layout()
    for extension in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(output_dir / f"figure3_direct_sds_hierarchy.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def decision_payload(
    cross_half: pd.DataFrame,
    canonical: pd.DataFrame,
    incremental: pd.DataFrame,
    sds: pd.DataFrame,
) -> dict:
    cross_sig = cross_half.loc[
        (cross_half["fdr_q"] < 0.05) & (cross_half["maxT_p"] < 0.05), "family"
    ].tolist()
    canonical_sig = canonical.loc[
        (canonical["fdr_q"] < 0.05) & (canonical["maxT_p"] < 0.05), "family"
    ].tolist()
    same_direction_overlap = []
    for family in sorted(set(cross_sig) & set(canonical_sig)):
        r_half = float(cross_half.loc[cross_half["family"] == family, "joint_cross_atlas_bidirectional_r"].iloc[0])
        r_full = float(canonical.loc[canonical["family"] == family, "joint_cross_atlas_r"].iloc[0])
        if np.sign(r_half) == np.sign(r_full):
            same_direction_overlap.append(family)

    if same_direction_overlap:
        classification = "INTEGRATED_HIERARCHY_SUPPORTED"
    elif cross_sig:
        classification = "TEMPORAL_COORDINATION_WITHOUT_CANONICAL_OVERLAP"
    elif canonical_sig:
        classification = "CANONICAL_FULL_SCAN_COORDINATION_ONLY"
    else:
        classification = "PARALLEL_HIERARCHY_ONLY"

    complementary = incremental.loc[
        (incremental["thal_given_cortical_fdr_q"] < 0.05)
        & (incremental["thal_given_cortical_maxT_p"] < 0.05)
        & (incremental["cortical_given_thal_fdr_q"] < 0.05)
        & (incremental["cortical_given_thal_maxT_p"] < 0.05),
        "family",
    ].tolist()
    direct_sds = sds.loc[
        (sds["fdr_q_across_9"] < 0.05) & (sds["maxT_p_across_9"] < 0.05), "family"
    ].tolist()
    return {
        "classification": classification,
        "cross_half_fdr_and_maxT_families": cross_sig,
        "canonical_full_scan_fdr_and_maxT_families": canonical_sig,
        "same_direction_cross_half_canonical_overlap": same_direction_overlap,
        "complementary_incremental_families": complementary,
        "direct_sds_fdr_and_maxT_metrics": direct_sds,
        "claim_if_supported": (
            "The SDS-associated connectome dimension was embedded in coordinated cortical-thalamic "
            "hierarchical organization."
        ),
        "claim_if_not_supported": (
            "Cortical and thalamic hierarchy were parallel correlates of the connectome dimension, "
            "without evidence for direct participant-level coordination."
        ),
    }


def write_report(
    output_dir: Path,
    cross_half: pd.DataFrame,
    canonical: pd.DataFrame,
    incremental: pd.DataFrame,
    sds: pd.DataFrame,
    decision: dict,
) -> None:
    def rows(frame: pd.DataFrame, r_col: str, p_col: str, q_col: str, max_col: str) -> str:
        ordered = frame.reindex(frame[r_col].abs().sort_values(ascending=False).index)
        return "\n".join(
            f"- {format_family(row.family)}: r = {getattr(row, r_col):.3f}, "
            f"Pperm = {getattr(row, p_col):.4f}, q = {getattr(row, q_col):.4f}, "
            f"PmaxT = {getattr(row, max_col):.4f}."
            for row in ordered.itertuples()
        )

    cortical_sds = sds.iloc[0]
    report = f"""# 皮层-丘脑跨系统层级整合分析

## 研究问题

本分析不再分别证明 cortical G1 和 thalamic gradient coupling 与主 brain score 有关，而是直接检验两套层级指标是否在同一名患者中协同变化。主样本固定为 90 名低头动 INSOMNIA，协变量为 age、sex、education 和 meanFD。八个丘脑家族、AAL3/Morel 两套 atlas、10,000 次共享置换和 maxT/FDR 校正均在分析前固定。

## 一、跨半段皮层-丘脑协调

第一方向使用前 120 TR 的 cortical G1 deviation 对后 120 TR 的 thalamic GCC；第二方向反向配对。两个方向先在 atlas 内以 Fisher z 合并，再合并 AAL3 与 Morel。该设计使皮层和丘脑指标来自不重叠的 BOLD 时间点。

{rows(cross_half, 'joint_cross_atlas_bidirectional_r', 'permutation_p', 'fdr_q', 'maxT_p')}

## 二、外部 canonical G1 完整扫描复现

完整扫描分析将 cortical hierarchy 锚定到外部 canonical G1，并与 AAL3/Morel canonical thalamic GCC 直接关联，用于判断跨半段结果是否依赖本地 HC 参考。

{rows(canonical, 'joint_cross_atlas_r', 'permutation_p', 'fdr_q', 'maxT_p')}

## 三、条件增量贡献

所有八个家族均检验两种条件效应：thalamic GCC 在控制 cortical G1 后与 brain score 的关系，以及 cortical G1 在控制 thalamic GCC 后与 brain score 的关系。增量 R2 用于量化额外解释量，推断使用共享置换并在八个家族内进行 FDR 和 maxT 校正。

通过双向条件校正、支持互补信息的家族：{', '.join(decision['complementary_incremental_families']) or '无'}。

## 四、直接 SDS 层级关联

canonical cortical G1 deviation 与 SDS 的偏相关为 r = {cortical_sds.partial_r:.3f}，Pperm = {cortical_sds.permutation_p:.4f}，q = {cortical_sds.fdr_q_across_9:.4f}，PmaxT = {cortical_sds.maxT_p_across_9:.4f}。丘脑八家族结果与 cortical G1 一起按九项结果校正。该分析只用于临床桥接，不用于中介或因果解释。

## 决策

分类：**{decision['classification']}**

- 跨半段同时通过 FDR 与 maxT：{', '.join(decision['cross_half_fdr_and_maxT_families']) or '无'}。
- canonical 完整扫描同时通过 FDR 与 maxT：{', '.join(decision['canonical_full_scan_fdr_and_maxT_families']) or '无'}。
- 两种设计中同方向重合：{', '.join(decision['same_direction_cross_half_canonical_overlap']) or '无'}。
- 直接 SDS 关联通过九项 FDR 与 maxT：{', '.join(decision['direct_sds_fdr_and_maxT_metrics']) or '无'}。

若两种设计存在同方向校正后重合，可将主线由“平行 cortical 与 thalamic hierarchy 关联”提升为“协调的 cortical-thalamic hierarchical organization”。若不满足，则保留两条平行结果，不再搜索其他轴或家族。
"""
    (output_dir / "CROSS_SYSTEM_HIERARCHY_INTEGRATION_SUMMARY_CN.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_file = output_dir / "CROSS_SYSTEM_HIERARCHY_DECISION.json"
    if final_file.exists() and not args.force:
        print(f"Completed output already exists: {final_file}")
        return

    started = time.time()
    half, full = load_and_validate()
    half.to_csv(output_dir / "temporal_disjoint_subject_metrics_snapshot.csv", index=False)
    full.to_csv(output_dir / "canonical_cross_system_subject_metrics.csv", index=False)

    cross_half, null_cross_half = cross_half_coordination(
        half, args.n_permutations, args.n_bootstrap, args.seed + 1
    )
    canonical, null_canonical = canonical_coordination(
        full, args.n_permutations, args.n_bootstrap, args.seed + 2
    )
    incremental, null_incremental = conditional_contributions(
        full, args.n_permutations, args.n_bootstrap, args.seed + 3
    )
    sds, null_sds = direct_sds_associations(
        full, args.n_permutations, args.n_bootstrap, args.seed + 4
    )

    cross_half.to_csv(output_dir / "cross_half_cortical_thalamic_coordination.csv", index=False)
    canonical.to_csv(output_dir / "canonical_full_scan_cortical_thalamic_coordination.csv", index=False)
    incremental.to_csv(output_dir / "hierarchy_incremental_contributions.csv", index=False)
    sds.to_csv(output_dir / "direct_sds_hierarchy_associations.csv", index=False)
    np.savez_compressed(
        output_dir / "permutation_null_distributions.npz",
        cross_half=null_cross_half,
        canonical=null_canonical,
        thal_given_cortical=null_incremental["thal_given_cortical"],
        cortical_given_thal=null_incremental["cortical_given_thal"],
        direct_sds=null_sds,
    )

    decision = decision_payload(cross_half, canonical, incremental, sds)
    final_file.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    make_figures(output_dir, cross_half, canonical, incremental, sds)
    write_report(output_dir, cross_half, canonical, incremental, sds, decision)

    config = {
        "analysis": "cross_system_hierarchy_integration",
        "n_subjects": len(full),
        "families": FAMILIES,
        "atlases": ATLASES,
        "covariates": COVARIATES,
        "n_permutations": args.n_permutations,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "inputs": {
            str(path): sha256(path)
            for path in [HALF_FILE, CANONICAL_CORTICAL_FILE, CANONICAL_THALAMIC_FILE]
        },
        "script_sha256": sha256(Path(__file__)),
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    runtime = {
        "elapsed_seconds": time.time() - started,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (output_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    expected = [
        "cross_half_cortical_thalamic_coordination.csv",
        "canonical_full_scan_cortical_thalamic_coordination.csv",
        "hierarchy_incremental_contributions.csv",
        "direct_sds_hierarchy_associations.csv",
        "CROSS_SYSTEM_HIERARCHY_DECISION.json",
        "CROSS_SYSTEM_HIERARCHY_INTEGRATION_SUMMARY_CN.md",
        "figure1_cross_system_coordination.png",
        "figure2_incremental_contributions.png",
        "figure3_direct_sds_hierarchy.png",
    ]
    numeric_missing_pass = (
        not cross_half.isna().any().any()
        and not canonical.isna().any().any()
        and not incremental.isna().any().any()
        and not sds[
            [
                "partial_r",
                "bootstrap_ci025",
                "bootstrap_ci975",
                "permutation_p",
                "fdr_q_across_9",
                "maxT_p_across_9",
                "n",
            ]
        ].isna().any().any()
    )
    all_outputs_present = all((output_dir / name).exists() for name in expected)
    qa = {
        "status": "PASS" if all_outputs_present and numeric_missing_pass else "FAIL",
        "n_subjects_pass": len(full) == 90,
        "eight_family_pass": len(cross_half) == len(canonical) == len(incremental) == 8,
        "no_missing_required_numeric_results_pass": numeric_missing_pass,
        "all_outputs_present": all_outputs_present,
    }
    (output_dir / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    if qa["status"] != "PASS" or not qa["n_subjects_pass"] or not qa["eight_family_pass"]:
        raise RuntimeError(f"Analysis QA failed: {qa}")

    print(json.dumps({"output_dir": str(output_dir), "decision": decision, "qa": qa}, indent=2))


if __name__ == "__main__":
    main()
