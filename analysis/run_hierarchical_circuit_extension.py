from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


ROOT = _private_root()
OUT = ROOT / "derivatives" / "hierarchical_circuit_extension"
FIGURES = OUT / "figures"
CHECKPOINTS = OUT / "checkpoints"

EDGE_FILE = (
    ROOT / "derivatives" / "primary_brain_projection_schaefer200"
    / "primary_lv1_edge_loadings.csv"
)
GRADIENT_FILE = (
    ROOT / "derivatives" / "cortical_gradient_contrastive_extension"
    / "hc_reference_gradient_parcels.csv"
)
SPIN_FILE = (
    ROOT / "derivatives" / "network_loading_spatial_null"
    / "network_pair_spatial_null_distributions.npz"
)
THALAMUS = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
QC_FILE = THALAMUS / "bilateral_nucleus_qc.csv"
SCORE_COLUMN = "brain_score_schaefer200_default_gsr_low_motion_cpc10"
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
FAMILIES = [
    "anterior", "mediodorsal", "intralaminar_midline", "ventral_motor",
    "ventral_sensory", "lateral_posterior", "pulvinar", "geniculate",
]
SEED = 20260813


@dataclass(frozen=True)
class Config:
    n_spins: int
    n_permutations: int
    seed: int
    smoke_test: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gradient-informed cortical edge and thalamocortical hierarchy analysis."
    )
    parser.add_argument("--n-spins", type=int, default=10_000)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in [OUT, FIGURES, CHECKPOINTS]:
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def bh_fdr(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    result = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return result
    x = p[valid]
    order = np.argsort(x)
    ranked = x[order]
    q = np.minimum.accumulate(
        (ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1]
    )[::-1]
    restored = np.empty_like(q)
    restored[order] = np.clip(q, 0, 1)
    result[valid] = restored
    return result


def residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    design = np.column_stack([np.ones(len(covariates)), covariates])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def standardized_columns(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    centered = values - values.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=0, keepdims=True))
    return centered / np.maximum(scale, 1e-12)


def load_core_inputs(config: Config) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    gradient = pd.read_csv(require(GRADIENT_FILE)).sort_values("parcel").reset_index(drop=True)
    edges = pd.read_csv(require(EDGE_FILE)).sort_values("edge_index").reset_index(drop=True)
    if len(gradient) != 200 or gradient.parcel.tolist() != list(range(1, 201)):
        raise ValueError("Gradient table must contain Schaefer parcels 1 through 200.")
    if len(edges) != 19_900:
        raise ValueError(f"Expected 19,900 edges, found {len(edges)}.")
    matrix = np.zeros((200, 200), dtype=float)
    i = edges.parcel_i.to_numpy(int) - 1
    j = edges.parcel_j.to_numpy(int) - 1
    w = edges.lv1_edge_loading.to_numpy(float)
    matrix[i, j] = w
    matrix[j, i] = w
    with np.load(require(SPIN_FILE), allow_pickle=True) as archive:
        spins = np.asarray(archive["spin_indices"], dtype=int)
    if spins.shape[1] != 200:
        raise ValueError(f"Unexpected spin shape: {spins.shape}")
    spins = spins[: config.n_spins]
    if len(spins) < config.n_spins:
        raise ValueError("Requested more spins than are available in the frozen spin file.")
    return gradient, matrix, i, spins


def gradient_quintiles(g1: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(g1, method="ordinal") - 1
    return np.minimum(ranks // 40, 4).astype(int)


def edge_bin_statistics(matrix: np.ndarray, quintile: np.ndarray) -> tuple[np.ndarray, list[str]]:
    upper_i, upper_j = np.triu_indices(200, 1)
    pair_a = np.minimum(quintile[upper_i], quintile[upper_j])
    pair_b = np.maximum(quintile[upper_i], quintile[upper_j])
    codes = pair_a * 5 + pair_b
    valid_codes = [a * 5 + b for a in range(5) for b in range(a, 5)]
    labels = [f"Q{a + 1}-Q{b + 1}" for a in range(5) for b in range(a, 5)]
    values = matrix[upper_i, upper_j]
    rows = []
    for code in valid_codes:
        selected = values[codes == code]
        rows.append([selected.mean(), np.abs(selected).mean(), np.mean(selected > 0)])
    return np.asarray(rows), labels


def edge_hierarchy_statistics(matrix: np.ndarray, g1: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(200, 1)
    weights = matrix[i, j]
    midpoint = 0.5 * (g1[i] + g1[j])
    distance = np.abs(g1[i] - g1[j])
    return np.asarray([
        stats.pearsonr(weights, midpoint).statistic,
        stats.pearsonr(weights, distance).statistic,
        stats.pearsonr(np.abs(weights), distance).statistic,
    ])


def edge_gradient_analysis(
    gradient: pd.DataFrame, matrix: np.ndarray, spins: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    g1 = gradient.G1.to_numpy(float)
    quintile = gradient_quintiles(g1)
    observed_bins, labels = edge_bin_statistics(matrix, quintile)
    observed_continuous = edge_hierarchy_statistics(matrix, g1)
    null_bins = np.empty((len(spins), len(labels), 3), dtype=np.float32)
    null_continuous = np.empty((len(spins), 3), dtype=np.float32)
    for index, permutation in enumerate(spins):
        spun = matrix[np.ix_(permutation, permutation)]
        null_bins[index], _ = edge_bin_statistics(spun, quintile)
        null_continuous[index] = edge_hierarchy_statistics(spun, g1)
        if (index + 1) % 1000 == 0:
            print(f"Edge hierarchy spins {index + 1}/{len(spins)}", flush=True)

    metrics = ["mean_signed_loading", "mean_absolute_loading", "positive_edge_proportion"]
    bin_rows = []
    for metric_index, metric in enumerate(metrics):
        family_null = null_bins[:, :, metric_index].astype(float)
        mean = family_null.mean(axis=0)
        sd = family_null.std(axis=0, ddof=1)
        z_observed = (observed_bins[:, metric_index] - mean) / np.maximum(sd, 1e-12)
        z_null = (family_null - mean) / np.maximum(sd, 1e-12)
        max_abs = np.max(np.abs(z_null), axis=1)
        if metric == "mean_absolute_loading":
            p = (1 + np.sum(family_null >= observed_bins[:, metric_index], axis=0)) / (len(spins) + 1)
        else:
            p = (1 + np.sum(np.abs(family_null - mean) >= np.abs(observed_bins[:, metric_index] - mean), axis=0)) / (len(spins) + 1)
        max_p = (1 + np.sum(max_abs[:, None] >= np.abs(z_observed)[None, :], axis=0)) / (len(spins) + 1)
        q = bh_fdr(p)
        for label, observed, null_mean, empirical_z, p_value, q_value, max_value in zip(
            labels, observed_bins[:, metric_index], mean, z_observed, p, q, max_p
        ):
            bin_rows.append({
                "gradient_bin_pair": label, "metric": metric, "observed": observed,
                "null_mean": null_mean, "empirical_z": empirical_z,
                "spin_p": p_value, "fdr_q": q_value, "maxT_p": max_value,
                "n_spins": len(spins),
            })

    continuous_labels = [
        "signed_loading_vs_G1_midpoint",
        "signed_loading_vs_G1_distance",
        "absolute_loading_vs_G1_distance",
    ]
    continuous_rows = []
    p_values = []
    for metric_index, label in enumerate(continuous_labels):
        p_value = (1 + np.sum(np.abs(null_continuous[:, metric_index]) >= abs(observed_continuous[metric_index]))) / (len(spins) + 1)
        p_values.append(p_value)
        continuous_rows.append({
            "test": label, "pearson_r": observed_continuous[metric_index],
            "spin_p": p_value, "n_spins": len(spins),
        })
    q_values = bh_fdr(np.asarray(p_values))
    max_abs = np.max(np.abs(null_continuous), axis=1)
    for row, q_value, observed in zip(continuous_rows, q_values, observed_continuous):
        row["fdr_q"] = q_value
        row["maxT_p"] = (1 + np.sum(max_abs >= abs(observed))) / (len(spins) + 1)
    return pd.DataFrame(bin_rows), pd.DataFrame(continuous_rows), null_bins, null_continuous


def load_thalamic_family_profiles(atlas: str) -> tuple[pd.DataFrame, np.ndarray]:
    dataset = pd.read_csv(require(THALAMUS / f"{atlas}_analysis_dataset_low_motion.csv"))
    archive = np.load(
        require(THALAMUS / "connectivity" / f"{atlas}_subject_parcel_fc.npz"),
        allow_pickle=True,
    )
    subject_ids = archive["subject_id"].astype(str)
    fc = np.asarray(archive["fc"], dtype=float)
    qc = pd.read_csv(require(QC_FILE))
    qc = qc.loc[(qc.atlas.eq(atlas)) & qc.included.astype(bool)].copy()
    metadata = pd.read_csv(require(THALAMUS / "connectivity" / f"{atlas}_parcel_fc_metadata.csv"))
    nuclei = metadata.nucleus.drop_duplicates().tolist()
    if fc.shape[1] != len(nuclei) or fc.shape[2] != 200:
        raise ValueError(f"Unexpected {atlas} FC shape {fc.shape} for {len(nuclei)} nuclei.")
    index = {subject: position for position, subject in enumerate(subject_ids)}
    missing = sorted(set(dataset.subject_id.astype(str)) - set(index))
    if missing:
        raise ValueError(f"Missing {atlas} FC subjects: {missing}")
    ordered = fc[[index[subject] for subject in dataset.subject_id.astype(str)]]
    family_profiles = np.empty((len(dataset), len(FAMILIES), 200), dtype=float)
    for family_index, family in enumerate(FAMILIES):
        selected_nuclei = qc.loc[qc.family.eq(family), "nucleus"].tolist()
        selected_indices = [nuclei.index(nucleus) for nucleus in selected_nuclei]
        if not selected_indices:
            raise ValueError(f"No included nuclei for {atlas} family {family}.")
        family_profiles[:, family_index, :] = ordered[:, selected_indices, :].mean(axis=1)
    return dataset, family_profiles


def partial_r_maps(dataset: pd.DataFrame, profiles: np.ndarray) -> np.ndarray:
    cov = dataset[COVARIATES].to_numpy(float)
    y = residualize(dataset[SCORE_COLUMN].to_numpy(float), cov)[:, 0]
    y = y / np.maximum(np.sqrt(np.sum(y * y)), 1e-12)
    maps = np.empty((len(FAMILIES), 200), dtype=float)
    for family_index in range(len(FAMILIES)):
        x = residualize(profiles[:, family_index, :], cov)
        x = x / np.maximum(np.sqrt(np.sum(x * x, axis=0, keepdims=True)), 1e-12)
        maps[family_index] = x.T @ y
    return maps


def subject_gradient_coupling(profiles: np.ndarray, g1: np.ndarray) -> np.ndarray:
    centered_g1 = g1 - g1.mean()
    centered_g1 /= np.maximum(np.sqrt(np.sum(centered_g1 * centered_g1)), 1e-12)
    centered = profiles - profiles.mean(axis=2, keepdims=True)
    denominator = np.sqrt(np.sum(centered * centered, axis=2))
    return np.einsum("nfp,p->nf", centered, centered_g1) / np.maximum(denominator, 1e-12)


def thalamocortical_hierarchy_analysis(
    gradient: pd.DataFrame, spins: np.ndarray, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    datasets = {}
    profiles = {}
    effect_maps = {}
    gcc = {}
    g1 = gradient.G1.to_numpy(float)
    for atlas in ["aal3", "morel"]:
        datasets[atlas], profiles[atlas] = load_thalamic_family_profiles(atlas)
        effect_maps[atlas] = partial_r_maps(datasets[atlas], profiles[atlas])
        gcc[atlas] = subject_gradient_coupling(profiles[atlas], g1)
    if datasets["aal3"].subject_id.tolist() != datasets["morel"].subject_id.tolist():
        raise ValueError("AAL3 and Morel low-motion subject order differs.")

    spatial_rows = []
    for family_index, family in enumerate(FAMILIES):
        observed_cross = stats.spearmanr(
            effect_maps["aal3"][family_index], effect_maps["morel"][family_index]
        ).statistic
        cross_null = np.asarray([
            stats.spearmanr(
                effect_maps["aal3"][family_index],
                effect_maps["morel"][family_index, permutation],
            ).statistic
            for permutation in spins
        ])
        cross_p = (1 + np.sum(np.abs(cross_null) >= abs(observed_cross))) / (len(spins) + 1)
        for atlas in ["aal3", "morel"]:
            observed = stats.spearmanr(effect_maps[atlas][family_index], g1).statistic
            null = np.asarray([
                stats.spearmanr(effect_maps[atlas][family_index, permutation], g1).statistic
                for permutation in spins
            ])
            p_value = (1 + np.sum(np.abs(null) >= abs(observed))) / (len(spins) + 1)
            spatial_rows.append({
                "family": family, "test": f"{atlas}_effect_map_vs_G1",
                "spearman_r": observed, "spin_p": p_value,
            })
        spatial_rows.append({
            "family": family, "test": "aal3_vs_morel_effect_map",
            "spearman_r": observed_cross, "spin_p": cross_p,
        })
    spatial = pd.DataFrame(spatial_rows)
    spatial["fdr_q_within_test"] = np.nan
    for test, index in spatial.groupby("test").groups.items():
        spatial.loc[index, "fdr_q_within_test"] = bh_fdr(spatial.loc[index, "spin_p"].to_numpy(float))

    dataset = datasets["aal3"]
    cov = dataset[COVARIATES].to_numpy(float)
    y_raw = dataset[SCORE_COLUMN].to_numpy(float)
    y = residualize(y_raw, cov)[:, 0]
    y_norm = y / np.maximum(np.sqrt(np.sum(y * y)), 1e-12)
    x_residual = {}
    observed = {}
    for atlas in ["aal3", "morel"]:
        x_residual[atlas] = residualize(gcc[atlas], cov)
        x_residual[atlas] /= np.maximum(
            np.sqrt(np.sum(x_residual[atlas] * x_residual[atlas], axis=0, keepdims=True)),
            1e-12,
        )
        observed[atlas] = x_residual[atlas].T @ y_norm
    observed_joint = 0.5 * (
        np.arctanh(np.clip(observed["aal3"], -0.999999, 0.999999))
        + np.arctanh(np.clip(observed["morel"], -0.999999, 0.999999))
    )
    rng = np.random.default_rng(config.seed)
    null = np.empty((config.n_permutations, len(FAMILIES)), dtype=np.float32)
    for start in range(0, config.n_permutations, 1000):
        size = min(1000, config.n_permutations - start)
        permutations = np.column_stack([rng.permutation(len(y)) for _ in range(size)])
        ra = x_residual["aal3"].T @ y_norm[permutations]
        rm = x_residual["morel"].T @ y_norm[permutations]
        null[start:start + size] = (
            0.5 * (
                np.arctanh(np.clip(ra, -0.999999, 0.999999))
                + np.arctanh(np.clip(rm, -0.999999, 0.999999))
            )
        ).T
    p = (1 + np.sum(np.abs(null) >= np.abs(observed_joint), axis=0)) / (config.n_permutations + 1)
    null_mean = null.mean(axis=0)
    null_sd = null.std(axis=0, ddof=1)
    z_observed = (observed_joint - null_mean) / np.maximum(null_sd, 1e-12)
    z_null = (null - null_mean) / np.maximum(null_sd, 1e-12)
    max_abs = np.max(np.abs(z_null), axis=1)
    max_p = (1 + np.sum(max_abs[:, None] >= np.abs(z_observed)[None, :], axis=0)) / (config.n_permutations + 1)
    gcc_results = pd.DataFrame({
        "family": FAMILIES,
        "partial_r_aal3": observed["aal3"],
        "partial_r_morel": observed["morel"],
        "same_direction": np.sign(observed["aal3"]) == np.sign(observed["morel"]),
        "joint_fisher_effect": observed_joint,
        "permutation_p": p,
        "fdr_q": bh_fdr(p),
        "maxT_p": max_p,
        "n": len(dataset),
    })

    subject_rows = []
    for subject_index, subject in enumerate(dataset.subject_id):
        for family_index, family in enumerate(FAMILIES):
            subject_rows.append({
                "subject_id": subject, "family": family,
                "gcc_aal3": gcc["aal3"][subject_index, family_index],
                "gcc_morel": gcc["morel"][subject_index, family_index],
                "gcc_consensus": 0.5 * (
                    gcc["aal3"][subject_index, family_index]
                    + gcc["morel"][subject_index, family_index]
                ),
                SCORE_COLUMN: y_raw[subject_index],
            })
    return spatial, gcc_results, pd.DataFrame(subject_rows), effect_maps


def make_figures(
    gradient: pd.DataFrame, bin_results: pd.DataFrame, continuous: pd.DataFrame,
    spatial: pd.DataFrame, gcc_results: pd.DataFrame, effect_maps: dict[str, np.ndarray],
) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    blue, orange, grey = "#3A6EA5", "#DE7C2A", "#9AA5B1"
    fig, axes = plt.subplots(
        2, 2, figsize=(12.0, 8.4), layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.18]},
    )

    signed = bin_results.loc[bin_results.metric.eq("mean_signed_loading")].copy()
    matrix = np.full((5, 5), np.nan)
    marks = np.zeros((5, 5), dtype=bool)
    for row in signed.itertuples():
        a, b = (int(value[1:]) - 1 for value in row.gradient_bin_pair.split("-"))
        matrix[a, b] = matrix[b, a] = row.observed
        marks[a, b] = marks[b, a] = row.maxT_p < 0.05
    maximum = np.nanmax(np.abs(matrix))
    sns.heatmap(matrix, cmap="vlag", center=0, vmin=-maximum, vmax=maximum, square=True,
                xticklabels=[f"Q{i}" for i in range(1, 6)], yticklabels=[f"Q{i}" for i in range(1, 6)],
                cbar_kws={"label": "Mean signed loading", "shrink": .75}, ax=axes[0, 0])
    for row, col in zip(*np.where(marks)):
        axes[0, 0].scatter(col + .5, row + .5, s=18, color="black")
    axes[0, 0].set_title("Gradient-stratified cortical loading", loc="left", weight="bold")
    axes[0, 0].set_xlabel("G1 quintile (sensory to transmodal)")
    axes[0, 0].set_ylabel("G1 quintile")

    cont = continuous.copy().sort_values("pearson_r")
    colors = [orange if q < .05 else blue for q in cont.fdr_q]
    axes[0, 1].barh(cont.test.str.replace("_", " "), cont.pearson_r, color=colors)
    axes[0, 1].axvline(0, color=grey, lw=.8)
    axes[0, 1].set_xlim(min(-.20, cont.pearson_r.min() - .02), .075)
    for index, row in enumerate(cont.itertuples()):
        axes[0, 1].text(.012, index,
                        f"r={row.pearson_r:.2f}\nPspin={row.spin_p:.4g}",
                        ha="left", va="center", fontsize=8)
    axes[0, 1].set_title("Continuous hierarchy organization", loc="left", weight="bold")
    axes[0, 1].set_xlabel("Edge-level Pearson r")

    spatial_cross = spatial.loc[spatial.test.eq("aal3_vs_morel_effect_map")].sort_values("spearman_r")
    colors = [orange if q < .05 else blue for q in spatial_cross.fdr_q_within_test]
    axes[1, 0].barh(spatial_cross.family.str.replace("_", " "), spatial_cross.spearman_r, color=colors)
    axes[1, 0].axvline(0, color=grey, lw=.8)
    axes[1, 0].set_title("Cross-atlas cortical effect-map similarity", loc="left", weight="bold")
    axes[1, 0].set_xlabel("Spin-tested Spearman rho")

    ordered = gcc_results.sort_values("joint_fisher_effect")
    positions = np.arange(len(ordered))
    axes[1, 1].scatter(ordered.partial_r_aal3, positions - .10, color=blue, label="AAL3", s=34)
    axes[1, 1].scatter(ordered.partial_r_morel, positions + .10, color=orange, label="Morel", s=34)
    axes[1, 1].axvline(0, color=grey, lw=.8)
    axes[1, 1].set_yticks(positions, ordered.family.str.replace("_", " "))
    for index, row in enumerate(ordered.itertuples()):
        if row.fdr_q < .05:
            axes[1, 1].text(max(row.partial_r_aal3, row.partial_r_morel) + .02, index,
                            f"q={row.fdr_q:.3g}", va="center", fontsize=8)
    axes[1, 1].legend(frameon=False, loc="lower right")
    axes[1, 1].set_title("Thalamic hierarchy coupling vs brain score", loc="left", weight="bold")
    axes[1, 1].set_xlabel("Partial r")

    for label, axis in zip("abcd", axes.flat):
        axis.text(-.12, 1.04, label, transform=axis.transAxes, weight="bold", fontsize=11)
        sns.despine(ax=axis)
    for suffix in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(FIGURES / f"figure_hierarchical_circuit_extension.{suffix}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_report(
    config: Config, bin_results: pd.DataFrame, continuous: pd.DataFrame,
    spatial: pd.DataFrame, gcc_results: pd.DataFrame,
) -> dict[str, object]:
    signed_max = int(
        ((bin_results.metric.eq("mean_signed_loading")) & bin_results.maxT_p.lt(.05)).sum()
    )
    continuous_count = int(continuous.fdr_q.lt(.05).sum())
    cross_atlas_count = int(
        ((spatial.test.eq("aal3_vs_morel_effect_map")) & spatial.fdr_q_within_test.lt(.05)).sum()
    )
    gcc_count = int((gcc_results.same_direction & gcc_results.fdr_q.lt(.05)).sum())
    gates = {
        "gradient_bin_maxT_result_present": signed_max >= 1,
        "continuous_hierarchy_result_present": continuous_count >= 1,
        "cross_atlas_effect_map_convergence_present": cross_atlas_count >= 1,
        "thalamic_gcc_brain_score_result_present": gcc_count >= 1,
    }
    decision = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "primary_n": 90,
        "signed_gradient_bin_maxT_count": signed_max,
        "continuous_hierarchy_fdr_count": continuous_count,
        "cross_atlas_effect_map_fdr_count": cross_atlas_count,
        "thalamic_gcc_joint_fdr_count": gcc_count,
        "gates": gates,
        "promote_hierarchical_circuit_extension": bool(
            gates["continuous_hierarchy_result_present"]
            and (
                gates["cross_atlas_effect_map_convergence_present"]
                or gates["thalamic_gcc_brain_score_result_present"]
            )
            and not config.smoke_test
        ),
    }
    (OUT / "HIERARCHICAL_CIRCUIT_CLAIM_DECISION.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    lines = [
        "# 皮层层级与丘脑回路扩展报告", "", "## 目标", "",
        "本分析使用冻结的 Schaefer200 SDS-related edge loading、健康对照 G1 以及既有 AAL3/Morel 丘脑到皮层 parcel FC，不重新选择成分、核团或网络。", "",
        "## Gradient-informed edge decomposition", "",
    ]
    for row in continuous.itertuples():
        lines.append(
            f"- {row.test}: r={row.pearson_r:.3f}, spin P={row.spin_p:.5g}, q={row.fdr_q:.5g}, maxT P={row.maxT_p:.5g}."
        )
    lines += ["", f"- Signed G1 bin pairs passing maxT: {signed_max}.", "", "## 跨模板丘脑皮层层级", ""]
    for row in gcc_results.sort_values(["fdr_q", "permutation_p"]).itertuples():
        lines.append(
            f"- {row.family}: AAL3 r={row.partial_r_aal3:.3f}, Morel r={row.partial_r_morel:.3f}, Pperm={row.permutation_p:.5g}, q={row.fdr_q:.5g}, maxT P={row.maxT_p:.5g}."
        )
    lines += ["", "## 决策", "", f"- Promote: {decision['promote_hierarchical_circuit_extension']}."
             "", "该分析只解释冻结脑维度在感觉运动到跨模态层级上的组织，不建立因果信息流或丘脑驱动机制。"]
    (OUT / "HIERARCHICAL_CIRCUIT_SUMMARY_CN.md").write_text("\n".join(lines), encoding="utf-8")
    return decision


def main() -> int:
    args = parse_args()
    config = Config(
        n_spins=200 if args.smoke_test else args.n_spins,
        n_permutations=200 if args.smoke_test else args.n_permutations,
        seed=SEED,
        smoke_test=args.smoke_test,
    )
    ensure_dirs()
    started = time.time()
    gradient, matrix, _, spins = load_core_inputs(config)
    bin_results, continuous, null_bins, null_continuous = edge_gradient_analysis(
        gradient, matrix, spins
    )
    bin_results.to_csv(OUT / "gradient_edge_bin_results.csv", index=False)
    continuous.to_csv(OUT / "gradient_edge_continuous_results.csv", index=False)
    np.savez_compressed(
        OUT / "gradient_edge_spatial_nulls.npz",
        bin_null=null_bins,
        continuous_null=null_continuous,
    )
    spatial, gcc_results, subject_gcc, effect_maps = thalamocortical_hierarchy_analysis(
        gradient, spins, config
    )
    spatial.to_csv(OUT / "thalamocortical_effect_map_spatial_results.csv", index=False)
    gcc_results.to_csv(OUT / "thalamic_gradient_coupling_brain_score_results.csv", index=False)
    subject_gcc.to_csv(OUT / "subject_thalamic_gradient_coupling.csv", index=False)
    np.savez_compressed(
        OUT / "thalamocortical_family_effect_maps.npz",
        families=np.asarray(FAMILIES),
        aal3=effect_maps["aal3"],
        morel=effect_maps["morel"],
    )
    make_figures(gradient, bin_results, continuous, spatial, gcc_results, effect_maps)
    decision = write_report(config, bin_results, continuous, spatial, gcc_results)

    payload = asdict(config)
    payload["families"] = FAMILIES
    payload["config_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    (OUT / "run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    runtime = {
        "elapsed_seconds": time.time() - started,
        "completed_at": pd.Timestamp.now().isoformat(),
    }
    (OUT / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    checks = {
        "gradient_parcel_count_200": len(gradient) == 200,
        "edge_bin_count_15_per_metric": all(
            len(frame) == 15 for _, frame in bin_results.groupby("metric")
        ),
        "family_count_8": len(gcc_results) == 8,
        "primary_sample_n_90": gcc_results.n.eq(90).all(),
        "finite_primary_results": bool(
            np.isfinite(gcc_results[["partial_r_aal3", "partial_r_morel", "permutation_p", "fdr_q", "maxT_p"]]).all().all()
        ),
        "figure_exists": (FIGURES / "figure_hierarchical_circuit_extension.png").exists(),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    qa = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "decision": decision,
        "software": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
        },
    }
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    if qa["status"] != "PASS":
        raise AssertionError(json.dumps(qa, indent=2))
    print(json.dumps({"output": str(OUT), "decision": decision, "runtime": runtime}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
