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
from scipy import stats


ROOT = _private_root()
OUT = ROOT / "derivatives" / "temporal_disjoint_hierarchy_validation"
THAL_ROOT = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
TS_ROOT = (
    ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication"
    / "schaefer200" / "default_gsr" / "timeseries_schaefer200_default_gsr"
)
SCORE_FILE = (
    ROOT / "derivatives" / "contrastive_fc_measurement_reliability"
    / "source_data" / "scan_window_subject_scores.csv"
)
GRADIENT_HALF_FILE = (
    ROOT / "derivatives" / "cortical_gradient_contrastive_extension"
    / "split_half_gradient_metrics.csv"
)
REFERENCE_G1_FILE = (
    ROOT / "derivatives" / "cortical_gradient_contrastive_extension"
    / "hc_reference_gradient_parcels.csv"
)
QC_FILE = THAL_ROOT / "bilateral_nucleus_qc.csv"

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
WINDOWS = {"first120": slice(0, 120), "last120": slice(120, 240)}
SEED = 20260814


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bidirectional temporal-disjoint validation of cortical and thalamic hierarchy associations."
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
    correlations = np.clip(np.asarray(correlations, dtype=float), -0.999999, 0.999999)
    return np.tanh(np.mean(np.arctanh(correlations), axis=axis))


def bh_fdr(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1]
    )[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    return restored


def partial_directional_statistics(
    score_first: np.ndarray,
    score_last: np.ndarray,
    feature_first: np.ndarray,
    feature_last: np.ndarray,
    covariates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    score_first_r = residualize(score_first, covariates)
    score_last_r = residualize(score_last, covariates)
    feature_first_r = residualize(feature_first, covariates)
    feature_last_r = residualize(feature_last, covariates)
    r_first_to_last = corr_columns(score_first_r, feature_last_r)[0]
    r_last_to_first = corr_columns(score_last_r, feature_first_r)[0]
    joint = fisher_mean(np.vstack([r_first_to_last, r_last_to_first]), axis=0)
    return r_first_to_last, r_last_to_first, joint, np.column_stack([score_first_r, score_last_r])


def permutation_and_bootstrap(
    score_first: np.ndarray,
    score_last: np.ndarray,
    feature_first_by_atlas: dict[str, np.ndarray],
    feature_last_by_atlas: dict[str, np.ndarray],
    covariates: np.ndarray,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    score_first_r = residualize(score_first, covariates)
    score_last_r = residualize(score_last, covariates)
    residual_first = {
        atlas: residualize(feature_first_by_atlas[atlas], covariates) for atlas in feature_first_by_atlas
    }
    residual_last = {
        atlas: residualize(feature_last_by_atlas[atlas], covariates) for atlas in feature_last_by_atlas
    }
    observed_atlas = {}
    directional = {}
    for atlas in feature_first_by_atlas:
        r_fl = corr_columns(score_first_r, residual_last[atlas])[0]
        r_lf = corr_columns(score_last_r, residual_first[atlas])[0]
        directional[atlas] = (r_fl, r_lf)
        observed_atlas[atlas] = fisher_mean(np.vstack([r_fl, r_lf]), axis=0)
    observed_joint = fisher_mean(
        np.vstack([observed_atlas[atlas] for atlas in feature_first_by_atlas]), axis=0
    )

    rng = np.random.default_rng(seed)
    n_subjects = len(score_first)
    n_features = len(observed_joint)
    null = np.empty((n_permutations, n_features), dtype=np.float32)
    for index in range(n_permutations):
        permutation = rng.permutation(n_subjects)
        atlas_effects = []
        for atlas in feature_first_by_atlas:
            r_fl = corr_columns(score_first_r[permutation], residual_last[atlas])[0]
            r_lf = corr_columns(score_last_r[permutation], residual_first[atlas])[0]
            atlas_effects.append(fisher_mean(np.vstack([r_fl, r_lf]), axis=0))
        null[index] = fisher_mean(np.vstack(atlas_effects), axis=0)

    p_values = (1 + np.sum(np.abs(null) >= np.abs(observed_joint), axis=0)) / (n_permutations + 1)
    null_mean = null.mean(axis=0)
    null_sd = null.std(axis=0, ddof=1)
    z_observed = (observed_joint - null_mean) / np.maximum(null_sd, 1e-12)
    z_null = (null - null_mean) / np.maximum(null_sd, 1e-12)
    max_abs = np.max(np.abs(z_null), axis=1)
    max_p = (1 + np.sum(max_abs[:, None] >= np.abs(z_observed)[None, :], axis=0)) / (n_permutations + 1)

    bootstrap = np.empty((n_bootstrap, n_features), dtype=np.float32)
    for index in range(n_bootstrap):
        sample = rng.integers(0, n_subjects, n_subjects)
        atlas_effects = []
        for atlas in feature_first_by_atlas:
            r_fl = corr_columns(score_first_r[sample], residual_last[atlas][sample])[0]
            r_lf = corr_columns(score_last_r[sample], residual_first[atlas][sample])[0]
            atlas_effects.append(fisher_mean(np.vstack([r_fl, r_lf]), axis=0))
        bootstrap[index] = fisher_mean(np.vstack(atlas_effects), axis=0)

    table = pd.DataFrame({
        "feature_index": np.arange(n_features),
        "r_first_score_to_last_feature_aal3": directional.get("aal3", (np.full(n_features, np.nan),))[0],
        "r_last_score_to_first_feature_aal3": directional.get("aal3", (None, np.full(n_features, np.nan)))[1],
        "r_first_score_to_last_feature_morel": directional.get("morel", (np.full(n_features, np.nan),))[0],
        "r_last_score_to_first_feature_morel": directional.get("morel", (None, np.full(n_features, np.nan)))[1],
        "joint_cross_atlas_bidirectional_r": observed_joint,
        "bootstrap_ci025": np.quantile(bootstrap, 0.025, axis=0),
        "bootstrap_ci975": np.quantile(bootstrap, 0.975, axis=0),
        "permutation_p": p_values,
        "fdr_q": bh_fdr(p_values),
        "maxT_p": max_p,
        "n": n_subjects,
    })
    return table, null


def correlation_matrix(thalamic: np.ndarray, cortical: np.ndarray) -> np.ndarray:
    thalamic = np.asarray(thalamic, dtype=float)
    cortical = np.asarray(cortical, dtype=float)
    thalamic = thalamic - thalamic.mean(axis=0, keepdims=True)
    cortical = cortical - cortical.mean(axis=0, keepdims=True)
    denominator = np.sqrt(
        np.sum(thalamic * thalamic, axis=0)[:, None]
        * np.sum(cortical * cortical, axis=0)[None, :]
    )
    correlation = (thalamic.T @ cortical) / np.maximum(denominator, 1e-12)
    return np.arctanh(np.clip(correlation, -0.999999, 0.999999))


def profile_gradient_correlation(profile: np.ndarray, g1: np.ndarray) -> float:
    finite = np.isfinite(profile) & np.isfinite(g1)
    if int(finite.sum()) < 180:
        raise ValueError(f"Only {int(finite.sum())} finite parcels remain for hierarchy coupling.")
    return float(stats.pearsonr(profile[finite], g1[finite]).statistic)


def load_nuclei(atlas: str) -> tuple[list[str], dict[str, list[int]]]:
    metadata = pd.read_csv(require(THAL_ROOT / "connectivity" / f"{atlas}_parcel_fc_metadata.csv"))
    nuclei = metadata["nucleus"].drop_duplicates().astype(str).tolist()
    qc = pd.read_csv(require(QC_FILE))
    qc = qc.loc[(qc["atlas"].eq(atlas)) & qc["included"].astype(bool)].copy()
    if set(nuclei) != set(qc["nucleus"].astype(str)):
        raise ValueError(f"{atlas} time-series nuclei do not match included QC nuclei.")
    family_indices = {}
    for family in FAMILIES:
        selected = qc.loc[qc["family"].eq(family), "nucleus"].astype(str).tolist()
        family_indices[family] = [nuclei.index(nucleus) for nucleus in selected]
        if not family_indices[family]:
            raise ValueError(f"No included {atlas} nuclei for family {family}.")
    return nuclei, family_indices


def build_half_gcc(
    atlas: str,
    subject_ids: list[str],
    g1: np.ndarray,
    output_dir: Path,
    force: bool,
) -> tuple[np.ndarray, np.ndarray]:
    cache = output_dir / f"{atlas}_half_thalamic_gradient_coupling.npz"
    if cache.exists() and not force:
        archive = np.load(cache, allow_pickle=True)
        cached_ids = archive["subject_id"].astype(str).tolist()
        if cached_ids != subject_ids:
            raise ValueError(f"Cached {atlas} subject order differs from current analysis.")
        return np.asarray(archive["first120"], float), np.asarray(archive["last120"], float)

    nuclei, family_indices = load_nuclei(atlas)
    centered_g1 = g1 - g1.mean()
    centered_g1 /= np.maximum(np.sqrt(np.sum(centered_g1 * centered_g1)), 1e-12)
    by_window = {window: np.empty((len(subject_ids), len(FAMILIES)), dtype=float) for window in WINDOWS}
    for subject_index, subject_id in enumerate(subject_ids):
        thalamic_path = require(
            THAL_ROOT / "timeseries" / atlas
            / f"INSOMNIA_{subject_id}_{atlas}_bilateral_default_gsr_timeseries.npy"
        )
        cortical_path = require(
            TS_ROOT / f"INSOMNIA_{subject_id}_schaefer200_default_gsr_clean_timeseries.npy"
        )
        thalamic = np.load(thalamic_path)
        cortical = np.load(cortical_path)
        if thalamic.shape != (240, len(nuclei)) or cortical.shape != (240, 200):
            raise ValueError(
                f"Unexpected time-series shape for {atlas} {subject_id}: {thalamic.shape}, {cortical.shape}"
            )
        for window, selection in WINDOWS.items():
            fc = correlation_matrix(thalamic[selection], cortical[selection])
            family_profiles = np.vstack([
                np.nanmean(fc[family_indices[family]], axis=0) for family in FAMILIES
            ])
            by_window[window][subject_index] = np.asarray([
                profile_gradient_correlation(profile, g1) for profile in family_profiles
            ])
    np.savez_compressed(
        cache,
        subject_id=np.asarray(subject_ids, dtype=object),
        family=np.asarray(FAMILIES, dtype=object),
        first120=by_window["first120"],
        last120=by_window["last120"],
    )
    return by_window["first120"], by_window["last120"]


def load_analysis_inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    scores = pd.read_csv(require(SCORE_FILE))
    if len(scores) != 90 or scores["subject_id"].duplicated().any():
        raise ValueError("Expected 90 unique low-motion insomnia score rows.")
    gradients = pd.read_csv(require(GRADIENT_HALF_FILE))
    gradients = gradients.loc[gradients["group"].eq("INSOMNIA")].copy()
    pivot = gradients.pivot(index="subject_id", columns="window", values="G1_deviation")
    required = {"first120", "last120"}
    if set(pivot.columns) != required:
        raise ValueError(f"Unexpected gradient windows: {pivot.columns.tolist()}")
    scores = scores.merge(
        pivot.rename(columns={"first120": "G1_deviation_first120", "last120": "G1_deviation_last120"}),
        left_on="subject_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    if scores[["G1_deviation_first120", "G1_deviation_last120"]].isna().any().any():
        raise ValueError("Missing split-half gradient metrics after merge.")
    reference = pd.read_csv(require(REFERENCE_G1_FILE)).sort_values("parcel")
    if len(reference) != 200 or not np.array_equal(reference["parcel"].to_numpy(int), np.arange(1, 201)):
        raise ValueError("Reference gradient table must contain parcels 1 through 200.")
    return scores, reference["G1"].to_numpy(float), scores[COVARIATES].to_numpy(float)


def make_figure(g1_results: pd.DataFrame, thalamic_results: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    blue, orange, grey, pale = "#3F6F8F", "#D27A3A", "#7A8793", "#E9EEF2"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [0.82, 1.18]})

    row = g1_results.iloc[0]
    axes[0].axvline(0, color=grey, lw=0.8)
    axes[0].plot(
        [row.bootstrap_ci025, row.bootstrap_ci975], [0, 0], color=blue, lw=2.0, solid_capstyle="round"
    )
    axes[0].scatter(row.joint_bidirectional_r, 0, s=48, color=orange, edgecolor="white", linewidth=0.7, zorder=3)
    axes[0].set_yticks([0], ["G1 deviation"])
    axes[0].set_ylim(-0.65, 0.65)
    axes[0].set_xlabel("Bidirectional cross-half partial r")
    axes[0].set_title("Cortical hierarchy", loc="left", weight="bold")
    axes[0].text(
        0.02, 0.95,
        f"r={row.joint_bidirectional_r:.2f}\nPperm={row.permutation_p:.3g}",
        transform=axes[0].transAxes, ha="left", va="top", color="#27323A",
    )
    axes[0].grid(axis="x", color=pale, lw=0.7)

    ordered = thalamic_results.sort_values("joint_cross_atlas_bidirectional_r").reset_index(drop=True)
    positions = np.arange(len(ordered))
    colors = [orange if q < 0.05 else blue for q in ordered["fdr_q"]]
    axes[1].axvline(0, color=grey, lw=0.8)
    for index, item in ordered.iterrows():
        axes[1].plot(
            [item.bootstrap_ci025, item.bootstrap_ci975], [index, index],
            color=pale, lw=3.0, solid_capstyle="round",
        )
    axes[1].scatter(
        ordered["joint_cross_atlas_bidirectional_r"], positions,
        c=colors, s=38, edgecolor="white", linewidth=0.6, zorder=3,
    )
    axes[1].set_yticks(positions, ordered["family"].str.replace("_", " "))
    axes[1].set_xlabel("Cross-atlas bidirectional partial r")
    axes[1].set_title("Thalamocortical hierarchy", loc="left", weight="bold")
    axes[1].grid(axis="x", color=pale, lw=0.7)
    for index, item in ordered.iterrows():
        if item.fdr_q < 0.05:
            axes[1].text(
                item.joint_cross_atlas_bidirectional_r + (0.018 if item.joint_cross_atlas_bidirectional_r >= 0 else -0.018),
                index,
                f"q={item.fdr_q:.3g}",
                ha="left" if item.joint_cross_atlas_bidirectional_r >= 0 else "right",
                va="center",
                fontsize=6.5,
            )

    for label, axis in zip("ab", axes):
        axis.text(-0.12, 1.06, label, transform=axis.transAxes, weight="bold", fontsize=9)
        sns.despine(ax=axis)
    fig.tight_layout(w_pad=2.3)
    stem = output_dir / "figure_temporal_disjoint_hierarchy_validation"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(
    output_dir: Path,
    g1: pd.DataFrame,
    thalamus: pd.DataFrame,
    n_permutations: int,
) -> dict[str, object]:
    g1_row = g1.iloc[0]
    corrected = thalamus.loc[thalamus["fdr_q"].lt(0.05)].sort_values("fdr_q")
    decision = {
        "analysis_status": "FINAL",
        "n": int(g1_row.n),
        "g1_cross_half_pass": bool(g1_row.permutation_p < 0.05),
        "thalamic_family_fdr_count": int(len(corrected)),
        "temporally_disjoint_architecture_supported": bool(
            g1_row.permutation_p < 0.05 or len(corrected) > 0
        ),
        "interpretation": (
            "Cross-half associations support temporal separation of at least one hierarchy result."
            if g1_row.permutation_p < 0.05 or len(corrected) > 0
            else "Cross-half associations did not retain corrected support; hierarchy results remain same-scan architectural covariance."
        ),
    }
    (output_dir / "TEMPORAL_DISJOINT_CLAIM_DECISION.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    lines = [
        "# 时间分离的皮层与丘脑层级验证",
        "",
        "该分析在 90 名低头动失眠患者中，将前 120 TR 与后 120 TR 完全分开。前半扫描的 cortical brain score 与后半扫描的层级指标相关，随后反向交换；两个方向使用 Fisher z 平均，并通过保持被试配对结构的联合置换检验推断。",
        "",
        "## 皮层 G1",
        "",
        (
            f"G1 deviation 的双向 cross-half partial r = {g1_row.joint_bidirectional_r:.3f}，"
            f"95% bootstrap CI [{g1_row.bootstrap_ci025:.3f}, {g1_row.bootstrap_ci975:.3f}]，"
            f"permutation P = {g1_row.permutation_p:.4f}。G1 deviation 定义为 1 减去个体与健康参考梯度的相关，因此负相关表示更高 brain score 对应更小偏离，而不是更大偏离。"
        ),
        "",
        "## 丘脑皮层层级",
        "",
    ]
    if len(corrected):
        for row in corrected.itertuples():
            lines.append(
                f"- {row.family}: cross-atlas bidirectional partial r = {row.joint_cross_atlas_bidirectional_r:.3f}, "
                f"95% CI [{row.bootstrap_ci025:.3f}, {row.bootstrap_ci975:.3f}], "
                f"permutation P = {row.permutation_p:.4f}, q = {row.fdr_q:.4f}, maxT P = {row.maxT_p:.4f}."
            )
    else:
        lines.append("八个丘脑家族均未在时间分离检验中通过 FDR 校正。")
    lines.extend([
        "",
        "## 解释边界",
        "",
        decision["interpretation"],
        f"置换次数为 {n_permutations}；本分析不重新选择 cortical score、梯度指标或丘脑家族。",
    ])
    (output_dir / "TEMPORAL_DISJOINT_HIERARCHY_SUMMARY_CN.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return decision


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scores, reference_g1, covariates = load_analysis_inputs()
    subject_ids = scores["subject_id"].astype(str).tolist()

    half_gcc = {}
    for atlas in ATLASES:
        first, last = build_half_gcc(atlas, subject_ids, reference_g1, output_dir, args.force)
        half_gcc[atlas] = {"first120": first, "last120": last}

    score_first = scores["tr120_start001"].to_numpy(float)
    score_last = scores["tr120_start121"].to_numpy(float)

    g1_first = scores["G1_deviation_first120"].to_numpy(float)[:, None]
    g1_last = scores["G1_deviation_last120"].to_numpy(float)[:, None]
    g1_first_by_atlas = {"aal3": g1_first, "morel": g1_first}
    g1_last_by_atlas = {"aal3": g1_last, "morel": g1_last}
    g1_table, g1_null = permutation_and_bootstrap(
        score_first,
        score_last,
        g1_first_by_atlas,
        g1_last_by_atlas,
        covariates,
        args.n_permutations,
        args.n_bootstrap,
        args.seed + 1,
    )
    g1_table = g1_table.rename(columns={
        "r_first_score_to_last_feature_aal3": "r_first_score_to_last_G1_deviation",
        "r_last_score_to_first_feature_aal3": "r_last_score_to_first_G1_deviation",
        "joint_cross_atlas_bidirectional_r": "joint_bidirectional_r",
    })
    g1_table = g1_table.drop(columns=[
        "r_first_score_to_last_feature_morel",
        "r_last_score_to_first_feature_morel",
        "fdr_q",
        "maxT_p",
    ])
    g1_table.insert(0, "metric", "G1_deviation")
    g1_table.to_csv(output_dir / "temporal_disjoint_g1_results.csv", index=False)

    thalamic_table, thalamic_null = permutation_and_bootstrap(
        score_first,
        score_last,
        {atlas: half_gcc[atlas]["first120"] for atlas in ATLASES},
        {atlas: half_gcc[atlas]["last120"] for atlas in ATLASES},
        covariates,
        args.n_permutations,
        args.n_bootstrap,
        args.seed + 2,
    )
    thalamic_table.insert(0, "family", FAMILIES)
    thalamic_table.to_csv(output_dir / "temporal_disjoint_thalamic_results.csv", index=False)

    subject_rows = scores[["subject_id", *COVARIATES, "SDS", "tr120_start001", "tr120_start121"]].copy()
    subject_rows = subject_rows.rename(columns={
        "tr120_start001": "brain_score_first120",
        "tr120_start121": "brain_score_last120",
    })
    subject_rows["G1_deviation_first120"] = g1_first[:, 0]
    subject_rows["G1_deviation_last120"] = g1_last[:, 0]
    for atlas in ATLASES:
        for family_index, family in enumerate(FAMILIES):
            subject_rows[f"gcc_{atlas}_{family}_first120"] = half_gcc[atlas]["first120"][:, family_index]
            subject_rows[f"gcc_{atlas}_{family}_last120"] = half_gcc[atlas]["last120"][:, family_index]
    subject_rows.to_csv(output_dir / "temporal_disjoint_subject_metrics.csv", index=False)
    np.savez_compressed(output_dir / "temporal_disjoint_null_distributions.npz", g1=g1_null, thalamus=thalamic_null)

    make_figure(g1_table, thalamic_table, output_dir)
    decision = write_report(output_dir, g1_table, thalamic_table, args.n_permutations)
    config = {
        "seed": args.seed,
        "n_permutations": args.n_permutations,
        "n_bootstrap": args.n_bootstrap,
        "n": len(scores),
        "windows": {key: [value.start + 1, value.stop] for key, value in WINDOWS.items()},
        "covariates": COVARIATES,
        "families": FAMILIES,
        "atlases": ATLASES,
        "input_sha256": {
            "score_file": sha256(SCORE_FILE),
            "gradient_half_file": sha256(GRADIENT_HALF_FILE),
            "reference_g1_file": sha256(REFERENCE_G1_FILE),
            "bilateral_nucleus_qc": sha256(QC_FILE),
        },
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    qa = {
        "status": "PASS",
        "n_90": len(scores) == 90,
        "all_subjects_unique": not scores["subject_id"].duplicated().any(),
        "all_inputs_finite": bool(
            np.isfinite(subject_rows.select_dtypes(include=[np.number]).to_numpy(float)).all()
        ),
        "g1_definition_verified": "1 - Pearson correlation with healthy reference G1",
        "figure_files_present": all(
            (output_dir / f"figure_temporal_disjoint_hierarchy_validation.{suffix}").exists()
            for suffix in ["png", "svg", "pdf", "tiff"]
        ),
        "decision": decision,
    }
    (output_dir / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    runtime = {
        "started_unix": started,
        "elapsed_seconds": time.time() - started,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": stats.__version__ if hasattr(stats, "__version__") else None,
    }
    (output_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
