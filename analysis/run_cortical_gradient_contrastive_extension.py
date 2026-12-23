#!/usr/bin/env python
"""Cortical connectivity-gradient extension for the insomnia Contrastive FC study.

The analysis is deliberately anchored to the frozen Schaefer200 default/GSR
model. Healthy low-motion participants define the reference cortical gradient.
Patient-level gradient metrics are aligned to that reference and tested against
the existing out-of-fold contrastive brain score.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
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
from brainspace.datasets import load_conte69, load_gradient, load_parcellation
from brainspace.gradient import GradientMaps
from brainspace.null_models import SpinPermutations
from brainspace.utils.parcellation import reduce_by_labels
from scipy import stats


ROOT = _private_root()
BASE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
)
EDGE_PATH = BASE / "fc_edges" / "subject_fc_edges.npy"
META_PATH = BASE / "fc_edges" / "subject_fc_metadata.csv"
TABLE_PATH = BASE / "analysis_subject_table.csv"
TS_DIR = BASE / "timeseries_schaefer200_default_gsr"
LABEL_PATH = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "atlas"
    / "schaefer200_7network_labels.csv"
)
LOADING_PATH = (
    ROOT
    / "derivatives"
    / "primary_brain_projection_schaefer200"
    / "primary_lv1_parcel_loadings.csv"
)
SCORE_PATH = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_cv"
    / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
)
DEFAULT_OUT = ROOT / "derivatives" / "cortical_gradient_contrastive_extension"

N_PARCELS = 200
N_COMPONENTS = 3
LOW_MOTION_FD = 0.30
RANDOM_SEED = 20260808
GRADIENT_SPARSITY = 0.90
PRIMARY_COVARIATES = ("age", "female", "Education_years", "mean_fd")
GROUP_COVARIATES = ("age", "female", "mean_fd")
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_inputs() -> None:
    required = [EDGE_PATH, META_PATH, TABLE_PATH, LABEL_PATH, LOADING_PATH, SCORE_PATH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def bh_fdr(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    result = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return result
    order = valid[np.argsort(p[valid])]
    adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.clip(adjusted, 0, 1)
    return result


def matrix_from_edges(vector: np.ndarray) -> np.ndarray:
    matrix = np.eye(N_PARCELS, dtype=float)
    upper = np.triu_indices(N_PARCELS, 1)
    raw = np.tanh(np.asarray(vector, dtype=float))
    matrix[upper] = raw
    matrix[(upper[1], upper[0])] = raw
    return matrix


def load_subject_table() -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(META_PATH)
    meta["edge_row"] = np.arange(len(meta))
    table = pd.read_csv(TABLE_PATH, low_memory=False)
    keep = [
        "group",
        "subject_id",
        "Age",
        "Sex",
        "Education_years",
        "mean_fd",
    ]
    available = [column for column in keep if column in table.columns]
    merged = meta.merge(table[available], on=["group", "subject_id"], how="left", suffixes=("", "_table"))
    if "age" not in merged:
        merged["age"] = pd.to_numeric(merged.get("Age"), errors="coerce")
    if "female" not in merged:
        sex = merged.get("Sex").astype(str).str.lower()
        merged["female"] = sex.map({"f": 1.0, "female": 1.0, "女": 1.0, "m": 0.0, "male": 0.0, "男": 0.0})
    for column in ["age", "female", "Education_years", "mean_fd"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    edges = np.load(EDGE_PATH, mmap_mode="r")
    if edges.shape != (239, 19900) or len(merged) != 239:
        raise AssertionError(f"Unexpected FC input: edges={edges.shape}, metadata={len(merged)}")
    return merged, edges


def fit_gradient(matrix: np.ndarray, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    model = GradientMaps(
        n_components=N_COMPONENTS,
        approach="dm",
        kernel="cosine",
        alignment="procrustes" if reference is not None else None,
        random_state=RANDOM_SEED,
    )
    model.fit(matrix, sparsity=GRADIENT_SPARSITY, reference=reference)
    gradient = np.asarray(model.aligned_ if reference is not None else model.gradients_, dtype=float)
    lambdas = np.asarray(model.lambdas_, dtype=float)
    return gradient, lambdas


def canonical_gradient_parcels() -> np.ndarray:
    labels_lh, labels_rh = load_parcellation("schaefer", scale=200, join=False)
    canonical_lh, canonical_rh = load_gradient("fc", idx=0, join=False)
    labels = np.concatenate([labels_lh, labels_rh])
    canonical = np.concatenate([canonical_lh, canonical_rh])
    parcel = reduce_by_labels(canonical, labels, red_op="mean", target_labels=np.arange(1, 201))
    return np.asarray(parcel, dtype=float)


def orient_reference(reference: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    labels = pd.read_csv(LABEL_PATH).sort_values("parcel")
    canonical = canonical_gradient_parcels()
    finite = np.isfinite(canonical)
    correlations = [
        stats.spearmanr(reference[finite, k], canonical[finite]).statistic
        for k in range(N_COMPONENTS)
    ]
    best = int(np.nanargmax(np.abs(correlations)))
    if best != 0:
        reference[:, [0, best]] = reference[:, [best, 0]]
        correlations[0], correlations[best] = correlations[best], correlations[0]
    if correlations[0] < 0:
        reference[:, 0] *= -1
        correlations[0] *= -1
    network_means = labels.assign(G1=reference[:, 0]).groupby("network")["G1"].mean()
    if network_means.get("Default", 0.0) < np.mean([network_means.get("Vis", 0.0), network_means.get("SomMot", 0.0)]):
        reference[:, 0] *= -1
        correlations[0] *= -1
    return reference, {
        "canonical_spearman_g1": float(correlations[0]),
        "source_component_for_g1": best + 1,
    }


def align_component_signs(gradient: np.ndarray, reference: np.ndarray) -> np.ndarray:
    aligned = gradient.copy()
    for component in range(N_COMPONENTS):
        if stats.pearsonr(aligned[:, component], reference[:, component]).statistic < 0:
            aligned[:, component] *= -1
    return aligned


def metric_rows(
    metadata: pd.Series,
    gradient: np.ndarray,
    lambdas: np.ndarray,
    reference: np.ndarray,
    labels: pd.DataFrame,
    window: str = "full",
) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "group": metadata["group"],
        "subject_id": metadata["subject_id"],
        "window": window,
        "age": metadata["age"],
        "female": metadata["female"],
        "Education_years": metadata["Education_years"],
        "mean_fd": metadata["mean_fd"],
    }
    explained = lambdas / np.sum(np.maximum(lambdas, 0)) if np.sum(np.maximum(lambdas, 0)) > 0 else np.full_like(lambdas, np.nan)
    for component in range(N_COMPONENTS):
        values = gradient[:, component]
        ref = reference[:, component]
        row[f"G{component + 1}_range"] = float(np.ptp(values))
        row[f"G{component + 1}_dispersion"] = float(np.std(values, ddof=1))
        row[f"G{component + 1}_deviation"] = float(1.0 - stats.pearsonr(values, ref).statistic)
        row[f"G{component + 1}_explained_ratio"] = float(explained[component])
        for network in NETWORK_ORDER:
            mask = labels["network"].eq(network).to_numpy()
            row[f"G{component + 1}_{network}_mean"] = float(np.mean(values[mask]))
    row["G1_default_sensory_separation"] = float(
        row["G1_Default_mean"] - np.mean([row["G1_Vis_mean"], row["G1_SomMot_mean"]])
    )
    return row


def residualize(values: np.ndarray, table: pd.DataFrame, covariates: tuple[str, ...]) -> np.ndarray:
    design = [np.ones(len(table), dtype=float)]
    for covariate in covariates:
        vector = pd.to_numeric(table[covariate], errors="coerce").to_numpy(float)
        if covariate != "female":
            vector = vector - np.nanmean(vector)
        design.append(vector)
    matrix = np.column_stack(design)
    return values - matrix @ (np.linalg.pinv(matrix) @ values)


def partial_association(
    x: np.ndarray,
    y: np.ndarray,
    table: pd.DataFrame,
    covariates: tuple[str, ...],
    n_perm: int,
    seed_offset: int,
) -> dict[str, float | int]:
    complete = np.isfinite(x) & np.isfinite(y)
    for covariate in covariates:
        complete &= np.isfinite(pd.to_numeric(table[covariate], errors="coerce").to_numpy(float))
    work = table.loc[complete].reset_index(drop=True)
    xr = residualize(np.asarray(x)[complete], work, covariates)
    yr = residualize(np.asarray(y)[complete], work, covariates)
    observed, analytic_p = stats.pearsonr(xr, yr)
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    null = np.empty(n_perm, dtype=float)
    for permutation in range(n_perm):
        null[permutation] = stats.pearsonr(xr, yr[rng.permutation(len(yr))]).statistic
    p_perm = (np.sum(np.abs(null) >= abs(observed)) + 1) / (n_perm + 1)
    return {
        "partial_r": float(observed),
        "analytic_p": float(analytic_p),
        "permutation_p": float(p_perm),
        "n": int(len(work)),
    }


def parcel_centroids() -> tuple[np.ndarray, np.ndarray]:
    sphere_lh, sphere_rh = load_conte69(as_sphere=True, with_normals=False, join=False)
    labels_lh, labels_rh = load_parcellation("schaefer", scale=200, join=False)

    def centroids(points: np.ndarray, labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
        result = []
        for parcel_id in ids:
            center = np.mean(points[labels == parcel_id], axis=0)
            result.append(center / np.linalg.norm(center))
        return np.asarray(result)

    return (
        centroids(np.asarray(sphere_lh.Points), labels_lh, np.arange(1, 101)),
        centroids(np.asarray(sphere_rh.Points), labels_rh, np.arange(101, 201)),
    )


def spin_test(x: np.ndarray, y: np.ndarray, n_spins: int, seed_offset: int) -> dict[str, float | int]:
    observed = float(stats.spearmanr(x, y).statistic)
    points_lh, points_rh = parcel_centroids()
    spinner = SpinPermutations(unique=True, n_rep=n_spins, random_state=RANDOM_SEED + seed_offset)
    spinner.fit(points_lh, points_rh=points_rh)
    randomized_lh, randomized_rh = spinner.randomize(x[:100], x[100:])
    randomized = np.hstack([randomized_lh, randomized_rh])
    null = np.asarray([stats.spearmanr(row, y).statistic for row in randomized], dtype=float)
    p = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (n_spins + 1))
    return {"spearman_r": observed, "spin_p": p, "n_spins": n_spins}


def icc_2_1(first: np.ndarray, second: np.ndarray) -> float:
    data = np.column_stack([first, second]).astype(float)
    n, k = data.shape
    grand = data.mean()
    subject_mean = data.mean(axis=1)
    rater_mean = data.mean(axis=0)
    ms_subject = k * np.sum((subject_mean - grand) ** 2) / (n - 1)
    ms_rater = n * np.sum((rater_mean - grand) ** 2) / (k - 1)
    residual = data - subject_mean[:, None] - rater_mean[None, :] + grand
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    return float((ms_subject - ms_error) / (ms_subject + (k - 1) * ms_error + k * (ms_rater - ms_error) / n))


def timeseries_path(group: str, subject_id: str) -> Path:
    return TS_DIR / f"{group}_{subject_id}_schaefer200_default_gsr_clean_timeseries.npy"


def plot_results(
    out_dir: Path,
    reference: np.ndarray,
    labels: pd.DataFrame,
    spatial: pd.DataFrame,
    associations: pd.DataFrame,
    reliability: pd.DataFrame,
) -> None:
    sns.set_theme(style="white", context="paper", font_scale=1.0)
    palette = {"blue": "#356A9A", "orange": "#D97924", "gray": "#AEB8C2"}
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.6), constrained_layout=True)

    network = labels.assign(G1=reference[:, 0]).groupby("network", as_index=False)["G1"].mean()
    network["network"] = pd.Categorical(network["network"], NETWORK_ORDER, ordered=True)
    network = network.sort_values("network")
    sns.barplot(data=network, x="network", y="G1", color=palette["blue"], ax=axes[0, 0])
    axes[0, 0].axhline(0, color="#59636D", lw=0.8)
    axes[0, 0].tick_params(axis="x", rotation=35)
    axes[0, 0].set(xlabel="Yeo 7 network", ylabel="Mean reference G1", title="HC cortical hierarchy")

    loading = pd.read_csv(LOADING_PATH).sort_values("parcel")
    axes[0, 1].scatter(reference[:, 0], loading["parcel_signed_loading"], s=18, alpha=0.72, color=palette["blue"], edgecolor="none")
    sns.regplot(x=reference[:, 0], y=loading["parcel_signed_loading"], scatter=False, color=palette["orange"], ax=axes[0, 1])
    signed = spatial.loc[spatial["test"].eq("signed_loading_vs_G1")].iloc[0]
    axes[0, 1].text(0.03, 0.97, f"rho={signed.spearman_r:.3f}\nspin P={signed.spin_p:.4f}", transform=axes[0, 1].transAxes, va="top")
    axes[0, 1].set(xlabel="HC reference G1", ylabel="Signed parcel loading", title="Contrastive map alignment")

    ordered = associations.sort_values("partial_r")
    colors = [palette["orange"] if q < 0.05 else palette["blue"] for q in ordered["q"]]
    axes[1, 0].hlines(np.arange(len(ordered)), 0, ordered["partial_r"], color="#C9D3DC", lw=2)
    axes[1, 0].scatter(ordered["partial_r"], np.arange(len(ordered)), c=colors, s=45, zorder=3)
    axes[1, 0].axvline(0, color="#59636D", lw=0.8)
    axes[1, 0].set_yticks(np.arange(len(ordered)), ordered["metric"].str.replace("_", " "))
    axes[1, 0].set(xlabel="Partial r with contrastive brain score", ylabel="", title="Patient gradient metrics")

    rel = reliability.copy()
    axes[1, 1].barh(np.arange(len(rel)), rel["icc_2_1"], color=palette["blue"])
    axes[1, 1].axvline(0.40, color=palette["orange"], ls="--", lw=1, label="ICC 0.40")
    axes[1, 1].set_yticks(np.arange(len(rel)), rel["metric"].str.replace("_", " "))
    axes[1, 1].set_xlim(-0.1, 1.0)
    axes[1, 1].set(xlabel="Split-half ICC(2,1)", ylabel="", title="Gradient metric reliability")
    axes[1, 1].legend(frameon=False, loc="lower right")

    for index, ax in enumerate(axes.flat):
        ax.text(-0.13, 1.08, "abcd"[index], transform=ax.transAxes, fontweight="bold", fontsize=11)
        sns.despine(ax=ax)
    for suffix in ["png", "svg", "pdf", "tiff"]:
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if suffix in {"png", "tiff"}:
            kwargs["dpi"] = 450
        if suffix == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(out_dir / f"figure_cortical_gradient_extension.{suffix}", **kwargs)
    plt.close(fig)


def main() -> None:
    global GRADIENT_SPARSITY
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-spins", type=int, default=10000)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--sparsity", type=float, default=0.90)
    parser.add_argument("--skip-split-half", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.sparsity < 1.0:
        raise ValueError("--sparsity must be in [0, 1)")
    GRADIENT_SPARSITY = float(args.sparsity)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    require_inputs()
    started = time.time()

    table, edges = load_subject_table()
    labels = pd.read_csv(LABEL_PATH).sort_values("parcel").reset_index(drop=True)
    low_motion = table["mean_fd"].le(LOW_MOTION_FD)
    hc_mask = table["group"].eq("HC") & low_motion & table[["age", "female", "mean_fd"]].notna().all(axis=1)
    if int(hc_mask.sum()) != 95:
        raise AssertionError(f"Expected 95 low-motion HC, found {int(hc_mask.sum())}")

    reference_path = out_dir / "hc_reference_gradients.npy"
    if reference_path.exists() and not args.force:
        reference = np.load(reference_path)
        reference_qc = json.loads((out_dir / "hc_reference_gradient_qc.json").read_text(encoding="utf-8"))
    else:
        log("Building low-motion HC reference gradient")
        hc_matrices = [matrix_from_edges(edges[row]) for row in table.loc[hc_mask, "edge_row"].astype(int)]
        reference, reference_lambdas = fit_gradient(np.mean(hc_matrices, axis=0))
        reference, orientation = orient_reference(reference)
        reference_qc = {
            **orientation,
            "n_hc": int(hc_mask.sum()),
            "lambdas": reference_lambdas.tolist(),
        }
        np.save(reference_path, reference)
        (out_dir / "hc_reference_gradient_qc.json").write_text(json.dumps(reference_qc, indent=2), encoding="utf-8")

    metrics_path = out_dir / "subject_cortical_gradient_metrics.csv"
    if metrics_path.exists() and not args.force:
        subject_metrics = pd.read_csv(metrics_path)
    else:
        rows = []
        for position, metadata in table.iterrows():
            gradient, lambdas = fit_gradient(matrix_from_edges(edges[int(metadata.edge_row)]), reference=reference)
            gradient = align_component_signs(gradient, reference)
            rows.append(metric_rows(metadata, gradient, lambdas, reference, labels))
            if (position + 1) % 25 == 0 or position + 1 == len(table):
                log(f"Full-scan gradients {position + 1}/{len(table)}")
        subject_metrics = pd.DataFrame(rows)
        subject_metrics.to_csv(metrics_path, index=False)

    loading = pd.read_csv(LOADING_PATH).sort_values("parcel")
    spatial_rows = []
    spatial_rows.append({"test": "signed_loading_vs_G1", **spin_test(loading["parcel_signed_loading"].to_numpy(float), reference[:, 0], args.n_spins, 1)})
    centered_g1 = np.abs(stats.zscore(reference[:, 0]))
    spatial_rows.append({"test": "absolute_loading_vs_G1_extremity", **spin_test(loading["parcel_abs_loading"].to_numpy(float), centered_g1, args.n_spins, 2)})
    spatial = pd.DataFrame(spatial_rows)
    spatial.to_csv(out_dir / "gradient_loading_spatial_associations.csv", index=False)

    scores = pd.read_csv(SCORE_PATH)
    score_col = "predicted_lv1_brain_score_sds_aligned"
    patients = subject_metrics.loc[subject_metrics["group"].eq("INSOMNIA")].merge(
        scores[["subject_id", score_col, "SDS", "SAS", "HAMA"]],
        on="subject_id",
        how="inner",
        validate="one_to_one",
    )
    if len(patients) != 90:
        raise AssertionError(f"Expected 90 primary patients, found {len(patients)}")
    primary_metrics = [
        "G1_range",
        "G1_dispersion",
        "G1_default_sensory_separation",
        "G1_deviation",
    ]
    association_rows = []
    for index, metric in enumerate(primary_metrics):
        result = partial_association(
            patients[metric].to_numpy(float),
            patients[score_col].to_numpy(float),
            patients,
            PRIMARY_COVARIATES,
            args.n_permutations,
            100 + index,
        )
        association_rows.append({"metric": metric, "family": "prespecified_G1", **result})
    for component in [2, 3]:
        for suffix in ["range", "dispersion", "deviation"]:
            metric = f"G{component}_{suffix}"
            result = partial_association(
                patients[metric].to_numpy(float),
                patients[score_col].to_numpy(float),
                patients,
                PRIMARY_COVARIATES,
                args.n_permutations,
                200 + 10 * component + len(association_rows),
            )
            association_rows.append({"metric": metric, "family": "secondary_G2_G3", **result})
    associations = pd.DataFrame(association_rows)
    associations["q"] = np.nan
    for family, index in associations.groupby("family").groups.items():
        associations.loc[index, "q"] = bh_fdr(associations.loc[index, "permutation_p"].to_numpy(float))
    associations.to_csv(out_dir / "gradient_brain_score_associations.csv", index=False)

    group_rows = []
    low_motion_metrics = subject_metrics.loc[subject_metrics["mean_fd"].le(LOW_MOTION_FD)].reset_index(drop=True)
    for index, metric in enumerate(primary_metrics):
        result = partial_association(
            low_motion_metrics[metric].to_numpy(float),
            low_motion_metrics["group"].eq("INSOMNIA").astype(float).to_numpy(),
            low_motion_metrics,
            GROUP_COVARIATES,
            args.n_permutations,
            300 + index,
        )
        group_rows.append({"metric": metric, **result})
    group_results = pd.DataFrame(group_rows)
    group_results["q"] = bh_fdr(group_results["permutation_p"].to_numpy(float))
    group_results.to_csv(out_dir / "gradient_group_comparisons.csv", index=False)

    reliability_rows = []
    split_path = out_dir / "split_half_gradient_metrics.csv"
    if not args.skip_split_half:
        if split_path.exists() and not args.force:
            split = pd.read_csv(split_path)
        else:
            split_rows = []
            patient_meta = table.merge(scores[["subject_id"]], on="subject_id", how="inner")
            patient_meta = patient_meta.loc[patient_meta["group"].eq("INSOMNIA")].reset_index(drop=True)
            for position, metadata in patient_meta.iterrows():
                ts = np.load(timeseries_path(metadata.group, metadata.subject_id))
                if ts.shape != (240, 200):
                    raise AssertionError(f"Unexpected time-series shape for {metadata.subject_id}: {ts.shape}")
                for window, segment in [("first120", ts[:120]), ("last120", ts[120:])]:
                    corr = np.corrcoef(segment, rowvar=False)
                    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
                    np.fill_diagonal(corr, 1.0)
                    gradient, lambdas = fit_gradient(corr, reference=reference)
                    gradient = align_component_signs(gradient, reference)
                    split_rows.append(metric_rows(metadata, gradient, lambdas, reference, labels, window=window))
                if (position + 1) % 15 == 0 or position + 1 == len(patient_meta):
                    log(f"Split-half gradients {position + 1}/{len(patient_meta)}")
            split = pd.DataFrame(split_rows)
            split.to_csv(split_path, index=False)
        for metric in primary_metrics:
            wide = split.pivot(index="subject_id", columns="window", values=metric).dropna()
            pearson = stats.pearsonr(wide["first120"], wide["last120"])
            spearman = stats.spearmanr(wide["first120"], wide["last120"])
            reliability_rows.append(
                {
                    "metric": metric,
                    "n": len(wide),
                    "pearson_r": float(pearson.statistic),
                    "pearson_p": float(pearson.pvalue),
                    "spearman_r": float(spearman.statistic),
                    "spearman_p": float(spearman.pvalue),
                    "icc_2_1": icc_2_1(wide["first120"].to_numpy(), wide["last120"].to_numpy()),
                }
            )
    reliability = pd.DataFrame(reliability_rows)
    reliability.to_csv(out_dir / "gradient_split_half_reliability.csv", index=False)

    network_reference = labels.assign(G1=reference[:, 0], G2=reference[:, 1], G3=reference[:, 2]).groupby("network", as_index=False)[["G1", "G2", "G3"]].mean()
    network_reference.to_csv(out_dir / "hc_reference_gradient_network_means.csv", index=False)
    parcel_reference = labels.copy()
    for component in range(N_COMPONENTS):
        parcel_reference[f"G{component + 1}"] = reference[:, component]
    parcel_reference.to_csv(out_dir / "hc_reference_gradient_parcels.csv", index=False)

    if reliability.empty:
        reliability = pd.DataFrame({"metric": primary_metrics, "icc_2_1": [np.nan] * len(primary_metrics)})
    plot_results(out_dir, reference, labels, spatial, associations.loc[associations["family"].eq("prespecified_G1")], reliability)

    spatial_pass = bool((spatial["spin_p"] < 0.05).any())
    subject_pass = bool(((associations["family"].eq("prespecified_G1")) & (associations["q"] < 0.05)).any())
    reliable_metrics = set(reliability.loc[reliability["icc_2_1"] >= 0.40, "metric"])
    reliable_subject_pass = any(
        row.metric in reliable_metrics and row.q < 0.05
        for row in associations.loc[associations["family"].eq("prespecified_G1")].itertuples()
    )
    decision = {
        "reference_gradient_qc_pass": bool(abs(reference_qc["canonical_spearman_g1"]) >= 0.50),
        "spatial_hierarchy_alignment_pass": spatial_pass,
        "patient_metric_association_pass": subject_pass,
        "patient_metric_reliability_and_association_pass": reliable_subject_pass,
        "recommended_placement": (
            "main_text_short_subsection" if spatial_pass and reliable_subject_pass else
            "network_localization_paragraph_or_supplement" if spatial_pass else
            "negative_sensitivity_only"
        ),
    }
    (out_dir / "GRADIENT_CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    report = [
        "# Contrastive FC 皮层连接梯度补强分析",
        "",
        "## 分析目的",
        "",
        "本分析检验现有 SDS 相关 Schaefer200 Contrastive FC 维度是否沿健康皮层从感觉运动系统到跨模态系统的宏观功能层级组织。该分析描述 cortical parcel geometry，与现有 subject-level connectome manifold 不同。",
        "",
        "## 样本与方法",
        "",
        f"- 健康参考梯度：低头动 HC n = {int(hc_mask.sum())}。",
        "- 患者主关联：低头动且表型完整 INSOMNIA n = 90。",
        "- Schaefer200 default/GSR；diffusion map、cosine affinity、90% sparsity、Procrustes alignment。",
        f"- 空间检验：{args.n_spins:,} 次双半球 spin permutation。",
        f"- 患者关联：{args.n_permutations:,} 次 Freedman-Lane 风格残差置换并做 FDR。",
        "",
        "## 健康参考梯度 QC",
        "",
        f"与 BrainSpace canonical principal FC gradient 的 Spearman rho = {reference_qc['canonical_spearman_g1']:.3f}。",
        "",
        "## Contrastive parcel loading 与皮层层级",
        "",
        spatial.to_markdown(index=False),
        "",
        "## 患者 gradient metrics 与主 brain score",
        "",
        associations.to_markdown(index=False),
        "",
        "## 前后半段可靠性",
        "",
        reliability.to_markdown(index=False),
        "",
        "## 决策",
        "",
        f"- 建议放置位置：**{decision['recommended_placement']}**。",
        "- 该分析是主 Contrastive FC 维度的层级几何解释，不作为新的独立临床预测模型。",
    ]
    (out_dir / "CORTICAL_GRADIENT_CONTRASTIVE_SUMMARY_CN.md").write_text("\n".join(report), encoding="utf-8")

    config = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "inputs": {str(path): sha256(path) for path in [EDGE_PATH, META_PATH, TABLE_PATH, LABEL_PATH, LOADING_PATH, SCORE_PATH]},
        "parameters": {
            "n_spins": args.n_spins,
            "n_permutations": args.n_permutations,
            "random_seed": RANDOM_SEED,
            "low_motion_mean_fd": LOW_MOTION_FD,
            "gradient_sparsity": GRADIENT_SPARSITY,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "brainspace": importlib.metadata.version("brainspace"),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scipy": importlib.metadata.version("scipy"),
        },
        "runtime_seconds": time.time() - started,
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    log(f"Completed gradient extension in {config['runtime_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
