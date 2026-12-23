#!/usr/bin/env python
"""Spatial-scale stability extension for the insomnia Contrastive FC study.

This script performs two prespecified analyses without refitting the frozen
clinical model:

1. Re-summarize 500 full-pipeline edge-loading bootstrap maps at the Yeo 7
   network-pair scale, where stability is assessed relatively rather than by
   testing whether non-negative absolute loadings exceed zero.
2. Replace the locally estimated healthy-control cortical G1 with the external
   canonical BrainSpace G1 and repeat participant-level cortical and bilateral
   thalamic hierarchy associations in the 90-patient low-motion sample.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from brainspace.datasets import load_gradient, load_parcellation
from brainspace.gradient import GradientMaps
from scipy import stats


ROOT = _private_root()
OUT = ROOT / "derivatives" / "contrastive_fc_scale_stability_extension"
SMOKE_OUT = ROOT / "derivatives" / "contrastive_fc_scale_stability_extension_smoke"

UNCERTAINTY = ROOT / "derivatives" / "contrastive_fc_uncertainty_extension"
BOOTSTRAP_MAPS = UNCERTAINTY / "bootstrap" / "full_pipeline_edge_maps.npy"
EDGE_META = (
    ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200"
    / "default_gsr" / "fc_edges" / "schaefer200_edge_metadata.csv"
)
ORIGINAL_EDGE = (
    ROOT / "derivatives" / "primary_brain_projection_schaefer200"
    / "primary_lv1_edge_loadings.csv"
)
FC_EDGES = (
    ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200"
    / "default_gsr" / "fc_edges" / "subject_fc_edges.npy"
)
FC_META = (
    ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200"
    / "default_gsr" / "fc_edges" / "subject_fc_metadata.csv"
)
ANALYSIS_TABLE = (
    ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200"
    / "default_gsr" / "analysis_subject_table.csv"
)
SCORE_FILE = (
    ROOT / "derivatives" / "contrastive_fc_pls_cv"
    / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
)
LOCAL_GRADIENT_DIR = ROOT / "derivatives" / "cortical_gradient_contrastive_extension"
LOCAL_METRICS = LOCAL_GRADIENT_DIR / "subject_cortical_gradient_metrics.csv"
LOCAL_REFERENCE = LOCAL_GRADIENT_DIR / "hc_reference_gradient_parcels.csv"
LOCAL_GRADIENT_ASSOCIATIONS = LOCAL_GRADIENT_DIR / "gradient_brain_score_associations.csv"

THALAMUS = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
THALAMUS_QC = THALAMUS / "bilateral_nucleus_qc.csv"
LOCAL_HIERARCHY = ROOT / "derivatives" / "hierarchical_circuit_extension"
LOCAL_THALAMIC_RESULTS = LOCAL_HIERARCHY / "thalamic_gradient_coupling_brain_score_results.csv"

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
FAMILIES = [
    "anterior", "mediodorsal", "intralaminar_midline", "ventral_motor",
    "ventral_sensory", "lateral_posterior", "pulvinar", "geniculate",
]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
SCORE_COLUMN = "brain_score_schaefer200_default_gsr_low_motion_cpc10"
SEED = 20260820


@dataclass(frozen=True)
class Config:
    n_permutations: int
    smoke_test: bool
    force: bool
    seed: int = SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def bh_fdr(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return result
    order = valid[np.argsort(values[valid])]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.clip(adjusted, 0, 1)
    return result


def residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    covariates = np.asarray(covariates, dtype=float)
    design = np.column_stack([np.ones(len(covariates)), covariates])
    return values - design @ (np.linalg.pinv(design) @ values)


def partial_association(
    x: np.ndarray,
    y: np.ndarray,
    table: pd.DataFrame,
    n_permutations: int,
    seed: int,
) -> tuple[dict[str, float | int], np.ndarray]:
    complete = np.isfinite(x) & np.isfinite(y)
    for covariate in COVARIATES:
        complete &= np.isfinite(pd.to_numeric(table[covariate], errors="coerce").to_numpy(float))
    work = table.loc[complete].reset_index(drop=True)
    cov = work[COVARIATES].to_numpy(float)
    xr = residualize(np.asarray(x)[complete], cov)[:, 0]
    yr = residualize(np.asarray(y)[complete], cov)[:, 0]
    observed, analytic_p = stats.pearsonr(xr, yr)
    xr /= max(np.sqrt(np.sum(xr * xr)), 1e-12)
    yr /= max(np.sqrt(np.sum(yr * yr)), 1e-12)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=np.float32)
    for start in range(0, n_permutations, 1000):
        size = min(1000, n_permutations - start)
        permutations = np.column_stack([rng.permutation(len(yr)) for _ in range(size)])
        null[start:start + size] = xr @ yr[permutations]
    permutation_p = (1 + np.sum(np.abs(null) >= abs(observed))) / (n_permutations + 1)
    return {
        "partial_r": float(observed),
        "analytic_p": float(analytic_p),
        "permutation_p": float(permutation_p),
        "n": int(len(work)),
    }, null


def canonical_g1_parcels() -> np.ndarray:
    labels_lh, labels_rh = load_parcellation("schaefer", scale=200, join=False)
    gradient_lh, gradient_rh = load_gradient("fc", idx=0, join=False)
    labels = np.concatenate([labels_lh, labels_rh])
    gradient = np.concatenate([gradient_lh, gradient_rh])
    # Canonical Conte69 gradients contain medial-wall NaNs. BrainSpace's
    # reduce_by_labels(mean) propagates those NaNs to otherwise valid parcels,
    # so use an explicit finite-vertex mean for each Schaefer parcel.
    parcels = np.asarray([
        np.nanmean(gradient[labels == parcel]) for parcel in range(1, 201)
    ], dtype=float)
    if not np.isfinite(parcels).all():
        missing = (np.flatnonzero(~np.isfinite(parcels)) + 1).tolist()
        raise ValueError(f"Canonical G1 is unavailable for Schaefer parcels: {missing}")
    network_labels = pd.read_csv(require(LOCAL_REFERENCE)).sort_values("parcel")
    means = network_labels.assign(canonical_G1=parcels).groupby("network")["canonical_G1"].mean()
    if means.get("Default", 0.0) < np.mean([means.get("Vis", 0.0), means.get("SomMot", 0.0)]):
        parcels *= -1
    return parcels


def matrix_from_edges(vector: np.ndarray) -> np.ndarray:
    matrix = np.eye(200, dtype=float)
    upper = np.triu_indices(200, 1)
    correlation = np.tanh(np.asarray(vector, dtype=float))
    matrix[upper] = correlation
    matrix[(upper[1], upper[0])] = correlation
    return matrix


def fit_subject_canonical_g1(matrix: np.ndarray, canonical: np.ndarray) -> tuple[np.ndarray, bool]:
    model = GradientMaps(
        n_components=1,
        approach="dm",
        kernel="cosine",
        alignment="procrustes",
        random_state=SEED,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(matrix, sparsity=0.90, reference=canonical[:, None])
    graph_warning = any("not fully connected" in str(item.message) for item in caught)
    gradient = np.asarray(model.aligned_, dtype=float).reshape(200)
    if stats.pearsonr(gradient, canonical).statistic < 0:
        gradient *= -1
    return gradient, graph_warning


def load_patient_table() -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(require(FC_META))
    meta["edge_row"] = np.arange(len(meta))
    table = pd.read_csv(require(ANALYSIS_TABLE), low_memory=False)
    available = [column for column in [
        "group", "subject_id", "Age", "Sex", "Education_years", "mean_fd"
    ] if column in table.columns]
    merged = meta.merge(table[available], on=["group", "subject_id"], how="left", suffixes=("", "_table"))
    merged["age"] = pd.to_numeric(merged.get("age", merged.get("Age")), errors="coerce")
    if "female" not in merged:
        sex = merged.get("Sex").astype(str).str.lower()
        merged["female"] = sex.map({"f": 1.0, "female": 1.0, "女": 1.0, "m": 0.0, "male": 0.0, "男": 0.0})
    for column in ["age", "female", "Education_years", "mean_fd"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    scores = pd.read_csv(require(SCORE_FILE))
    score_column = "predicted_lv1_brain_score_sds_aligned"
    patients = merged.loc[merged.group.eq("INSOMNIA")].merge(
        scores[["subject_id", score_column]],
        on="subject_id",
        how="inner",
        validate="one_to_one",
    )
    patients = patients.rename(columns={score_column: SCORE_COLUMN}).reset_index(drop=True)
    if len(patients) != 90:
        raise AssertionError(f"Expected 90 low-motion phenotype-complete patients, found {len(patients)}")
    edges = np.load(require(FC_EDGES), mmap_mode="r")
    if edges.shape != (239, 19_900):
        raise AssertionError(f"Unexpected FC edge matrix {edges.shape}")
    return patients, edges


def run_network_stability(out: Path, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_path = out / "network" / "network_pair_relative_stability.csv"
    profile_path = out / "network" / "network_profile_similarity.csv"
    long_path = out / "network" / "network_pair_bootstrap_long.csv"
    if summary_path.exists() and profile_path.exists() and long_path.exists() and not config.force:
        return pd.read_csv(summary_path), pd.read_csv(profile_path)

    edge_meta = pd.read_csv(require(EDGE_META)).sort_values("edge_index").reset_index(drop=True)
    original = pd.read_csv(require(ORIGINAL_EDGE)).sort_values("edge_index").reset_index(drop=True)
    maps = np.load(require(BOOTSTRAP_MAPS), mmap_mode="r")
    n_bootstrap = 20 if config.smoke_test else maps.shape[0]
    maps = np.asarray(maps[:n_bootstrap], dtype=float)
    if maps.shape[1] != len(edge_meta) or len(original) != len(edge_meta):
        raise AssertionError("Bootstrap maps and edge metadata are misaligned")

    pairs = sorted(edge_meta.network_pair.unique())
    if len(pairs) != 28:
        raise AssertionError(f"Expected 28 Yeo7 network pairs, found {len(pairs)}")
    pair_indices = {pair: np.flatnonzero(edge_meta.network_pair.eq(pair).to_numpy()) for pair in pairs}
    original_vector = np.asarray([
        np.mean(np.abs(original.lv1_edge_loading.to_numpy(float)[pair_indices[pair]]))
        for pair in pairs
    ])
    profiles = np.column_stack([
        np.mean(np.abs(maps[:, pair_indices[pair]]), axis=1) for pair in pairs
    ])
    shares = profiles / np.maximum(profiles.sum(axis=1, keepdims=True), 1e-12)
    median_contribution = np.median(profiles, axis=1, keepdims=True)
    enrichment = profiles - median_contribution
    ranks = np.empty_like(profiles, dtype=int)
    for row in range(len(profiles)):
        order = np.argsort(-profiles[row], kind="stable")
        ranks[row, order] = np.arange(1, len(pairs) + 1)

    similarities = np.asarray([
        stats.spearmanr(profile, original_vector).statistic for profile in profiles
    ])
    profile_result = pd.DataFrame({
        "n_bootstrap": [n_bootstrap],
        "median_spearman_rho": [float(np.median(similarities))],
        "ci025": [float(np.quantile(similarities, 0.025))],
        "ci975": [float(np.quantile(similarities, 0.975))],
        "positive_fraction": [float(np.mean(similarities > 0))],
    })
    profile_result.to_csv(profile_path, index=False)

    rows = []
    long_rows = []
    for index, pair in enumerate(pairs):
        rows.append({
            "network_pair": pair,
            "original_absolute_contribution": original_vector[index],
            "bootstrap_median_absolute_contribution": np.median(profiles[:, index]),
            "absolute_ci025": np.quantile(profiles[:, index], 0.025),
            "absolute_ci975": np.quantile(profiles[:, index], 0.975),
            "median_rank": np.median(ranks[:, index]),
            "rank_ci025": np.quantile(ranks[:, index], 0.025),
            "rank_ci975": np.quantile(ranks[:, index], 0.975),
            "top1_probability": np.mean(ranks[:, index] <= 1),
            "top3_probability": np.mean(ranks[:, index] <= 3),
            "top5_probability": np.mean(ranks[:, index] <= 5),
            "median_contribution_share": np.median(shares[:, index]),
            "share_ci025": np.quantile(shares[:, index], 0.025),
            "share_ci975": np.quantile(shares[:, index], 0.975),
            "median_relative_enrichment": np.median(enrichment[:, index]),
            "enrichment_ci025": np.quantile(enrichment[:, index], 0.025),
            "enrichment_ci975": np.quantile(enrichment[:, index], 0.975),
            "enrichment_positive_probability": np.mean(enrichment[:, index] > 0),
            "n_bootstrap": n_bootstrap,
        })
        for bootstrap in range(n_bootstrap):
            long_rows.append({
                "bootstrap": bootstrap,
                "network_pair": pair,
                "mean_absolute_loading": profiles[bootstrap, index],
                "contribution_share": shares[bootstrap, index],
                "relative_enrichment": enrichment[bootstrap, index],
                "rank": ranks[bootstrap, index],
            })
    summary = pd.DataFrame(rows).sort_values("original_absolute_contribution", ascending=False)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(long_rows).to_csv(long_path, index=False)
    np.savez_compressed(
        out / "network" / "network_profile_bootstrap_arrays.npz",
        network_pairs=np.asarray(pairs),
        original_profile=original_vector,
        bootstrap_profiles=profiles.astype(np.float32),
        bootstrap_shares=shares.astype(np.float32),
        bootstrap_ranks=ranks.astype(np.int16),
        profile_similarities=similarities.astype(np.float32),
    )
    return summary, profile_result


def load_family_profiles(atlas: str, patient_ids: list[str]) -> np.ndarray:
    archive = np.load(
        require(THALAMUS / "connectivity" / f"{atlas}_subject_parcel_fc.npz"),
        allow_pickle=True,
    )
    archive_ids = archive["subject_id"].astype(str)
    fc = np.asarray(archive["fc"], dtype=float)
    metadata = pd.read_csv(require(THALAMUS / "connectivity" / f"{atlas}_parcel_fc_metadata.csv"))
    nuclei = metadata.nucleus.drop_duplicates().tolist()
    qc = pd.read_csv(require(THALAMUS_QC))
    qc = qc.loc[(qc.atlas.eq(atlas)) & qc.included.astype(bool)].copy()
    position = {subject: index for index, subject in enumerate(archive_ids)}
    missing = sorted(set(patient_ids) - set(position))
    if missing:
        raise AssertionError(f"Missing {atlas} FC for {missing}")
    ordered = fc[[position[subject] for subject in patient_ids]]
    profiles = np.empty((len(patient_ids), len(FAMILIES), 200), dtype=float)
    for family_index, family in enumerate(FAMILIES):
        selected = qc.loc[qc.family.eq(family), "nucleus"].tolist()
        indices = [nuclei.index(nucleus) for nucleus in selected]
        if not indices:
            raise AssertionError(f"No included {atlas} nuclei for {family}")
        profiles[:, family_index] = ordered[:, indices].mean(axis=1)
    return profiles


def subject_gradient_coupling(profiles: np.ndarray, g1: np.ndarray) -> np.ndarray:
    g1 = g1 - np.mean(g1)
    g1 /= max(np.sqrt(np.sum(g1 * g1)), 1e-12)
    centered = profiles - profiles.mean(axis=2, keepdims=True)
    denominator = np.sqrt(np.sum(centered * centered, axis=2))
    return np.einsum("nfp,p->nf", centered, g1) / np.maximum(denominator, 1e-12)


def run_canonical_sensitivity(
    out: Path,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cortical_path = out / "canonical_g1" / "canonical_cortical_brain_score_association.csv"
    thalamic_path = out / "canonical_g1" / "canonical_thalamic_brain_score_associations.csv"
    comparison_path = out / "canonical_g1" / "local_vs_canonical_reference_comparison.csv"
    if cortical_path.exists() and thalamic_path.exists() and comparison_path.exists() and not config.force:
        return pd.read_csv(cortical_path), pd.read_csv(thalamic_path), pd.read_csv(comparison_path)

    patients, edges = load_patient_table()
    canonical = canonical_g1_parcels()
    local_reference_table = pd.read_csv(require(LOCAL_REFERENCE)).sort_values("parcel").reset_index(drop=True)
    local_reference = local_reference_table.G1.to_numpy(float)
    reference_rho = stats.spearmanr(canonical, local_reference).statistic
    canonical_reference_table = local_reference_table.copy()
    canonical_reference_table["local_HC_G1"] = canonical_reference_table["G1"]
    canonical_reference_table["canonical_BrainSpace_G1"] = canonical
    canonical_reference_table.to_csv(
        out / "canonical_g1" / "canonical_g1_schaefer200_parcels.csv", index=False
    )
    n_subjects = 8 if config.smoke_test else len(patients)
    work = patients.iloc[:n_subjects].copy().reset_index(drop=True)

    rows = []
    subject_gradients = []
    for index, subject in work.iterrows():
        gradient, graph_warning = fit_subject_canonical_g1(
            matrix_from_edges(edges[int(subject.edge_row)]), canonical
        )
        subject_gradients.append(gradient)
        correspondence = stats.pearsonr(gradient, canonical).statistic
        rows.append({
            "subject_id": subject.subject_id,
            "canonical_G1_correspondence": correspondence,
            "canonical_G1_deviation": 1.0 - correspondence,
            "gradient_graph_disconnected_warning": graph_warning,
        })
        if (index + 1) % 10 == 0 or index + 1 == len(work):
            log(f"Canonical subject gradients {index + 1}/{len(work)}")
    canonical_metrics = work.merge(pd.DataFrame(rows), on="subject_id", validate="one_to_one")
    np.save(
        out / "canonical_g1" / "canonical_subject_gradients.npy",
        np.asarray(subject_gradients, dtype=np.float32),
    )
    local_metrics = pd.read_csv(require(LOCAL_METRICS))
    local_metrics = local_metrics.loc[local_metrics.group.eq("INSOMNIA"), ["subject_id", "G1_deviation"]]
    canonical_metrics = canonical_metrics.merge(local_metrics, on="subject_id", how="left", validate="one_to_one")
    canonical_metrics = canonical_metrics.rename(columns={"G1_deviation": "local_HC_G1_deviation"})
    canonical_metrics[[
        "group", "subject_id", "age", "female", "Education_years", "mean_fd",
        "edge_row", SCORE_COLUMN, "canonical_G1_correspondence",
        "canonical_G1_deviation", "gradient_graph_disconnected_warning",
        "local_HC_G1_deviation",
    ]].to_csv(out / "canonical_g1" / "canonical_cortical_subject_metrics.csv", index=False)

    cortical_rows = []
    cortical_nulls = []
    for sample_index, (sample, sample_mask) in enumerate([
        ("primary", np.ones(len(canonical_metrics), dtype=bool)),
        (
            "qc_excluding_disconnected_graph",
            ~canonical_metrics.gradient_graph_disconnected_warning.astype(bool).to_numpy(),
        ),
    ]):
        sample_table = canonical_metrics.loc[sample_mask].reset_index(drop=True)
        for offset, metric in enumerate(["canonical_G1_correspondence", "canonical_G1_deviation"]):
            result, null = partial_association(
                sample_table[metric].to_numpy(float),
                sample_table[SCORE_COLUMN].to_numpy(float),
                sample_table,
                config.n_permutations,
                config.seed + 100 + sample_index * 10 + offset,
            )
            cortical_rows.append({"sample": sample, "metric": metric, **result})
            cortical_nulls.append(null)
    cortical = pd.DataFrame(cortical_rows)
    cortical["q"] = np.nan
    for sample, index in cortical.groupby("sample").groups.items():
        cortical.loc[index, "q"] = bh_fdr(cortical.loc[index, "permutation_p"].to_numpy(float))
    cortical.to_csv(cortical_path, index=False)
    np.savez_compressed(
        out / "canonical_g1" / "canonical_cortical_permutation_nulls.npz",
        metric=np.asarray(cortical.metric),
        null=np.asarray(cortical_nulls, dtype=np.float32),
    )

    patient_ids = canonical_metrics.subject_id.astype(str).tolist()
    coupling = {}
    for atlas in ["aal3", "morel"]:
        coupling[atlas] = subject_gradient_coupling(load_family_profiles(atlas, patient_ids), canonical)

    subject_rows = []
    for subject_index, subject_id in enumerate(patient_ids):
        for family_index, family in enumerate(FAMILIES):
            subject_rows.append({
                "subject_id": subject_id,
                "family": family,
                "canonical_gcc_aal3": coupling["aal3"][subject_index, family_index],
                "canonical_gcc_morel": coupling["morel"][subject_index, family_index],
            })
    pd.DataFrame(subject_rows).to_csv(
        out / "canonical_g1" / "canonical_thalamic_subject_coupling.csv", index=False
    )

    cov = canonical_metrics[COVARIATES].to_numpy(float)
    y = residualize(canonical_metrics[SCORE_COLUMN].to_numpy(float), cov)[:, 0]
    y /= max(np.sqrt(np.sum(y * y)), 1e-12)
    x_residual = {}
    observed = {}
    for atlas in ["aal3", "morel"]:
        x_residual[atlas] = residualize(coupling[atlas], cov)
        x_residual[atlas] /= np.maximum(
            np.sqrt(np.sum(x_residual[atlas] * x_residual[atlas], axis=0, keepdims=True)), 1e-12
        )
        observed[atlas] = x_residual[atlas].T @ y
    joint_z = 0.5 * (
        np.arctanh(np.clip(observed["aal3"], -0.999999, 0.999999))
        + np.arctanh(np.clip(observed["morel"], -0.999999, 0.999999))
    )
    joint_r = np.tanh(joint_z)
    rng = np.random.default_rng(config.seed + 500)
    null = np.empty((config.n_permutations, len(FAMILIES)), dtype=np.float32)
    for start in range(0, config.n_permutations, 1000):
        size = min(1000, config.n_permutations - start)
        permutations = np.column_stack([rng.permutation(len(y)) for _ in range(size)])
        aal3_r = x_residual["aal3"].T @ y[permutations]
        morel_r = x_residual["morel"].T @ y[permutations]
        null[start:start + size] = (
            0.5 * (
                np.arctanh(np.clip(aal3_r, -0.999999, 0.999999))
                + np.arctanh(np.clip(morel_r, -0.999999, 0.999999))
            )
        ).T
    p = (1 + np.sum(np.abs(null) >= np.abs(joint_z), axis=0)) / (config.n_permutations + 1)
    null_mean = null.mean(axis=0)
    null_sd = null.std(axis=0, ddof=1)
    z_observed = (joint_z - null_mean) / np.maximum(null_sd, 1e-12)
    z_null = (null - null_mean) / np.maximum(null_sd, 1e-12)
    max_abs = np.max(np.abs(z_null), axis=1)
    max_p = (1 + np.sum(max_abs[:, None] >= np.abs(z_observed)[None, :], axis=0)) / (config.n_permutations + 1)
    thalamic = pd.DataFrame({
        "family": FAMILIES,
        "partial_r_aal3": observed["aal3"],
        "partial_r_morel": observed["morel"],
        "same_direction": np.sign(observed["aal3"]) == np.sign(observed["morel"]),
        "joint_fisher_z": joint_z,
        "joint_partial_r": joint_r,
        "permutation_p": p,
        "fdr_q": bh_fdr(p),
        "maxT_p": max_p,
        "n": len(canonical_metrics),
    })
    thalamic.to_csv(thalamic_path, index=False)
    np.savez_compressed(
        out / "canonical_g1" / "canonical_thalamic_joint_permutation_nulls.npz",
        family=np.asarray(FAMILIES),
        null_fisher_z=null,
    )

    local_results = pd.read_csv(require(LOCAL_THALAMIC_RESULTS)).set_index("family")
    comparison_rows = [{
        "level": "cortical_reference",
        "feature": "local_HC_vs_canonical_G1",
        "local_value": 1.0,
        "canonical_value": reference_rho,
        "value_scale": "Spearman_rho",
    }]
    local_cortical = pd.read_csv(require(LOCAL_GRADIENT_ASSOCIATIONS))
    local_cortical = local_cortical.loc[local_cortical.metric.eq("G1_deviation")].iloc[0]
    canonical_cortical = cortical.loc[
        cortical.metric.eq("canonical_G1_deviation") & cortical["sample"].eq("primary")
    ].iloc[0]
    comparison_rows.append({
        "level": "cortical_subject",
        "feature": "G1_deviation_vs_brain_score",
        "local_value": float(local_cortical.partial_r),
        "canonical_value": float(canonical_cortical.partial_r),
        "value_scale": "partial_r",
    })
    for row in thalamic.itertuples():
        local_joint_z = float(local_results.loc[row.family, "joint_fisher_effect"])
        comparison_rows.append({
            "level": "thalamic_family",
            "feature": row.family,
            "local_value": float(np.tanh(local_joint_z)),
            "canonical_value": row.joint_partial_r,
            "value_scale": "partial_r",
        })
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(comparison_path, index=False)
    return cortical, thalamic, comparison


def style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_figure(fig: plt.Figure, path: Path) -> None:
    for suffix in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(
    out: Path,
    network: pd.DataFrame,
    profile: pd.DataFrame,
    cortical: pd.DataFrame,
    thalamic: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    style()
    blue, orange, grey = "#315F78", "#D9822B", "#A7B0B5"
    selected_pairs = ["SomMot__SomMot", "Default__Default"]
    selected = network.loc[network.network_pair.isin(selected_pairs)].copy()
    selected["label"] = selected.network_pair.str.replace("__", " to ")
    selected = selected.set_index("network_pair").loc[selected_pairs].reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.6), gridspec_kw={"width_ratios": [1.0, 1.1, 1.1]})
    arrays = np.load(out / "network" / "network_profile_bootstrap_arrays.npz", allow_pickle=True)
    similarities = arrays["profile_similarities"]
    axes[0].hist(similarities, bins=24, color=blue, edgecolor="white", linewidth=.35)
    axes[0].axvline(np.median(similarities), color=orange, lw=1.3)
    axes[0].set(
        xlabel="Bootstrap profile rho", ylabel="Count",
        title="28-pair profile similarity",
    )
    base_y = np.arange(len(selected), dtype=float)
    width = .22
    for offset, (column, label, color) in enumerate([
        ("top1_probability", "Top 1", "#B8CBD8"),
        ("top3_probability", "Top 3", "#6E98AF"),
        ("top5_probability", "Top 5", blue),
    ]):
        axes[1].barh(
            base_y + (offset - 1) * width,
            selected[column],
            height=width * .88,
            color=color,
            label=label,
        )
    axes[1].set(
        xlim=(0, 1),
        yticks=base_y,
        yticklabels=selected.label,
        xlabel="Bootstrap probability",
        ylabel="",
        title="Rank stability",
    )
    axes[1].legend(frameon=False, fontsize=7, title="")
    y = np.arange(len(selected))
    axes[2].errorbar(
        100 * selected.median_contribution_share,
        y,
        xerr=[
            100 * (selected.median_contribution_share - selected.share_ci025),
            100 * (selected.share_ci975 - selected.median_contribution_share),
        ],
        fmt="o", color=orange, ecolor=blue, capsize=2,
    )
    axes[2].axvline(100 / 28, color=grey, ls="--", lw=.9)
    axes[2].set(
        yticks=y, yticklabels=selected.label,
        xlabel="Contribution share (%)", title="Scale-normalized contribution",
    )
    for label, axis in zip("abc", axes):
        axis.text(-.16, 1.05, label, transform=axis.transAxes, weight="bold")
        sns.despine(ax=axis)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure1_network_scale_stability")

    local_rows = comparison.loc[comparison.level.eq("thalamic_family")].set_index("feature")
    thalamic_plot = thalamic.copy().set_index("family")
    ordered = [family for family in FAMILIES if family in thalamic_plot.index]
    y = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [0.8, 1.35]})
    cortical_plot = cortical.loc[
        cortical.metric.eq("canonical_G1_deviation") & cortical["sample"].eq("primary")
    ].iloc[0]
    axes[0].scatter([cortical_plot.partial_r], [0], color=orange, s=58, zorder=3)
    axes[0].hlines(0, cortical_plot.partial_r, 0, color=blue, lw=1.2)
    axes[0].axvline(0, color=grey, lw=.8)
    axes[0].text(
        cortical_plot.partial_r,
        0,
        f"  r={cortical_plot.partial_r:.3f}\n  Pperm={cortical_plot.permutation_p:.4f}",
        va="center", fontsize=8,
    )
    axes[0].set(
        yticks=[0],
        yticklabels=["Canonical G1 deviation"],
        ylim=(-.65, .65),
        xlabel="Partial r with brain score",
        title="External cortical reference",
    )
    axes[1].scatter(
        local_rows.loc[ordered, "local_value"], y - .10,
        color=grey, label="Local HC G1", s=30,
    )
    axes[1].scatter(
        thalamic_plot.loc[ordered, "joint_partial_r"], y + .10,
        color=orange, label="Canonical G1", s=34,
    )
    axes[1].axvline(0, color=grey, lw=.8)
    axes[1].set(
        yticks=y, yticklabels=[value.replace("_", " ") for value in ordered],
        xlabel="Joint cross-atlas partial r", title="Thalamic hierarchy sensitivity",
    )
    axes[1].legend(frameon=False, fontsize=8)
    for label, axis in zip("ab", axes):
        axis.text(-.18, 1.04, label, transform=axis.transAxes, weight="bold")
        sns.despine(ax=axis)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure2_canonical_g1_sensitivity")


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("NA" if not np.isfinite(value) else f"{float(value):.{digits}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    out: Path,
    config: Config,
    network: pd.DataFrame,
    profile: pd.DataFrame,
    cortical: pd.DataFrame,
    thalamic: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    selected = network.set_index("network_pair").loc[["SomMot__SomMot", "Default__Default"]]
    cortical_dev = cortical.loc[
        cortical.metric.eq("canonical_G1_deviation") & cortical["sample"].eq("primary")
    ].iloc[0]
    cortical_qc = cortical.loc[
        cortical.metric.eq("canonical_G1_deviation")
        & cortical["sample"].eq("qc_excluding_disconnected_graph")
    ].iloc[0]
    key_families = thalamic.set_index("family").loc[["intralaminar_midline", "ventral_sensory", "pulvinar"]]
    reference_rho = comparison.loc[comparison.feature.eq("local_HC_vs_canonical_G1"), "canonical_value"].iloc[0]
    network_profile_pass = bool(profile.ci025.iloc[0] > 0)
    som_rank_pass = bool(selected.loc["SomMot__SomMot", "top5_probability"] >= 0.50)
    default_rank_pass = bool(selected.loc["Default__Default", "top5_probability"] >= 0.50)
    canonical_cortical_pass = bool(cortical_dev.permutation_p < 0.05)
    canonical_thalamic_pass = bool(
        key_families.same_direction.all()
        and (key_families.fdr_q < 0.05).all()
        and (key_families.maxT_p < 0.05).all()
    )
    decision = {
        "status": "PASS" if network_profile_pass and canonical_cortical_pass else "MIXED",
        "network_profile_similarity_pass": network_profile_pass,
        "somatomotor_top5_probability_ge_0_50": som_rank_pass,
        "default_top5_probability_ge_0_50": default_rank_pass,
        "canonical_cortical_reference_pass": canonical_cortical_pass,
        "canonical_key_thalamic_families_pass": canonical_thalamic_pass,
        "claim_boundary": (
            "Promote coarse network-scale contribution only if profile and rank evidence support it. "
            "Promote hierarchy reference independence only if canonical cortical and cross-atlas thalamic effects retain direction and correction."
        ),
    }
    (out / "SCALE_STABILITY_CLAIM_DECISION.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = f"""# Contrastive FC 空间尺度稳定性补强报告

## 1. 分析目的

本分析不重新选择或拟合临床主模型，只回答两个冻结问题：精细 signed edge map 较敏感时，28 个 Yeo7 network pair 的相对贡献结构是否稳定；以及使用外部 canonical BrainSpace G1 后，皮层与丘脑层级关联是否仍然存在。

## 2. Network-level bootstrap stability

500 次 full-pipeline bootstrap 的 28 维 absolute contribution profile 与原始模型的 Spearman rho 中位数为 {profile.median_spearman_rho.iloc[0]:.3f}，95%区间 [{profile.ci025.iloc[0]:.3f}, {profile.ci975.iloc[0]:.3f}]。

- SomMot-SomMot：Top 1、Top 3、Top 5 概率分别为 {selected.loc['SomMot__SomMot', 'top1_probability']:.3f}、{selected.loc['SomMot__SomMot', 'top3_probability']:.3f}、{selected.loc['SomMot__SomMot', 'top5_probability']:.3f}；贡献份额中位数为 {100*selected.loc['SomMot__SomMot', 'median_contribution_share']:.2f}%。
- Default-Default：Top 1、Top 3、Top 5 概率分别为 {selected.loc['Default__Default', 'top1_probability']:.3f}、{selected.loc['Default__Default', 'top3_probability']:.3f}、{selected.loc['Default__Default', 'top5_probability']:.3f}；贡献份额中位数为 {100*selected.loc['Default__Default', 'median_contribution_share']:.2f}%。
- 相对 enrichment 95%区间分别为 SomMot [{selected.loc['SomMot__SomMot', 'enrichment_ci025']:.6f}, {selected.loc['SomMot__SomMot', 'enrichment_ci975']:.6f}] 和 Default [{selected.loc['Default__Default', 'enrichment_ci025']:.6f}, {selected.loc['Default__Default', 'enrichment_ci975']:.6f}]。

该分析检验的是相对于其余网络对的排序和份额，而不是利用 absolute loading 天然非负这一性质。

## 3. External canonical G1 sensitivity

本地95名HC构建的G1与BrainSpace canonical G1的Spearman rho为 {reference_rho:.3f}。使用canonical G1独立定义患者层级参考后，canonical G1 deviation与冻结brain score的关联为 partial r={cortical_dev.partial_r:.3f}，permutation P={cortical_dev.permutation_p:.4f}，n={int(cortical_dev.n)}。90%稀疏图中有 {int(cortical_dev.n-cortical_qc.n)} 名患者出现图非完全连通警告；排除后结果为 partial r={cortical_qc.partial_r:.3f}，permutation P={cortical_qc.permutation_p:.4f}，n={int(cortical_qc.n)}。

三个预设丘脑家族的canonical结果如下：

{markdown_table(key_families.reset_index()[['family','partial_r_aal3','partial_r_morel','joint_partial_r','permutation_p','fdr_q','maxT_p','n']])}

全部八个家族：

{markdown_table(thalamic[['family','partial_r_aal3','partial_r_morel','same_direction','joint_partial_r','permutation_p','fdr_q','maxT_p','n']])}

## 4. 写作规则

1. fine signed edge orientation仍定位为estimator-sensitive的primary-model projection。
2. 只有28-pair profile和rank结果支持时，才写coarse network contribution architecture remained reproducible。
3. canonical G1结果若保持，应写hierarchy associations were preserved with an external canonical reference，不写成独立外部队列验证。
4. conditional decomposition维持supportive定位，不再增加selection-aware分析。
5. 不再扩展异质性指标、alpha乘维度网格或新表示模型。
"""
    (out / "CONTRASTIVE_FC_SCALE_STABILITY_SUMMARY_CN.md").write_text(report, encoding="utf-8")


def write_qa(out: Path, config: Config, elapsed: float) -> None:
    required = [
        out / "network" / "network_pair_relative_stability.csv",
        out / "network" / "network_profile_similarity.csv",
        out / "canonical_g1" / "canonical_cortical_brain_score_association.csv",
        out / "canonical_g1" / "canonical_g1_schaefer200_parcels.csv",
        out / "canonical_g1" / "canonical_subject_gradients.npy",
        out / "canonical_g1" / "canonical_thalamic_brain_score_associations.csv",
        out / "SCALE_STABILITY_CLAIM_DECISION.json",
        out / "CONTRASTIVE_FC_SCALE_STABILITY_SUMMARY_CN.md",
        out / "figures" / "figure1_network_scale_stability.png",
        out / "figures" / "figure2_canonical_g1_sensitivity.png",
    ]
    packages = {}
    for name in ["numpy", "pandas", "scipy", "matplotlib", "seaborn", "brainspace"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unknown"
    subject_metrics = pd.read_csv(out / "canonical_g1" / "canonical_cortical_subject_metrics.csv")
    qa = {
        "status": "PASS" if all(path.exists() and path.stat().st_size > 0 for path in required) else "FAIL",
        "config": asdict(config),
        "script_sha256": sha256(Path(__file__)),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "elapsed_seconds": elapsed,
        "canonical_gradient_qc": {
            "n_subjects": int(len(subject_metrics)),
            "disconnected_graph_warnings": int(
                subject_metrics.gradient_graph_disconnected_warning.astype(bool).sum()
            ),
        },
        "required_outputs": {str(path): path.exists() and path.stat().st_size > 0 for path in required},
    }
    (out / "analysis_qc.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    (out / "REPRODUCE.txt").write_text(
        f'"{sys.executable}" "{Path(__file__).resolve()}"\n', encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    config = Config(
        n_permutations=200 if args.smoke_test else args.n_permutations,
        smoke_test=args.smoke_test,
        force=args.force,
    )
    out = SMOKE_OUT if config.smoke_test else OUT
    for folder in [out, out / "network", out / "canonical_g1", out / "figures"]:
        folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log("Running network-level relative stability")
    network, profile = run_network_stability(out, config)
    log("Running canonical BrainSpace G1 sensitivity")
    cortical, thalamic, comparison = run_canonical_sensitivity(out, config)
    make_figures(out, network, profile, cortical, thalamic, comparison)
    write_report(out, config, network, profile, cortical, thalamic, comparison)
    write_qa(out, config, time.time() - started)
    log(f"Complete: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
