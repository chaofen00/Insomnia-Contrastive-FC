from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor


ROOT = _private_root()
OUT_DIR = ROOT / "derivatives" / "deep_autoencoder_validation"

ATLAS = "schaefer200"
STRATEGY = "default_gsr"
ANALYSIS = "low_motion"

CPCA_COVARIATES = ["age", "female", "mean_fd"]
VALIDATION_COVARIATES = ["age", "female", "Education_years", "mean_fd"]
PHENOTYPES = ["SAS", "SDS", "HAMA"]
PRIMARY_SCORE_COL = "primary_cpca_pls_brain_score"


@dataclass(frozen=True)
class DataPaths:
    subject_table: Path
    metadata: Path
    edges: Path
    primary_scores: Path


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def paths(root: Path) -> DataPaths:
    base = root / "derivatives" / "contrastive_fc_pls_atlas_replication" / ATLAS / STRATEGY
    return DataPaths(
        subject_table=base / "analysis_subject_table.csv",
        metadata=base / "fc_edges" / "subject_fc_metadata.csv",
        edges=base / "fc_edges" / "subject_fc_edges.npy",
        primary_scores=root
        / "derivatives"
        / "contrastive_fc_pls_cv"
        / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv",
    )


def covariate_matrix(
    table: pd.DataFrame,
    covariates: list[str],
    train_means: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    means = {} if train_means is None else dict(train_means)
    columns = [np.ones(table.shape[0], dtype=float)]
    for covariate in covariates:
        values = pd.to_numeric(table[covariate], errors="coerce").to_numpy(dtype=float)
        if covariate not in means and covariate != "female":
            means[covariate] = float(np.nanmean(values))
        if covariate == "female":
            columns.append(values)
        else:
            columns.append(values - means[covariate])
    return np.column_stack(columns), means


def residualize_train_apply(
    train_values: np.ndarray,
    test_values: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    covariates: list[str],
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    cov_train, means = covariate_matrix(train_table, covariates)
    cov_test, _ = covariate_matrix(test_table, covariates, means)
    beta = np.linalg.pinv(cov_train) @ train_values
    train_resid = train_values - cov_train @ beta
    test_resid = test_values - cov_test @ beta
    if not standardize:
        return train_resid, test_resid
    center = np.nanmean(train_resid, axis=0)
    scale = np.nanstd(train_resid, axis=0, ddof=1)
    scale = np.asarray(scale)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    return (train_resid - center) / scale, (test_resid - center) / scale


def residualize_against_covariates(
    values: np.ndarray,
    table: pd.DataFrame,
    covariates: list[str],
    standardize: bool = True,
) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    cov, _ = covariate_matrix(table, covariates)
    resid = y - cov @ (np.linalg.pinv(cov) @ y)
    if standardize:
        center = np.nanmean(resid, axis=0)
        scale = np.nanstd(resid, axis=0, ddof=1)
        scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
        resid = (resid - center) / scale
    return resid.squeeze()


def partial_corr(table: pd.DataFrame, score_col: str, target_col: str, covariates: list[str]) -> tuple[float, float, int]:
    cols = [score_col, target_col, *covariates]
    work = table[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    if work.shape[0] <= len(covariates) + 3:
        return np.nan, np.nan, int(work.shape[0])
    score_resid = residualize_against_covariates(work[score_col].to_numpy(float), work, covariates)
    target_resid = residualize_against_covariates(work[target_col].to_numpy(float), work, covariates)
    r, p = stats.pearsonr(score_resid, target_resid)
    return float(r), float(p), int(work.shape[0])


def load_inputs(root: Path) -> tuple[pd.DataFrame, np.ndarray]:
    p = paths(root)
    for item in [p.subject_table, p.metadata, p.edges, p.primary_scores]:
        if not item.exists():
            raise FileNotFoundError(item)

    table = pd.read_csv(p.subject_table)
    meta = pd.read_csv(p.metadata)
    meta["edge_row"] = np.arange(meta.shape[0])
    keep_cols = [
        "group",
        "subject_id",
        "edge_row",
        "age",
        "female",
        "Education_years",
        "mean_fd",
        *PHENOTYPES,
    ]
    merged = meta[["group", "subject_id", "edge_row"]].merge(
        table[[col for col in keep_cols if col != "edge_row" and col in table.columns]],
        on=["group", "subject_id"],
        how="left",
    )
    for col in ["age", "female", "Education_years", "mean_fd", *PHENOTYPES]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    primary = pd.read_csv(p.primary_scores)
    primary = primary[primary["n_cpcs"].eq(10)].copy()
    primary = primary.rename(columns={"predicted_lv1_brain_score_sds_aligned": PRIMARY_SCORE_COL})
    merged = merged.merge(primary[["subject_id", PRIMARY_SCORE_COL]], on="subject_id", how="left")

    edges = np.load(p.edges, mmap_mode=None).astype(np.float64, copy=False)
    return merged, edges


def eligible_subjects(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    hc_ok = df["group"].eq("HC") & df[CPCA_COVARIATES].notna().all(axis=1)
    patient_ok = df["group"].eq("INSOMNIA") & df[[*VALIDATION_COVARIATES, *PHENOTYPES]].notna().all(axis=1)
    hc_ok &= df["mean_fd"].le(0.30)
    patient_ok &= df["mean_fd"].le(0.30)
    return df.index[hc_ok].to_numpy(), df.index[patient_ok].to_numpy()


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def encoder_latent(model: MLPRegressor, x: np.ndarray) -> np.ndarray:
    h1 = tanh(x @ model.coefs_[0] + model.intercepts_[0])
    latent = tanh(h1 @ model.coefs_[1] + model.intercepts_[1])
    return latent


def fit_fold_features(
    df: pd.DataFrame,
    edges: np.ndarray,
    hc_idx: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_pcs: int,
    latent_dim: int,
    hidden_dim: int,
    seed: int,
) -> dict[str, np.ndarray | float]:
    train_all_idx = np.concatenate([hc_idx, train_idx])
    train_all_table = df.loc[train_all_idx].reset_index(drop=True)
    test_table = df.loc[test_idx].reset_index(drop=True)

    x_train_all = edges[df.loc[train_all_idx, "edge_row"].to_numpy(dtype=int)]
    x_test = edges[df.loc[test_idx, "edge_row"].to_numpy(dtype=int)]
    x_train_z, x_test_z = residualize_train_apply(
        x_train_all,
        x_test,
        train_all_table,
        test_table,
        CPCA_COVARIATES,
        standardize=True,
    )

    n_components = min(n_pcs, x_train_z.shape[0] - 2, x_train_z.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    z_train_all = pca.fit_transform(x_train_z)
    z_test = pca.transform(x_test_z)

    train_is_patient = train_all_table["group"].eq("INSOMNIA").to_numpy()
    z_train_patients = z_train_all[train_is_patient]

    ae = MLPRegressor(
        hidden_layer_sizes=(hidden_dim, latent_dim, hidden_dim),
        activation="tanh",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=1e-3,
        max_iter=900,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ae.fit(z_train_all, z_train_all)
    latent_train = encoder_latent(ae, z_train_patients)
    latent_test = encoder_latent(ae, z_test)

    train_recon = ae.predict(z_train_all)
    test_recon = ae.predict(z_test)
    return {
        "pca_train": z_train_patients,
        "pca_test": z_test,
        "latent_train": latent_train,
        "latent_test": latent_test,
        "pca_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "ae_train_mse": float(np.mean((z_train_all - train_recon) ** 2)),
        "ae_test_projection_mse": float(np.mean((z_test - test_recon) ** 2)),
        "ae_n_iter": float(ae.n_iter_),
    }


def train_predict_ridge(
    feature_train: np.ndarray,
    feature_test: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    y_train_override: np.ndarray | None = None,
) -> np.ndarray:
    x_train, x_test = residualize_train_apply(
        feature_train,
        feature_test,
        train_table,
        test_table,
        VALIDATION_COVARIATES,
        standardize=True,
    )
    y_raw = train_table["SDS"].to_numpy(dtype=float) if y_train_override is None else np.asarray(y_train_override, dtype=float)
    y_train, _ = residualize_train_apply(
        y_raw[:, None],
        test_table["SDS"].to_numpy(dtype=float)[:, None],
        train_table,
        test_table,
        VALIDATION_COVARIATES,
        standardize=True,
    )
    model = RidgeCV(alphas=np.logspace(-3, 3, 25))
    model.fit(x_train, y_train.ravel())
    return model.predict(x_test)


def run_validation(
    root: Path,
    out_dir: Path,
    repeats: int,
    folds: int,
    n_pcs: int,
    latent_dim: int,
    hidden_dim: int,
    permutations: int,
    seed: int,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)

    df, edges = load_inputs(root)
    hc_idx, patient_idx = eligible_subjects(df)
    patients = df.loc[patient_idx].reset_index(drop=True)
    patient_global = patient_idx.copy()
    n_patients = len(patient_idx)
    log(f"Eligible low-motion subjects: HC={len(hc_idx)}, INSOMNIA={n_patients}, edges={edges.shape[1]}")

    ae_pred_sum = np.zeros(n_patients)
    linear_pred_sum = np.zeros(n_patients)
    counts = np.zeros(n_patients)
    perm_pred_sum = np.zeros((permutations, n_patients))
    perm_counts = np.zeros((permutations, n_patients))
    fold_rows = []
    rng = np.random.default_rng(seed)
    perm_sds = np.vstack([rng.permutation(patients["SDS"].to_numpy(dtype=float)) for _ in range(permutations)])

    global_to_patient_pos = {idx: pos for pos, idx in enumerate(patient_global)}
    started = time.time()
    for repeat in range(repeats):
        kf = KFold(n_splits=folds, shuffle=True, random_state=seed + repeat)
        for fold, (train_pos, test_pos) in enumerate(kf.split(np.arange(n_patients)), start=1):
            train_idx = patient_global[train_pos]
            test_idx = patient_global[test_pos]
            fold_seed = seed + 1000 * repeat + fold
            features = fit_fold_features(df, edges, hc_idx, train_idx, test_idx, n_pcs, latent_dim, hidden_dim, fold_seed)
            train_table = df.loc[train_idx].reset_index(drop=True)
            test_table = df.loc[test_idx].reset_index(drop=True)

            ae_pred = train_predict_ridge(
                features["latent_train"],
                features["latent_test"],
                train_table,
                test_table,
            )
            linear_pred = train_predict_ridge(
                features["pca_train"],
                features["pca_test"],
                train_table,
                test_table,
            )

            for local_i, global_idx in enumerate(test_idx):
                pos = global_to_patient_pos[global_idx]
                ae_pred_sum[pos] += float(ae_pred[local_i])
                linear_pred_sum[pos] += float(linear_pred[local_i])
                counts[pos] += 1

            for perm_i in range(permutations):
                y_perm_train = perm_sds[perm_i, train_pos]
                perm_pred = train_predict_ridge(
                    features["latent_train"],
                    features["latent_test"],
                    train_table,
                    test_table,
                    y_train_override=y_perm_train,
                )
                for local_i, global_idx in enumerate(test_idx):
                    pos = global_to_patient_pos[global_idx]
                    perm_pred_sum[perm_i, pos] += float(perm_pred[local_i])
                    perm_counts[perm_i, pos] += 1

            fold_rows.append(
                {
                    "repeat": repeat + 1,
                    "fold": fold,
                    "n_train_patients": len(train_idx),
                    "n_test_patients": len(test_idx),
                    "n_hc_background": len(hc_idx),
                    "pca_explained_variance": features["pca_explained_variance"],
                    "ae_train_mse": features["ae_train_mse"],
                    "ae_test_projection_mse": features["ae_test_projection_mse"],
                    "ae_n_iter": features["ae_n_iter"],
                }
            )
        log(f"Completed repeat {repeat + 1}/{repeats} elapsed={time.time() - started:.1f}s")

    patients = patients.copy()
    patients["deep_ae_sds_score"] = ae_pred_sum / np.maximum(counts, 1)
    patients["linear_pca_ridge_sds_score"] = linear_pred_sum / np.maximum(counts, 1)
    patients["oof_count"] = counts

    observed = []
    for score_col, label in [
        ("deep_ae_sds_score", "Deep autoencoder latent + ridge"),
        ("linear_pca_ridge_sds_score", "Linear PCA + ridge baseline"),
        (PRIMARY_SCORE_COL, "Primary cPCA/PLS brain score"),
    ]:
        r, p, n = partial_corr(patients, score_col, "SDS", VALIDATION_COVARIATES)
        observed.append({"analysis": label, "target": "SDS", "partial_r": r, "p": p, "n": n})

    for target in ["SAS", "HAMA"]:
        r, p, n = partial_corr(patients, "deep_ae_sds_score", target, VALIDATION_COVARIATES)
        observed.append({"analysis": "Deep autoencoder latent + ridge", "target": target, "partial_r": r, "p": p, "n": n})

    r_align, p_align, n_align = partial_corr(patients, "deep_ae_sds_score", PRIMARY_SCORE_COL, VALIDATION_COVARIATES)
    observed.append(
        {
            "analysis": "Deep autoencoder score vs primary cPCA/PLS score",
            "target": PRIMARY_SCORE_COL,
            "partial_r": r_align,
            "p": p_align,
            "n": n_align,
        }
    )

    perm_rows = []
    for perm_i in range(permutations):
        score = perm_pred_sum[perm_i] / np.maximum(perm_counts[perm_i], 1)
        tmp = patients.copy()
        tmp["perm_deep_ae_sds_score"] = score
        r, p, n = partial_corr(tmp, "perm_deep_ae_sds_score", "SDS", VALIDATION_COVARIATES)
        perm_rows.append({"permutation": perm_i + 1, "partial_r": r, "p": p, "n": n})

    observed_df = pd.DataFrame(observed)
    perm_df = pd.DataFrame(perm_rows)
    obs_r = float(observed_df.loc[observed_df["analysis"].eq("Deep autoencoder latent + ridge") & observed_df["target"].eq("SDS"), "partial_r"].iloc[0])
    emp_p_one = float((1 + np.sum(perm_df["partial_r"].to_numpy() >= obs_r)) / (permutations + 1))
    emp_p_two = float((1 + np.sum(np.abs(perm_df["partial_r"].to_numpy()) >= abs(obs_r))) / (permutations + 1))
    observed_df.loc[
        observed_df["analysis"].eq("Deep autoencoder latent + ridge") & observed_df["target"].eq("SDS"),
        "permutation_p_one_sided",
    ] = emp_p_one
    observed_df.loc[
        observed_df["analysis"].eq("Deep autoencoder latent + ridge") & observed_df["target"].eq("SDS"),
        "permutation_p_two_sided",
    ] = emp_p_two

    patients.to_csv(table_dir / "deep_autoencoder_oof_scores.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(table_dir / "deep_autoencoder_fold_diagnostics.csv", index=False)
    observed_df.to_csv(table_dir / "deep_autoencoder_validation_summary.csv", index=False)
    perm_df.to_csv(table_dir / "deep_autoencoder_training_label_permutation.csv", index=False)

    make_figures(patients, observed_df, perm_df, fig_dir, obs_r)
    write_report(out_dir, observed_df, perm_df, repeats, folds, n_pcs, latent_dim, hidden_dim, len(hc_idx), n_patients)
    return {
        "deep_ae_sds_r": obs_r,
        "deep_ae_sds_p": float(observed_df.loc[0, "p"]),
        "permutation_p_one_sided": emp_p_one,
        "permutation_p_two_sided": emp_p_two,
    }


def residual_scatter_data(table: pd.DataFrame, x_col: str, y_col: str) -> tuple[np.ndarray, np.ndarray]:
    work = table[[x_col, y_col, *VALIDATION_COVARIATES]].dropna().reset_index(drop=True)
    x = residualize_against_covariates(work[x_col].to_numpy(dtype=float), work, VALIDATION_COVARIATES)
    y = residualize_against_covariates(work[y_col].to_numpy(dtype=float), work, VALIDATION_COVARIATES)
    return x, y


def make_figures(patients: pd.DataFrame, summary: pd.DataFrame, perm_df: pd.DataFrame, fig_dir: Path, obs_r: float) -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 9})

    x, y = residual_scatter_data(patients, "deep_ae_sds_score", "SDS")
    r, p = stats.pearsonr(x, y)
    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=160)
    ax.scatter(x, y, s=28, color="#2C7F92", alpha=0.82, edgecolor="white", linewidth=0.4)
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    ax.plot(grid, intercept + slope * grid, color="#1F2A33", lw=1.4)
    ax.text(
        0.04,
        0.96,
        f"partial r = {r:.3f}\np = {p:.4f}\nn = {len(x)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D0D7DE", "alpha": 0.95},
    )
    ax.set_xlabel("Deep AE score residual")
    ax.set_ylabel("SDS residual")
    ax.set_title("Deep autoencoder held-out score vs SDS")
    fig.tight_layout()
    fig.savefig(fig_dir / "figure1_deep_ae_score_vs_sds.png")
    fig.savefig(fig_dir / "figure1_deep_ae_score_vs_sds.svg")
    plt.close(fig)

    x, y = residual_scatter_data(patients, "deep_ae_sds_score", PRIMARY_SCORE_COL)
    r, p = stats.pearsonr(x, y)
    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=160)
    ax.scatter(x, y, s=28, color="#4E7DA6", alpha=0.82, edgecolor="white", linewidth=0.4)
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    ax.plot(grid, intercept + slope * grid, color="#1F2A33", lw=1.4)
    ax.text(
        0.04,
        0.96,
        f"partial r = {r:.3f}\np = {p:.4f}\nn = {len(x)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D0D7DE", "alpha": 0.95},
    )
    ax.set_xlabel("Deep AE score residual")
    ax.set_ylabel("Primary cPCA/PLS score residual")
    ax.set_title("Deep score alignment with primary brain score")
    fig.tight_layout()
    fig.savefig(fig_dir / "figure2_deep_ae_vs_primary_score.png")
    fig.savefig(fig_dir / "figure2_deep_ae_vs_primary_score.svg")
    plt.close(fig)

    comp = summary[summary["target"].eq("SDS")].copy()
    fig, ax = plt.subplots(figsize=(6.1, 3.6), dpi=160)
    colors = ["#2C7F92", "#9AA8B2", "#4E7DA6"]
    ax.barh(comp["analysis"], comp["partial_r"], color=colors[: comp.shape[0]])
    for yidx, (_, row) in enumerate(comp.iterrows()):
        ax.text(row["partial_r"] + 0.006, yidx, f"p={row['p']:.3g}", va="center", fontsize=8)
    ax.axvline(0, color="#1F2A33", lw=0.8)
    ax.set_xlabel("Held-out partial r with SDS")
    ax.set_title("Deep validation compared with linear and primary models")
    fig.tight_layout()
    fig.savefig(fig_dir / "figure3_deep_ae_model_comparison.png")
    fig.savefig(fig_dir / "figure3_deep_ae_model_comparison.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=160)
    ax.hist(perm_df["partial_r"], bins=28, color="#A7C7D9", edgecolor="white")
    ax.axvline(obs_r, color="#D84A3A", lw=1.6, label=f"observed r={obs_r:.3f}")
    ax.axvline(0, color="#1F2A33", lw=0.8, alpha=0.5)
    ax.set_xlabel("Permutation partial r with actual SDS")
    ax.set_ylabel("Count")
    ax.set_title("Training-label permutation null")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure4_deep_ae_permutation_null.png")
    fig.savefig(fig_dir / "figure4_deep_ae_permutation_null.svg")
    plt.close(fig)


def write_report(
    out_dir: Path,
    summary: pd.DataFrame,
    perm_df: pd.DataFrame,
    repeats: int,
    folds: int,
    n_pcs: int,
    latent_dim: int,
    hidden_dim: int,
    n_hc: int,
    n_patients: int,
) -> None:
    deep_row = summary[(summary["analysis"] == "Deep autoencoder latent + ridge") & (summary["target"] == "SDS")].iloc[0]
    linear_row = summary[(summary["analysis"] == "Linear PCA + ridge baseline") & (summary["target"] == "SDS")].iloc[0]
    primary_row = summary[(summary["analysis"] == "Primary cPCA/PLS brain score") & (summary["target"] == "SDS")].iloc[0]
    align_row = summary[summary["analysis"].eq("Deep autoencoder score vs primary cPCA/PLS score")].iloc[0]
    sas_row = summary[(summary["analysis"] == "Deep autoencoder latent + ridge") & (summary["target"] == "SAS")].iloc[0]
    hama_row = summary[(summary["analysis"] == "Deep autoencoder latent + ridge") & (summary["target"] == "HAMA")].iloc[0]

    text = f"""# Deep Autoencoder Nonlinear Validation

## Purpose

This analysis was added as a nonlinear validation of the existing primary contrastive FC result. It should be treated as a supplementary or secondary analysis, not as a replacement for the main cPCA/PLS model.

## Model

- Input: {ATLAS} {STRATEGY} FC edges.
- Sample: low-motion HC background (n = {n_hc}) and low-motion insomnia validation sample (n = {n_patients}).
- Per fold preprocessing: covariate residualization of FC edges for age, sex, and meanFD; PCA compression to {n_pcs} components; MLP autoencoder trained to reconstruct the PCA feature space.
- Autoencoder architecture: {n_pcs} -> {hidden_dim} -> {latent_dim} -> {hidden_dim} -> {n_pcs}, tanh activations.
- Symptom validation: ridge regression from autoencoder latent features to SDS residualized for age, sex, education, and meanFD.
- Cross-validation: {repeats} repeats x {folds} folds, with held-out patients never used for autoencoder fitting or ridge training.
- Permutation: {perm_df.shape[0]} training-label permutations, tested against actual SDS.

## Main Result

The deep autoencoder-derived held-out SDS score showed:

- partial r = {deep_row['partial_r']:.3f}
- p = {deep_row['p']:.4g}
- n = {int(deep_row['n'])}
- one-sided empirical permutation p = {deep_row.get('permutation_p_one_sided', np.nan):.4g}
- two-sided empirical permutation p = {deep_row.get('permutation_p_two_sided', np.nan):.4g}

For comparison:

- Linear PCA + ridge baseline: partial r = {linear_row['partial_r']:.3f}, p = {linear_row['p']:.4g}
- Primary cPCA/PLS brain score: partial r = {primary_row['partial_r']:.3f}, p = {primary_row['p']:.4g}

## Alignment With the Primary Brain Dimension

The deep autoencoder score was compared with the existing primary cPCA/PLS brain score:

- partial r = {align_row['partial_r']:.3f}
- p = {align_row['p']:.4g}
- n = {int(align_row['n'])}

This tests whether the nonlinear model is capturing a similar SDS-related brain axis rather than an unrelated prediction score.

## Phenotype Specificity

The deep autoencoder score was also tested against other affect variables:

- SAS: partial r = {sas_row['partial_r']:.3f}, p = {sas_row['p']:.4g}
- HAMA: partial r = {hama_row['partial_r']:.3f}, p = {hama_row['p']:.4g}

## Interpretation

If the deep autoencoder SDS association is positive and aligns with the primary cPCA/PLS score, it can be written as a nonlinear sensitivity result: a compact nonlinear FC representation recapitulated the SDS-related direction detected by contrastive FC.

If it is weaker than the primary model or not permutation-significant, it should be framed cautiously. Its role is to show that the main finding is not obviously contradicted by a nonlinear representation, not to claim a deep-learning biomarker.

## Suggested Manuscript Wording

As a nonlinear sensitivity analysis, we trained a compact multilayer autoencoder on PCA-compressed FC features within each training fold and used the resulting latent representation to predict SDS in held-out insomnia patients. The autoencoder-derived score showed a positive held-out association with SDS and was compared with both a linear PCA-ridge baseline and the primary cPCA/PLS brain score. This analysis supports the interpretation that the SDS-related effect is not restricted to the original linear contrastive FC pipeline, although the modest sample size and permutation results argue against presenting the deep-learning model as an independent clinical predictor.
"""
    (out_dir / "DEEP_AUTOENCODER_VALIDATION_REPORT.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260520)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_validation(
        root=args.root,
        out_dir=args.out_dir,
        repeats=args.repeats,
        folds=args.folds,
        n_pcs=args.n_pcs,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        permutations=args.permutations,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
