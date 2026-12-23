from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_normative_fc as nf


PHENOTYPES = [
    "PSQI",
    "ISI",
    "sleep-onset latency",
    "sleep efficiency",
    "total sleep time",
    "SAS",
    "SDS",
    "HAMA",
    "Trail Making Test A",
    "Trail Making Test B",
    "RAVLT",
    "RAVLT.1",
    "Digit Symbol Test (DST)",
    "Digit Span Test",
    "Moca_total_score",
]


@dataclass(frozen=True)
class AnalysisSet:
    name: str
    low_motion: bool


ANALYSIS_SETS = [
    AnalysisSet("main", low_motion=False),
    AnalysisSet("low_motion", low_motion=True),
]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def ts_dir(root: Path, strategy: str) -> Path:
    if strategy == "no_gsr":
        return root / "derivatives" / "normative_fc_sensitivity" / "no_gsr" / "timeseries_schaefer400_no_gsr"
    if strategy == "default_gsr":
        return root / "derivatives" / "normative_fc" / "timeseries_schaefer400"
    if strategy == "acompcor50":
        return root / "derivatives" / "normative_fc_sensitivity" / "acompcor50" / "timeseries_schaefer400_acompcor50"
    raise ValueError(strategy)


def strategy_table(root: Path, strategy: str) -> Path:
    if strategy == "no_gsr":
        return root / "derivatives" / "normative_fc_sensitivity" / "no_gsr" / "analysis_subject_table.csv"
    if strategy == "default_gsr":
        return root / "derivatives" / "normative_fc" / "analysis_subject_table.csv"
    if strategy == "acompcor50":
        return root / "derivatives" / "normative_fc_sensitivity" / "acompcor50" / "analysis_subject_table.csv"
    raise ValueError(strategy)


def subject_ts_path(directory: Path, strategy: str, group: str, subject_id: str) -> Path:
    if strategy == "no_gsr":
        return directory / f"{group}_{subject_id}_schaefer400_no_gsr_clean_timeseries.npy"
    if strategy == "default_gsr":
        return directory / f"{group}_{subject_id}_schaefer400_clean_timeseries.npy"
    if strategy == "acompcor50":
        return directory / f"{group}_{subject_id}_schaefer400_acompcor50_clean_timeseries.npy"
    raise ValueError(strategy)


def load_labels(root: Path) -> pd.DataFrame:
    label_path = root / "derivatives" / "normative_fc" / "atlas" / "schaefer400_7network_labels.csv"
    if label_path.exists():
        return pd.read_csv(label_path)
    fallback = (_private_root() / "atlases" / "Schaefer2018_400Parcels_7Networks_order.txt")
    return nf.read_schaefer_labels(fallback)


def build_edge_metadata(labels: pd.DataFrame) -> pd.DataFrame:
    labels = labels.sort_values("parcel").reset_index(drop=True)
    rows = []
    idx = 0
    for i in range(400):
        for j in range(i + 1, 400):
            rows.append(
                {
                    "edge_index": idx,
                    "parcel_i": int(labels.loc[i, "parcel"]),
                    "parcel_j": int(labels.loc[j, "parcel"]),
                    "label_i": labels.loc[i, "label"],
                    "label_j": labels.loc[j, "label"],
                    "network_i": labels.loc[i, "network"],
                    "network_j": labels.loc[j, "network"],
                    "network_pair": "__".join(sorted([labels.loc[i, "network"], labels.loc[j, "network"]])),
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def compute_or_load_fc_edges(root: Path, strategy: str, out_dir: Path, force: bool = False) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    edge_dir = out_dir / strategy / "fc_edges"
    edge_dir.mkdir(parents=True, exist_ok=True)
    meta_path = edge_dir / f"subject_fc_metadata_{strategy}.csv"
    edge_path = edge_dir / f"subject_fc_edges_{strategy}.npy"
    edge_meta_path = edge_dir / "schaefer400_edge_metadata.csv"
    if meta_path.exists() and edge_path.exists() and edge_meta_path.exists() and not force:
        log(f"[{strategy}] Loading cached FC edge matrix")
        return pd.read_csv(meta_path), np.load(edge_path, mmap_mode="r"), pd.read_csv(edge_meta_path)

    table = pd.read_csv(strategy_table(root, strategy))
    directory = ts_dir(root, strategy)
    if not directory.exists():
        raise FileNotFoundError(directory)
    labels = load_labels(root)
    edge_meta = build_edge_metadata(labels)
    edge_meta.to_csv(edge_meta_path, index=False)
    tri = np.triu_indices(400, k=1)
    rows = table[["group", "subject_id", "age", "female", "mean_fd", "Education_years"]].copy()
    rows = rows.sort_values(["group", "subject_id"]).reset_index(drop=True)
    edges = np.empty((rows.shape[0], len(tri[0])), dtype=np.float32)
    keep_rows = []
    keep_edges = []
    for idx, row in rows.iterrows():
        path = subject_ts_path(directory, strategy, row["group"], row["subject_id"])
        if not path.exists():
            log(f"[{strategy}] Missing timeseries: {path}")
            continue
        ts = np.load(path)
        corr = np.corrcoef(ts, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corr = np.clip(corr, -0.999999, 0.999999)
        z = np.arctanh(corr).astype(np.float32)
        keep_edges.append(z[tri])
        keep_rows.append(row.to_dict())
        if len(keep_rows) == 1 or len(keep_rows) % 25 == 0 or len(keep_rows) == rows.shape[0]:
            log(f"[{strategy}] FC edges {len(keep_rows)}/{rows.shape[0]} last={row['group']} {row['subject_id']}")
    edge_matrix = np.vstack(keep_edges).astype(np.float32)
    metadata = pd.DataFrame(keep_rows)
    np.save(edge_path, edge_matrix)
    metadata.to_csv(meta_path, index=False)
    return metadata, edge_matrix, edge_meta


def covariate_matrix(df: pd.DataFrame, covariates: list[str]) -> tuple[np.ndarray, list[str]]:
    columns = [np.ones(df.shape[0], dtype=float)]
    names = ["Intercept"]
    for covariate in covariates:
        values = pd.to_numeric(df[covariate], errors="coerce").to_numpy(dtype=float)
        if np.nanstd(values) < 1e-12:
            continue
        if covariate in {"age", "mean_fd", "Education_years"}:
            values = values - np.nanmean(values)
        columns.append(values)
        names.append(covariate)
    return np.column_stack(columns), names


def residualize_matrix(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    beta = np.linalg.pinv(covariates) @ values
    return values - covariates @ beta


def standardize_train_apply(train: np.ndarray, apply: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    mean = np.nanmean(train, axis=0)
    sd = np.nanstd(train, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    train_z = (train - mean) / sd
    apply_z = None if apply is None else (apply - mean) / sd
    return train_z, apply_z, mean, sd


def fit_contrastive_pca(
    meta: pd.DataFrame,
    edges: np.ndarray,
    analysis: AnalysisSet,
    n_pooled_pcs: int,
    alpha: float,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, PCA, np.ndarray]:
    work = meta.copy()
    for col in ["age", "female", "mean_fd"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    mask = work[["age", "female", "mean_fd"]].notna().all(axis=1)
    if analysis.low_motion:
        mask &= (work["mean_fd"] <= 0.30)
    work = work.loc[mask].reset_index(drop=True)
    X = np.asarray(edges[mask.to_numpy(), :], dtype=np.float64)

    cov, cov_names = covariate_matrix(work, ["age", "female", "mean_fd"])
    X_resid = residualize_matrix(X, cov)
    X_z, _, _, _ = standardize_train_apply(X_resid)

    n_components = min(n_pooled_pcs, X_z.shape[0] - 2, X_z.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=20260504)
    pooled_scores = pca.fit_transform(X_z)

    target = work["group"].eq("INSOMNIA").to_numpy()
    background = work["group"].eq("HC").to_numpy()
    scores_t = pooled_scores[target] - pooled_scores[target].mean(axis=0, keepdims=True)
    scores_b = pooled_scores[background] - pooled_scores[background].mean(axis=0, keepdims=True)
    ct = scores_t.T @ scores_t / max(scores_t.shape[0] - 1, 1)
    cb = scores_b.T @ scores_b / max(scores_b.shape[0] - 1, 1)
    contrast = ct - alpha * cb
    eigvals, eigvecs = np.linalg.eigh(contrast)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] *= -1
    cpc_scores = pooled_scores @ eigvecs
    cpc_cols = [f"cPC{i + 1}" for i in range(eigvecs.shape[1])]
    score_df = work[["group", "subject_id", "age", "female", "mean_fd", "Education_years"]].copy()
    for i, col in enumerate(cpc_cols):
        score_df[col] = cpc_scores[:, i]

    var_rows = []
    for i in range(min(30, eigvecs.shape[1])):
        target_var = float(np.var(cpc_scores[target, i], ddof=1))
        background_var = float(np.var(cpc_scores[background, i], ddof=1))
        var_rows.append(
            {
                "component": f"cPC{i + 1}",
                "contrastive_eigenvalue": float(eigvals[i]),
                "target_variance": target_var,
                "background_variance": background_var,
                "target_background_variance_ratio": target_var / background_var if background_var > 0 else np.nan,
                "alpha": alpha,
                "pooled_pca_explained_variance_ratio": float(pca.explained_variance_ratio_[i])
                if i < len(pca.explained_variance_ratio_)
                else np.nan,
            }
        )
    variance = pd.DataFrame(var_rows)

    pooled_loadings = pca.components_.T @ eigvecs
    np.save(out_dir / "cpc_edge_loadings.npy", pooled_loadings.astype(np.float32))
    score_df.to_csv(out_dir / "contrastive_pca_scores.csv", index=False)
    variance.to_csv(out_dir / "contrastive_pca_variance.csv", index=False)
    pd.DataFrame(
        {
            "pooled_pc": [f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    ).to_csv(out_dir / "pooled_pca_explained_variance.csv", index=False)
    return score_df, variance, pd.DataFrame({"covariate": cov_names}), pca, pooled_loadings


def top_cpc_edges(
    edge_meta: pd.DataFrame,
    loadings: np.ndarray,
    out_dir: Path,
    n_components: int = 5,
    top_n: int = 100,
) -> None:
    rows = []
    for comp in range(min(n_components, loadings.shape[1])):
        weights = loadings[:, comp]
        order = np.argsort(np.abs(weights))[::-1][:top_n]
        for rank, edge_idx in enumerate(order, start=1):
            meta = edge_meta.iloc[int(edge_idx)].to_dict()
            rows.append(
                {
                    "component": f"cPC{comp + 1}",
                    "rank_abs": rank,
                    "loading": float(weights[edge_idx]),
                    **meta,
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "top_cpc_edge_loadings.csv", index=False)


def prepare_pls_data(
    table_path: Path,
    cpc_scores: pd.DataFrame,
    analysis: AnalysisSet,
    n_cpcs: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    table = pd.read_csv(table_path)
    merged = table.merge(cpc_scores, on=["group", "subject_id"], how="inner", suffixes=("", "_cpc"))
    merged = merged.loc[merged["group"] == "INSOMNIA"].copy()
    if analysis.low_motion:
        merged = merged.loc[pd.to_numeric(merged["mean_fd"], errors="coerce") <= 0.30].copy()
    cpc_cols = [f"cPC{i + 1}" for i in range(n_cpcs)]
    phenotype_cols = [col for col in PHENOTYPES if col in merged.columns]
    needed = cpc_cols + phenotype_cols + ["age", "female", "Education_years", "mean_fd"]
    for col in needed:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged.dropna(subset=needed).reset_index(drop=True)
    cov, _ = covariate_matrix(merged, ["age", "female", "Education_years", "mean_fd"])
    X = merged[cpc_cols].to_numpy(dtype=float)
    Y = merged[phenotype_cols].to_numpy(dtype=float)
    X_resid = residualize_matrix(X, cov)
    Y_resid = residualize_matrix(Y, cov)
    X_z, _, _, _ = standardize_train_apply(X_resid)
    Y_z, _, _, _ = standardize_train_apply(Y_resid)
    return merged, X_z, Y_z, cpc_cols, phenotype_cols


def fit_pls(X: np.ndarray, Y: np.ndarray, n_components: int) -> tuple[PLSCanonical, np.ndarray, np.ndarray, np.ndarray]:
    n_components = min(n_components, X.shape[1], Y.shape[1], X.shape[0] - 1)
    model = PLSCanonical(n_components=n_components, scale=False, max_iter=1000, tol=1e-06)
    model.fit(X, Y)
    x_scores, y_scores = model.transform(X, Y)
    corrs = np.array([np.corrcoef(x_scores[:, i], y_scores[:, i])[0, 1] for i in range(n_components)])
    return model, x_scores, y_scores, corrs


def permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    observed: np.ndarray,
    n_components: int,
    n_perm: int,
    random_state: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    perm_corrs = np.empty((n_perm, n_components), dtype=np.float32)
    max_corrs = np.empty(n_perm, dtype=np.float32)
    for i in range(n_perm):
        perm = rng.permutation(Y.shape[0])
        try:
            _, _, _, corrs = fit_pls(X, Y[perm], n_components=n_components)
        except Exception:
            corrs = np.full(n_components, np.nan)
        perm_corrs[i, :] = corrs[:n_components]
        max_corrs[i] = np.nanmax(corrs[:n_components])
        if (i + 1) % 200 == 0:
            log(f"Permutation {i + 1}/{n_perm}")
    rows = []
    for comp in range(n_components):
        obs = observed[comp]
        p_unc = (1 + np.sum(perm_corrs[:, comp] >= obs)) / (n_perm + 1)
        p_fwer = (1 + np.sum(max_corrs >= obs)) / (n_perm + 1)
        rows.append(
            {
                "component": f"LV{comp + 1}",
                "observed_correlation": float(obs),
                "p_permutation_uncorrected": float(p_unc),
                "p_permutation_max_fwer": float(p_fwer),
                "n_permutations": int(n_perm),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_pls(
    X: np.ndarray,
    Y: np.ndarray,
    x_names: list[str],
    y_names: list[str],
    original_model: PLSCanonical,
    n_components: int,
    n_boot: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    xw = np.empty((n_boot, len(x_names), n_components), dtype=np.float32)
    yw = np.empty((n_boot, len(y_names), n_components), dtype=np.float32)
    corrs = np.empty((n_boot, n_components), dtype=np.float32)
    original_x = original_model.x_weights_[:, :n_components]
    for boot in range(n_boot):
        idx = rng.choice(np.arange(X.shape[0]), size=X.shape[0], replace=True)
        try:
            model, xs, ys, c = fit_pls(X[idx], Y[idx], n_components=n_components)
            bx = model.x_weights_[:, :n_components]
            by = model.y_weights_[:, :n_components]
            for comp in range(n_components):
                if np.dot(bx[:, comp], original_x[:, comp]) < 0:
                    bx[:, comp] *= -1
                    by[:, comp] *= -1
            xw[boot] = bx
            yw[boot] = by
            corrs[boot] = c[:n_components]
        except Exception:
            xw[boot] = np.nan
            yw[boot] = np.nan
            corrs[boot] = np.nan
        if (boot + 1) % 200 == 0:
            log(f"Bootstrap {boot + 1}/{n_boot}")

    loading_rows = []
    for comp in range(n_components):
        for kind, names, weights in [("brain", x_names, xw), ("phenotype", y_names, yw)]:
            for idx, name in enumerate(names):
                values = weights[:, idx, comp]
                mean = float(np.nanmean(values))
                sd = float(np.nanstd(values, ddof=1))
                loading_rows.append(
                    {
                        "component": f"LV{comp + 1}",
                        "kind": kind,
                        "variable": name,
                        "bootstrap_mean_weight": mean,
                        "bootstrap_sd_weight": sd,
                        "bootstrap_ratio": mean / sd if sd > 0 else np.nan,
                        "ci025": float(np.nanpercentile(values, 2.5)),
                        "ci975": float(np.nanpercentile(values, 97.5)),
                        "selection_stable_ci_excludes_zero": bool(
                            np.nanpercentile(values, 2.5) > 0 or np.nanpercentile(values, 97.5) < 0
                        ),
                    }
                )
    corr_rows = []
    for comp in range(n_components):
        values = corrs[:, comp]
        corr_rows.append(
            {
                "component": f"LV{comp + 1}",
                "bootstrap_mean_correlation": float(np.nanmean(values)),
                "bootstrap_sd_correlation": float(np.nanstd(values, ddof=1)),
                "ci025": float(np.nanpercentile(values, 2.5)),
                "ci975": float(np.nanpercentile(values, 97.5)),
            }
        )
    return pd.DataFrame(loading_rows), pd.DataFrame(corr_rows)


def split_half_validation(
    X: np.ndarray,
    Y: np.ndarray,
    n_components: int,
    n_splits: int,
    random_state: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    rows = []
    n = X.shape[0]
    for split in range(n_splits):
        idx = rng.permutation(n)
        a = idx[: n // 2]
        b = idx[n // 2 :]
        try:
            ma, _, _, ca = fit_pls(X[a], Y[a], n_components=n_components)
            mb, _, _, cb = fit_pls(X[b], Y[b], n_components=n_components)
            for comp in range(n_components):
                wx_corr = np.corrcoef(ma.x_weights_[:, comp], mb.x_weights_[:, comp])[0, 1]
                wy_corr = np.corrcoef(ma.y_weights_[:, comp], mb.y_weights_[:, comp])[0, 1]
                rows.append(
                    {
                        "split": split + 1,
                        "component": f"LV{comp + 1}",
                        "half_a_train_correlation": float(ca[comp]),
                        "half_b_train_correlation": float(cb[comp]),
                        "x_weight_correlation_between_halves": float(abs(wx_corr)),
                        "y_weight_correlation_between_halves": float(abs(wy_corr)),
                    }
                )
        except Exception:
            continue
    return pd.DataFrame(rows)


def run_analysis(
    root: Path,
    out_root: Path,
    strategy: str,
    analysis: AnalysisSet,
    n_pooled_pcs: int,
    n_cpcs: int,
    n_pls_components: int,
    alpha: float,
    n_perm: int,
    n_boot: int,
    n_splits: int,
    force_fc: bool,
) -> None:
    analysis_dir = out_root / strategy / analysis.name
    analysis_dir.mkdir(parents=True, exist_ok=True)
    meta, edges, edge_meta = compute_or_load_fc_edges(root, strategy, out_root, force=force_fc)
    score_df, variance, _covariates, _pca, loadings = fit_contrastive_pca(
        meta=meta,
        edges=edges,
        analysis=analysis,
        n_pooled_pcs=n_pooled_pcs,
        alpha=alpha,
        out_dir=analysis_dir,
    )
    top_cpc_edges(edge_meta, loadings, analysis_dir, n_components=min(5, n_cpcs), top_n=100)

    table_path = strategy_table(root, strategy)
    patient_df, X, Y, x_names, y_names = prepare_pls_data(
        table_path=table_path,
        cpc_scores=score_df,
        analysis=analysis,
        n_cpcs=n_cpcs,
    )
    patient_df.to_csv(analysis_dir / "pls_patient_table.csv", index=False)
    pd.DataFrame(X, columns=x_names).to_csv(analysis_dir / "pls_brain_cpc_residualized_z.csv", index=False)
    pd.DataFrame(Y, columns=y_names).to_csv(analysis_dir / "pls_phenotype_residualized_z.csv", index=False)
    log(f"[{strategy}/{analysis.name}] PLS sample n={X.shape[0]}, brain={X.shape[1]}, phenotypes={Y.shape[1]}")

    model, x_scores, y_scores, corrs = fit_pls(X, Y, n_components=n_pls_components)
    n_components = len(corrs)
    score_out = patient_df[["group", "subject_id", "age", "female", "Education_years", "mean_fd"]].copy()
    for comp in range(n_components):
        score_out[f"LV{comp + 1}_brain_score"] = x_scores[:, comp]
        score_out[f"LV{comp + 1}_phenotype_score"] = y_scores[:, comp]
    score_out.to_csv(analysis_dir / "pls_latent_scores.csv", index=False)

    pd.DataFrame(
        {
            "component": [f"LV{i + 1}" for i in range(n_components)],
            "brain_phenotype_correlation": corrs,
            "n": X.shape[0],
            "n_cpcs": X.shape[1],
            "n_phenotypes": Y.shape[1],
        }
    ).to_csv(analysis_dir / "pls_observed_correlations.csv", index=False)
    pd.DataFrame(model.x_weights_[:, :n_components], index=x_names, columns=[f"LV{i + 1}" for i in range(n_components)]).to_csv(
        analysis_dir / "pls_brain_weights.csv"
    )
    pd.DataFrame(model.y_weights_[:, :n_components], index=y_names, columns=[f"LV{i + 1}" for i in range(n_components)]).to_csv(
        analysis_dir / "pls_phenotype_weights.csv"
    )

    perm = permutation_test(X, Y, corrs, n_components=n_components, n_perm=n_perm, random_state=20260504)
    perm.to_csv(analysis_dir / "pls_permutation_test.csv", index=False)
    boot_loadings, boot_corrs = bootstrap_pls(
        X,
        Y,
        x_names,
        y_names,
        model,
        n_components=n_components,
        n_boot=n_boot,
        random_state=20260505,
    )
    boot_loadings.to_csv(analysis_dir / "pls_bootstrap_weights.csv", index=False)
    boot_corrs.to_csv(analysis_dir / "pls_bootstrap_correlations.csv", index=False)
    split = split_half_validation(X, Y, n_components=n_components, n_splits=n_splits, random_state=20260506)
    split.to_csv(analysis_dir / "pls_split_half_validation.csv", index=False)
    if not split.empty:
        split.groupby("component").agg(
            {
                "x_weight_correlation_between_halves": ["mean", "std", "median"],
                "y_weight_correlation_between_halves": ["mean", "std", "median"],
                "half_a_train_correlation": ["mean", "std"],
                "half_b_train_correlation": ["mean", "std"],
            }
        ).to_csv(analysis_dir / "pls_split_half_summary.csv")
    log(f"[{strategy}/{analysis.name}] Complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contrastive FC + PLS latent dimension analysis.")
    parser.add_argument("--root", type=Path, default=_private_root())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--strategy", choices=["no_gsr", "default_gsr", "acompcor50"], default="no_gsr")
    parser.add_argument("--analysis-sets", nargs="+", choices=["main", "low_motion"], default=["main", "low_motion"])
    parser.add_argument("--n-pooled-pcs", type=int, default=100)
    parser.add_argument("--n-cpcs", type=int, default=10)
    parser.add_argument("--n-pls-components", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-splits", type=int, default=200)
    parser.add_argument("--force-fc", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_root = args.out_dir or (root / "derivatives" / "contrastive_fc_pls")
    out_root.mkdir(parents=True, exist_ok=True)
    log(f"Root: {root}")
    log(f"Output: {out_root}")
    selected = [a for a in ANALYSIS_SETS if a.name in set(args.analysis_sets)]
    for analysis in selected:
        run_analysis(
            root=root,
            out_root=out_root,
            strategy=args.strategy,
            analysis=analysis,
            n_pooled_pcs=args.n_pooled_pcs,
            n_cpcs=args.n_cpcs,
            n_pls_components=args.n_pls_components,
            alpha=args.alpha,
            n_perm=args.n_perm,
            n_boot=args.n_boot,
            n_splits=args.n_splits,
            force_fc=args.force_fc,
        )
    log("All contrastive FC + PLS analyses complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
