from __future__ import annotations

import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSCanonical
from sklearn.model_selection import KFold


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_cv_affect_validation as cv


ROOT = _private_root()
OUT_DIR = ROOT / "derivatives" / "primary_model_additional_robustness"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "cache"

PRIMARY_ATLAS = "schaefer200"
PRIMARY_STRATEGY = "default_gsr"
PRIMARY_ANALYSIS = "low_motion"
PRIMARY_N_CPCS = 10

AFFECT_PHENOTYPES = ["SAS", "SDS", "HAMA"]
BASE_COVARIATES = ["age", "female", "Education_years", "mean_fd"]
FEMALE_ONLY_COVARIATES = ["age", "Education_years", "mean_fd"]
CPCA_COVARIATES = ["age", "female", "mean_fd"]
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

N_REPEATS = 20
N_SPLITS = 5
N_PERMUTATIONS = 1000
N_NETWORK_BOOT = 1000
RANDOM_STATE = 20260504


@dataclass
class FoldCache:
    repeat: int
    fold: int
    train_subjects: list[str]
    test_subjects: list[str]
    train_table: pd.DataFrame
    test_table: pd.DataFrame
    x_train_z: np.ndarray
    x_test_z: np.ndarray
    y_cov_train: np.ndarray


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def covariate_matrix(
    table: pd.DataFrame,
    covariates: list[str],
    train_means: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    means = {} if train_means is None else dict(train_means)
    cols = [np.ones(table.shape[0], dtype=float)]
    for covariate in covariates:
        values = pd.to_numeric(table[covariate], errors="coerce").to_numpy(dtype=float)
        if covariate == "female":
            cols.append(values)
            continue
        if covariate not in means:
            means[covariate] = float(np.nanmean(values))
        cols.append(values - means[covariate])
    return np.column_stack(cols), means


def residualize(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return y - cov @ (np.linalg.pinv(cov) @ y)


def residualize_train_apply(
    train_values: np.ndarray,
    test_values: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    covariates: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    cov_train, means = covariate_matrix(train_table, covariates)
    cov_test, _ = covariate_matrix(test_table, covariates, means)
    beta = np.linalg.pinv(cov_train) @ train_values
    train_resid = train_values - cov_train @ beta
    test_resid = test_values - cov_test @ beta
    mu = np.nanmean(train_resid, axis=0)
    sd = np.nanstd(train_resid, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    return (train_resid - mu) / sd, (test_resid - mu) / sd


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x, ddof=1)
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    return (x - np.nanmean(x)) / sd


def partial_corr(
    table: pd.DataFrame,
    x_col: str,
    y_col: str,
    covariates: list[str],
    method: str = "pearson",
) -> tuple[float, float, int, int]:
    cols = [x_col, y_col, *covariates]
    work = table[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    n = work.shape[0]
    if n < 8:
        return np.nan, np.nan, n, 0
    x = work[x_col].to_numpy(dtype=float)
    y = work[y_col].to_numpy(dtype=float)
    if method == "spearman":
        x = stats.rankdata(x)
        y = stats.rankdata(y)
    x = zscore(x)
    y = zscore(y)
    cov, _ = covariate_matrix(work, covariates)
    rank = int(np.linalg.matrix_rank(cov))
    xr = residualize(x, cov)
    yr = residualize(y, cov)
    if np.nanstd(xr) < 1e-10 or np.nanstd(yr) < 1e-10:
        return np.nan, np.nan, n, rank
    r = float(np.corrcoef(xr, yr)[0, 1])
    dfree = n - rank - 2
    if dfree <= 0:
        return r, np.nan, n, rank
    t_val = r * math.sqrt(dfree / max(1.0 - r * r, 1e-12))
    p_val = float(2 * stats.t.sf(abs(t_val), dfree))
    return r, p_val, n, rank


def eligible_indices(df: pd.DataFrame, female_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    cov_ok = df[["age", "female", "mean_fd"]].notna().all(axis=1)
    cov_ok &= pd.to_numeric(df["mean_fd"], errors="coerce").le(0.30)
    if female_only:
        cov_ok &= pd.to_numeric(df["female"], errors="coerce").eq(1)
    hc = df.index[df["group"].eq("HC") & cov_ok].to_numpy()

    patient_ok = df[["age", "female", "Education_years", "mean_fd", *AFFECT_PHENOTYPES]].notna().all(axis=1)
    patient_ok &= pd.to_numeric(df["mean_fd"], errors="coerce").le(0.30)
    if female_only:
        patient_ok &= pd.to_numeric(df["female"], errors="coerce").eq(1)
    patients = df.index[df["group"].eq("INSOMNIA") & patient_ok].to_numpy()
    return np.array(sorted(hc), dtype=int), np.array(sorted(patients), dtype=int)


def load_primary_dataset() -> tuple[pd.DataFrame, np.ndarray]:
    df, edges = cv.load_dataset(ROOT, PRIMARY_ATLAS, PRIMARY_STRATEGY)
    return df, edges


def cache_file(female_only: bool) -> Path:
    tag = "female_only" if female_only else "primary"
    return CACHE_DIR / f"fold_cache_{tag}_{PRIMARY_ATLAS}_{PRIMARY_STRATEGY}_{PRIMARY_ANALYSIS}_cpc{PRIMARY_N_CPCS:02d}.pkl"


def make_fold_cache(female_only: bool = False) -> tuple[list[FoldCache], pd.DataFrame]:
    path = cache_file(female_only)
    if path.exists():
        log(f"Loading fold cache: {path}")
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        return payload["folds"], payload["patient_table"]

    df, edges = load_primary_dataset()
    hc_idx, patient_idx = eligible_indices(df, female_only=female_only)
    patient_idx = np.array(sorted(patient_idx), dtype=int)
    patient_table = df.loc[patient_idx].copy().reset_index(drop=True)
    tag = "female-only" if female_only else "primary"
    log(f"Building {tag} fold cache: HC={len(hc_idx)}, INSOMNIA={len(patient_idx)}")
    if len(patient_idx) < N_SPLITS * 3:
        raise ValueError(f"Too few patients for {N_SPLITS}-fold CV: {len(patient_idx)}")

    folds: list[FoldCache] = []
    covariates = FEMALE_ONLY_COVARIATES if female_only else BASE_COVARIATES
    for repeat in range(N_REPEATS):
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + repeat)
        for fold, (train_pos, test_pos) in enumerate(splitter.split(patient_idx), start=1):
            train_patient_idx = patient_idx[train_pos]
            test_patient_idx = patient_idx[test_pos]
            train_cpcs, test_cpcs = cv.fit_cpca_project(
                df=df,
                edges=edges,
                hc_idx=hc_idx,
                train_patient_idx=train_patient_idx,
                test_patient_idx=test_patient_idx,
                n_pooled_pcs=100,
                random_state=RANDOM_STATE + 1000 * repeat + fold,
            )
            train_table = df.loc[train_patient_idx].reset_index(drop=True)
            test_table = df.loc[test_patient_idx].reset_index(drop=True)
            x_train_z, x_test_z = residualize_train_apply(
                train_cpcs[:, :PRIMARY_N_CPCS],
                test_cpcs[:, :PRIMARY_N_CPCS],
                train_table,
                test_table,
                covariates,
            )
            y_cov_train, _ = covariate_matrix(train_table, covariates)
            folds.append(
                FoldCache(
                    repeat=repeat + 1,
                    fold=fold,
                    train_subjects=train_table["subject_id"].astype(str).tolist(),
                    test_subjects=test_table["subject_id"].astype(str).tolist(),
                    train_table=train_table,
                    test_table=test_table,
                    x_train_z=x_train_z,
                    x_test_z=x_test_z,
                    y_cov_train=y_cov_train,
                )
            )
        if repeat == 0 or (repeat + 1) % 5 == 0:
            log(f"  {tag} fold cache repeat {repeat + 1}/{N_REPEATS}")

    payload = {"folds": folds, "patient_table": patient_table}
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return folds, patient_table


def residualize_y_train(y_train: np.ndarray, y_cov_train: np.ndarray) -> np.ndarray:
    y_resid = y_train - y_cov_train @ (np.linalg.pinv(y_cov_train) @ y_train)
    mu = np.nanmean(y_resid, axis=0)
    sd = np.nanstd(y_resid, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    return (y_resid - mu) / sd


def predict_from_folds(
    folds: list[FoldCache],
    phenotype_table: pd.DataFrame,
    score_col: str = "oof_brain_score",
) -> pd.DataFrame:
    phen = phenotype_table.set_index("subject_id")[AFFECT_PHENOTYPES]
    rows = []
    for fold in folds:
        y_train = phen.loc[fold.train_subjects, AFFECT_PHENOTYPES].to_numpy(dtype=float)
        y_train_z = residualize_y_train(y_train, fold.y_cov_train)
        model = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6)
        model.fit(fold.x_train_z, y_train_z)
        scores = model.transform(fold.x_test_z)[:, 0]
        sign = np.sign(float(model.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0]))
        if sign == 0:
            sign = 1.0
        for sid, score in zip(fold.test_subjects, sign * scores):
            rows.append({"repeat": fold.repeat, "fold": fold.fold, "subject_id": sid, score_col: float(score)})
    return pd.DataFrame(rows)


def ensemble_scores(predictions: pd.DataFrame, patient_table: pd.DataFrame, score_col: str) -> pd.DataFrame:
    score = predictions.groupby("subject_id", as_index=False)[score_col].mean()
    keep = ["subject_id", "age", "female", "Education_years", "mean_fd", *AFFECT_PHENOTYPES]
    merged = patient_table[keep].copy()
    return score.merge(merged, on="subject_id", how="left")


def run_full_workflow_permutation() -> tuple[pd.DataFrame, pd.DataFrame]:
    folds, patient_table = make_fold_cache(female_only=False)
    phenotype = patient_table[["subject_id", *AFFECT_PHENOTYPES]].copy()
    log("Computing observed full-workflow CV score")
    obs_pred = predict_from_folds(folds, phenotype, score_col="observed_oof_brain_score")
    obs_ens = ensemble_scores(obs_pred, patient_table, "observed_oof_brain_score")
    obs_r, obs_p, obs_n, _ = partial_corr(obs_ens, "observed_oof_brain_score", "SDS", BASE_COVARIATES)

    rng = np.random.default_rng(RANDOM_STATE + 77)
    perm_rows = []
    actual_endpoint_rows = []
    patient_ids = patient_table["subject_id"].astype(str).to_numpy()
    y_actual = patient_table[AFFECT_PHENOTYPES].to_numpy(dtype=float)
    for perm_idx in range(1, N_PERMUTATIONS + 1):
        order = rng.permutation(len(patient_ids))
        perm_pheno = pd.DataFrame(y_actual[order], columns=AFFECT_PHENOTYPES)
        perm_pheno.insert(0, "subject_id", patient_ids)
        perm_pheno["SDS_permuted_endpoint"] = perm_pheno["SDS"]
        pred = predict_from_folds(folds, perm_pheno[["subject_id", *AFFECT_PHENOTYPES]], score_col="perm_oof_brain_score")
        ens = ensemble_scores(pred, patient_table, "perm_oof_brain_score")
        ens = ens.merge(perm_pheno[["subject_id", "SDS_permuted_endpoint"]], on="subject_id", how="left")
        r_perm_endpoint, _, n_perm_endpoint, _ = partial_corr(
            ens,
            "perm_oof_brain_score",
            "SDS_permuted_endpoint",
            BASE_COVARIATES,
        )
        r_actual_endpoint, _, n_actual_endpoint, _ = partial_corr(
            ens,
            "perm_oof_brain_score",
            "SDS",
            BASE_COVARIATES,
        )
        perm_rows.append(
            {
                "permutation": perm_idx,
                "null_type": "permuted_training_and_endpoint_labels",
                "partial_r": r_perm_endpoint,
                "n": n_perm_endpoint,
            }
        )
        actual_endpoint_rows.append(
            {
                "permutation": perm_idx,
                "null_type": "permuted_training_labels_actual_endpoint",
                "partial_r": r_actual_endpoint,
                "n": n_actual_endpoint,
            }
        )
        if perm_idx == 1 or perm_idx % 100 == 0:
            log(f"  full-workflow permutation {perm_idx}/{N_PERMUTATIONS}")

    perm_df = pd.concat([pd.DataFrame(perm_rows), pd.DataFrame(actual_endpoint_rows)], ignore_index=True)
    summary_rows = []
    for null_type, sub in perm_df.groupby("null_type"):
        vals = sub["partial_r"].dropna().to_numpy(dtype=float)
        one_sided = (np.sum(vals >= obs_r) + 1) / (vals.size + 1)
        two_sided = (np.sum(np.abs(vals) >= abs(obs_r)) + 1) / (vals.size + 1)
        summary_rows.append(
            {
                "analysis": "primary_full_workflow_permutation",
                "null_type": null_type,
                "observed_partial_r": obs_r,
                "observed_parametric_p": obs_p,
                "observed_n": obs_n,
                "n_permutations": vals.size,
                "empirical_p_one_sided_positive": one_sided,
                "empirical_p_two_sided_abs": two_sided,
                "null_mean_r": float(np.mean(vals)),
                "null_sd_r": float(np.std(vals, ddof=1)),
                "null_ci025": float(np.percentile(vals, 2.5)),
                "null_ci975": float(np.percentile(vals, 97.5)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    obs_ens.to_csv(OUT_DIR / "primary_observed_cv_scores_recomputed.csv", index=False)
    perm_df.to_csv(OUT_DIR / "primary_full_workflow_permutation_null.csv", index=False)
    summary.to_csv(OUT_DIR / "primary_full_workflow_permutation_summary.csv", index=False)
    return summary, obs_ens


def run_female_only_cv() -> pd.DataFrame:
    folds, patient_table = make_fold_cache(female_only=True)
    phenotype = patient_table[["subject_id", *AFFECT_PHENOTYPES]].copy()
    pred = predict_from_folds(folds, phenotype, score_col="female_only_oof_brain_score")
    ens = ensemble_scores(pred, patient_table, "female_only_oof_brain_score")
    rows = []
    for endpoint in AFFECT_PHENOTYPES:
        r, p, n, rank = partial_corr(ens, "female_only_oof_brain_score", endpoint, FEMALE_ONLY_COVARIATES)
        rows.append(
            {
                "analysis": "female_only_primary_cv",
                "endpoint": endpoint,
                "partial_r": r,
                "p": p,
                "n": n,
                "covariates": "+".join(FEMALE_ONLY_COVARIATES),
                "covariate_rank": rank,
            }
        )
    summary = pd.DataFrame(rows)
    ens.to_csv(OUT_DIR / "female_only_primary_cv_scores.csv", index=False)
    summary.to_csv(OUT_DIR / "female_only_primary_cv_summary.csv", index=False)
    return summary


def load_primary_cv_scores() -> pd.DataFrame:
    score_path = (
        ROOT
        / "derivatives"
        / "contrastive_fc_pls_cv"
        / f"ensemble_scores_{PRIMARY_ATLAS}_{PRIMARY_STRATEGY}_{PRIMARY_ANALYSIS}_cpc{PRIMARY_N_CPCS:02d}.csv"
    )
    df = pd.read_csv(score_path).rename(columns={"predicted_lv1_brain_score_sds_aligned": "primary_brain_score"})
    table_path = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / PRIMARY_ATLAS / PRIMARY_STRATEGY / "analysis_subject_table.csv"
    table = pd.read_csv(table_path)
    extra_cols = [
        "subject_id",
        "PSQI",
        "ISI",
        "sleep-onset latency",
        "sleep efficiency",
        "total sleep time",
        "Trail Making Test A",
        "Digit Span Test",
        "Moca_total_score",
    ]
    extra = table.loc[table["group"].eq("INSOMNIA"), [col for col in extra_cols if col in table.columns]].copy()
    for col in extra.columns:
        if col != "subject_id":
            extra[col] = pd.to_numeric(extra[col], errors="coerce")
    return df.merge(extra, on="subject_id", how="left")


def run_sds_specificity() -> pd.DataFrame:
    df = load_primary_cv_scores()
    endpoints = ["SDS", "SAS", "HAMA", "ISI", "PSQI", "sleep efficiency", "total sleep time"]
    endpoints = [col for col in endpoints if col in df.columns]
    rows = []
    for endpoint in endpoints:
        r, p, n, rank = partial_corr(df, "primary_brain_score", endpoint, BASE_COVARIATES)
        rows.append(
            {
                "analysis": "covariates_only",
                "endpoint": endpoint,
                "partial_r": r,
                "p": p,
                "n": n,
                "covariates": "+".join(BASE_COVARIATES),
                "covariate_rank": rank,
            }
        )
    extra_symptoms = ["SDS", "SAS", "HAMA", "ISI", "PSQI"]
    for endpoint in [col for col in extra_symptoms if col in df.columns]:
        extra = [col for col in extra_symptoms if col in df.columns and col != endpoint]
        covs = BASE_COVARIATES + extra
        r, p, n, rank = partial_corr(df, "primary_brain_score", endpoint, covs)
        rows.append(
            {
                "analysis": "symptom_specificity",
                "endpoint": endpoint,
                "partial_r": r,
                "p": p,
                "n": n,
                "covariates": "+".join(covs),
                "covariate_rank": rank,
            }
        )
    if "sleep efficiency" in df.columns:
        covs = BASE_COVARIATES + [col for col in ["SAS", "HAMA", "ISI", "PSQI", "sleep efficiency"] if col in df.columns]
        r, p, n, rank = partial_corr(df, "primary_brain_score", "SDS", covs)
        rows.append(
            {
                "analysis": "SDS_controlling_affect_sleep",
                "endpoint": "SDS",
                "partial_r": r,
                "p": p,
                "n": n,
                "covariates": "+".join(covs),
                "covariate_rank": rank,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "sds_specificity_partial_correlations.csv", index=False)
    return out


def paths_for_primary_network() -> dict[str, Path]:
    base = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / PRIMARY_ATLAS / PRIMARY_STRATEGY
    return {
        "cpc_loadings": base / PRIMARY_ANALYSIS / "cpc_edge_loadings.npy",
        "edge_meta": base / "fc_edges" / f"{PRIMARY_ATLAS}_edge_metadata.csv",
        "block": base / PRIMARY_ANALYSIS / f"affect_cpc{PRIMARY_N_CPCS:02d}",
    }


def primary_observed_network_pair_loadings() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    paths = paths_for_primary_network()
    edge_meta = pd.read_csv(paths["edge_meta"])
    cpc_load = np.asarray(np.load(paths["cpc_loadings"], mmap_mode="r")[:, :PRIMARY_N_CPCS], dtype=np.float64)
    xw = pd.read_csv(paths["block"] / "pls_brain_weights.csv", index_col=0).loc[
        [f"cPC{i}" for i in range(1, PRIMARY_N_CPCS + 1)],
        "LV1",
    ].to_numpy(dtype=float)
    yw = pd.read_csv(paths["block"] / "pls_phenotype_weights.csv", index_col=0)
    sign = np.sign(float(yw.loc["SDS", "LV1"]))
    if sign == 0:
        sign = 1.0
    edge_weight = cpc_load @ xw * sign
    edge_meta = edge_meta.copy()
    edge_meta["observed_edge_weight"] = edge_weight
    edge_meta["observed_abs_edge_weight"] = np.abs(edge_weight)
    pair = (
        edge_meta.groupby("network_pair")
        .agg(
            n_edges=("observed_edge_weight", "size"),
            observed_mean_signed_weight=("observed_edge_weight", "mean"),
            observed_mean_abs_weight=("observed_abs_edge_weight", "mean"),
            observed_prop_positive=("observed_edge_weight", lambda x: float(np.mean(np.asarray(x) > 0))),
        )
        .reset_index()
    )
    pair["observed_rank_by_abs"] = pair["observed_mean_abs_weight"].rank(ascending=False, method="min")
    return pair, edge_meta, cpc_load


def run_network_loading_bootstrap() -> pd.DataFrame:
    log("Running network-pair loading bootstrap")
    observed_pair, edge_meta, cpc_load = primary_observed_network_pair_loadings()
    paths = paths_for_primary_network()
    x = pd.read_csv(paths["block"] / "pls_brain_cpc_residualized_z.csv").to_numpy(dtype=float)
    y_df = pd.read_csv(paths["block"] / "pls_phenotype_residualized_z.csv")
    y = y_df[AFFECT_PHENOTYPES].to_numpy(dtype=float)
    network_pairs = observed_pair["network_pair"].tolist()
    pair_masks = {pair: edge_meta["network_pair"].eq(pair).to_numpy() for pair in network_pairs}
    rng = np.random.default_rng(RANDOM_STATE + 333)
    rows = []
    for boot in range(1, N_NETWORK_BOOT + 1):
        idx = rng.integers(0, x.shape[0], size=x.shape[0])
        model = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6)
        model.fit(x[idx], y[idx])
        sign = np.sign(float(model.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0]))
        if sign == 0:
            sign = 1.0
        edge_weight = cpc_load @ model.x_weights_[:, 0] * sign
        for pair in network_pairs:
            vals = edge_weight[pair_masks[pair]]
            rows.append(
                {
                    "bootstrap": boot,
                    "network_pair": pair,
                    "boot_mean_signed_weight": float(np.mean(vals)),
                    "boot_mean_abs_weight": float(np.mean(np.abs(vals))),
                    "boot_prop_positive": float(np.mean(vals > 0)),
                }
            )
        if boot == 1 or boot % 100 == 0:
            log(f"  network bootstrap {boot}/{N_NETWORK_BOOT}")
    boot_df = pd.DataFrame(rows)
    summary = (
        boot_df.groupby("network_pair")
        .agg(
            boot_mean_signed_weight=("boot_mean_signed_weight", "mean"),
            boot_signed_ci025=("boot_mean_signed_weight", lambda x: float(np.percentile(x, 2.5))),
            boot_signed_ci975=("boot_mean_signed_weight", lambda x: float(np.percentile(x, 97.5))),
            boot_mean_abs_weight=("boot_mean_abs_weight", "mean"),
            boot_abs_ci025=("boot_mean_abs_weight", lambda x: float(np.percentile(x, 2.5))),
            boot_abs_ci975=("boot_mean_abs_weight", lambda x: float(np.percentile(x, 97.5))),
            boot_prop_positive_mean=("boot_prop_positive", "mean"),
        )
        .reset_index()
    )
    summary = observed_pair.merge(summary, on="network_pair", how="left")
    summary["boot_signed_ci_excludes_zero"] = (summary["boot_signed_ci025"] > 0) | (summary["boot_signed_ci975"] < 0)
    summary["boot_same_direction_prop"] = np.nan
    for idx, row in summary.iterrows():
        vals = boot_df.loc[boot_df["network_pair"].eq(row["network_pair"]), "boot_mean_signed_weight"].to_numpy(dtype=float)
        if row["observed_mean_signed_weight"] > 0:
            summary.loc[idx, "boot_same_direction_prop"] = float(np.mean(vals > 0))
        elif row["observed_mean_signed_weight"] < 0:
            summary.loc[idx, "boot_same_direction_prop"] = float(np.mean(vals < 0))
        else:
            summary.loc[idx, "boot_same_direction_prop"] = np.nan
    summary = summary.sort_values("observed_mean_abs_weight", ascending=False)
    boot_df.to_csv(OUT_DIR / "network_pair_loading_bootstrap_long.csv", index=False)
    summary.to_csv(OUT_DIR / "network_pair_loading_bootstrap_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    ensure_dirs()
    run_network_loading_bootstrap()
