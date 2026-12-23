from __future__ import annotations

import argparse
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
from sklearn.model_selection import KFold

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_contrastive_fc_pls as cfp


AFFECT_PHENOTYPES = ["SAS", "SDS", "HAMA"]
PLS_COVARIATES = ["age", "female", "Education_years", "mean_fd"]
CPCA_COVARIATES = ["age", "female", "mean_fd"]


@dataclass(frozen=True)
class DatasetPaths:
    metadata_path: Path
    edges_path: Path
    table_path: Path


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def dataset_paths(root: Path, atlas: str, strategy: str) -> DatasetPaths:
    if atlas == "schaefer400":
        base = root / "derivatives" / "contrastive_fc_pls" / strategy / "fc_edges"
        return DatasetPaths(
            metadata_path=base / f"subject_fc_metadata_{strategy}.csv",
            edges_path=base / f"subject_fc_edges_{strategy}.npy",
            table_path=cfp.strategy_table(root, strategy),
        )
    if atlas in {"schaefer100", "schaefer200"}:
        base = root / "derivatives" / "contrastive_fc_pls_atlas_replication" / atlas / strategy
        return DatasetPaths(
            metadata_path=base / "fc_edges" / "subject_fc_metadata.csv",
            edges_path=base / "fc_edges" / "subject_fc_edges.npy",
            table_path=base / "analysis_subject_table.csv",
        )
    raise ValueError(f"Unknown atlas: {atlas}")


def load_dataset(root: Path, atlas: str, strategy: str, mmap: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    paths = dataset_paths(root, atlas, strategy)
    for path in [paths.metadata_path, paths.edges_path, paths.table_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    meta = pd.read_csv(paths.metadata_path)
    meta["edge_row"] = np.arange(meta.shape[0])
    table = pd.read_csv(paths.table_path)
    keep = ["group", "subject_id", *PLS_COVARIATES, *AFFECT_PHENOTYPES]
    keep = list(dict.fromkeys([col for col in keep if col in table.columns]))
    merged = meta[["group", "subject_id", "edge_row"]].merge(table[keep], on=["group", "subject_id"], how="left")
    for col in [*PLS_COVARIATES, *AFFECT_PHENOTYPES]:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    edges = np.load(paths.edges_path, mmap_mode="r" if mmap else None)
    return merged, edges


def zscore(values: pd.Series | np.ndarray, mean: float | None = None, sd: float | None = None) -> tuple[np.ndarray, float, float]:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if mean is None:
        mean = float(np.nanmean(x))
    if sd is None:
        sd = float(np.nanstd(x, ddof=1))
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    return (x - mean) / sd, mean, sd


def covariate_matrix_apply(
    table: pd.DataFrame,
    covariates: list[str],
    train_means: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    means = {} if train_means is None else dict(train_means)
    columns = [np.ones(table.shape[0], dtype=float)]
    for covariate in covariates:
        values = pd.to_numeric(table[covariate], errors="coerce").to_numpy(dtype=float)
        if covariate == "female":
            columns.append(values)
            continue
        if covariate not in means:
            means[covariate] = float(np.nanmean(values))
        columns.append(values - means[covariate])
    return np.column_stack(columns), means


def residualize_train_apply(
    train_values: np.ndarray,
    test_values: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    covariates: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    cov_train, means = covariate_matrix_apply(train_table, covariates)
    cov_test, _ = covariate_matrix_apply(test_table, covariates, means)
    beta = np.linalg.pinv(cov_train) @ train_values
    train_resid = train_values - cov_train @ beta
    test_resid = test_values - cov_test @ beta
    mean = np.nanmean(train_resid, axis=0)
    sd = np.nanstd(train_resid, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    return (train_resid - mean) / sd, (test_resid - mean) / sd


def partial_correlation(table: pd.DataFrame, score_col: str, phenotype: str) -> tuple[float, float, int]:
    cols = [score_col, phenotype, *PLS_COVARIATES]
    work = table[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    if work.shape[0] <= len(PLS_COVARIATES) + 3:
        return np.nan, np.nan, int(work.shape[0])
    cov, _ = covariate_matrix_apply(work, PLS_COVARIATES)
    y = zscore(work[score_col])[0]
    x = zscore(work[phenotype])[0]
    y_resid = y - cov @ (np.linalg.pinv(cov) @ y)
    x_resid = x - cov @ (np.linalg.pinv(cov) @ x)
    r, p = stats.pearsonr(x_resid, y_resid)
    return float(r), float(p), int(work.shape[0])


def eligible_indices(df: pd.DataFrame, analysis: str) -> tuple[np.ndarray, np.ndarray]:
    cov_ok = df[["age", "female", "mean_fd"]].notna().all(axis=1)
    if analysis == "low_motion":
        cov_ok &= pd.to_numeric(df["mean_fd"], errors="coerce").le(0.30)
    hc = df.index[df["group"].eq("HC") & cov_ok].to_numpy()

    patient_ok = df[["age", "female", "Education_years", "mean_fd", *AFFECT_PHENOTYPES]].notna().all(axis=1)
    if analysis == "low_motion":
        patient_ok &= pd.to_numeric(df["mean_fd"], errors="coerce").le(0.30)
    patients = df.index[df["group"].eq("INSOMNIA") & patient_ok].to_numpy()
    return hc, patients


def fit_cpca_project(
    df: pd.DataFrame,
    edges: np.ndarray,
    hc_idx: np.ndarray,
    train_patient_idx: np.ndarray,
    test_patient_idx: np.ndarray,
    n_pooled_pcs: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    cpca_idx = np.concatenate([hc_idx, train_patient_idx])
    cpca_table = df.loc[cpca_idx].reset_index(drop=True)
    x_train = np.asarray(edges[df.loc[cpca_idx, "edge_row"].to_numpy(dtype=int)], dtype=np.float64)
    x_test = np.asarray(edges[df.loc[test_patient_idx, "edge_row"].to_numpy(dtype=int)], dtype=np.float64)

    cov_train, means = covariate_matrix_apply(cpca_table, CPCA_COVARIATES)
    cov_test, _ = covariate_matrix_apply(df.loc[test_patient_idx].reset_index(drop=True), CPCA_COVARIATES, means)
    beta = np.linalg.pinv(cov_train) @ x_train
    x_train_resid = x_train - cov_train @ beta
    x_test_resid = x_test - cov_test @ beta
    edge_mean = np.nanmean(x_train_resid, axis=0)
    edge_sd = np.nanstd(x_train_resid, axis=0, ddof=1)
    edge_sd[~np.isfinite(edge_sd) | (edge_sd < 1e-8)] = 1.0
    x_train_z = (x_train_resid - edge_mean) / edge_sd
    x_test_z = (x_test_resid - edge_mean) / edge_sd

    n_components = min(n_pooled_pcs, x_train_z.shape[0] - 2, x_train_z.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state)
    pooled_train = pca.fit_transform(x_train_z)
    pooled_test = pca.transform(x_test_z)

    target = cpca_table["group"].eq("INSOMNIA").to_numpy()
    background = cpca_table["group"].eq("HC").to_numpy()
    scores_t = pooled_train[target] - pooled_train[target].mean(axis=0, keepdims=True)
    scores_b = pooled_train[background] - pooled_train[background].mean(axis=0, keepdims=True)
    ct = scores_t.T @ scores_t / max(scores_t.shape[0] - 1, 1)
    cb = scores_b.T @ scores_b / max(scores_b.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(ct - cb)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] *= -1

    train_patient_cpcs = pooled_train[target] @ eigvecs
    test_patient_cpcs = pooled_test @ eigvecs
    return train_patient_cpcs, test_patient_cpcs


def fold_predictions(
    df: pd.DataFrame,
    train_patient_idx: np.ndarray,
    test_patient_idx: np.ndarray,
    train_cpcs: np.ndarray,
    test_cpcs: np.ndarray,
    n_cpcs_values: list[int],
) -> pd.DataFrame:
    rows = []
    train_table = df.loc[train_patient_idx].reset_index(drop=True)
    test_table = df.loc[test_patient_idx].reset_index(drop=True)
    y_train_raw = train_table[AFFECT_PHENOTYPES].to_numpy(dtype=float)
    y_test_raw = test_table[AFFECT_PHENOTYPES].to_numpy(dtype=float)
    for n_cpcs in n_cpcs_values:
        x_train_raw = train_cpcs[:, :n_cpcs]
        x_test_raw = test_cpcs[:, :n_cpcs]
        x_train, x_test = residualize_train_apply(x_train_raw, x_test_raw, train_table, test_table, PLS_COVARIATES)
        y_train, _y_test = residualize_train_apply(y_train_raw, y_test_raw, train_table, test_table, PLS_COVARIATES)
        model = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-06)
        model.fit(x_train, y_train)
        test_score = model.transform(x_test)[:, 0]
        sign = np.sign(float(model.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0]))
        if sign == 0:
            sign = np.sign(float(model.y_weights_[AFFECT_PHENOTYPES.index("SAS"), 0]))
        if sign == 0:
            sign = 1.0
        for row_idx, score in zip(test_table.index, sign * test_score):
            subject = test_table.loc[row_idx]
            rows.append(
                {
                    "n_cpcs": n_cpcs,
                    "group": subject["group"],
                    "subject_id": subject["subject_id"],
                    "predicted_lv1_brain_score_sds_aligned": float(score),
                    "age": subject["age"],
                    "female": subject["female"],
                    "Education_years": subject["Education_years"],
                    "mean_fd": subject["mean_fd"],
                    "SAS": subject["SAS"],
                    "SDS": subject["SDS"],
                    "HAMA": subject["HAMA"],
                }
            )
    return pd.DataFrame(rows)


def run_config(
    root: Path,
    out_dir: Path,
    atlas: str,
    strategy: str,
    analysis: str,
    n_cpcs_values: list[int],
    n_repeats: int,
    n_splits: int,
    n_pooled_pcs: int,
    random_state: int,
) -> None:
    config_dir = out_dir / atlas / strategy / analysis
    config_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = config_dir / "cv_oof_predictions.csv"
    metrics_path = config_dir / "cv_repeat_metrics.csv"
    existing_predictions = None
    existing_metrics = None
    if predictions_path.exists() and metrics_path.exists():
        existing_predictions = pd.read_csv(predictions_path)
        existing_metrics = pd.read_csv(metrics_path)
        existing_cpcs = set(pd.to_numeric(existing_metrics["n_cpcs"], errors="coerce").dropna().astype(int))
        requested_cpcs = list(dict.fromkeys(int(value) for value in n_cpcs_values))
        missing_cpcs = [value for value in requested_cpcs if value not in existing_cpcs]
        if not missing_cpcs:
            log(f"[{atlas}/{strategy}/{analysis}] Loading existing CV outputs")
            return
        log(f"[{atlas}/{strategy}/{analysis}] Completing missing cPC settings: {missing_cpcs}")
        n_cpcs_values = missing_cpcs

    df, edges = load_dataset(root, atlas, strategy)
    hc_idx, patient_idx = eligible_indices(df, analysis)
    patient_idx = np.array(sorted(patient_idx), dtype=int)
    log(
        f"[{atlas}/{strategy}/{analysis}] HC background={len(hc_idx)}, "
        f"patients={len(patient_idx)}, repeats={n_repeats}, folds={n_splits}"
    )
    if len(patient_idx) < n_splits * 3:
        raise ValueError(f"Too few patients for {n_splits}-fold CV: {len(patient_idx)}")

    all_predictions = []
    repeat_metrics = []
    for repeat in range(n_repeats):
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state + repeat)
        repeat_predictions = []
        for fold, (train_pos, test_pos) in enumerate(splitter.split(patient_idx), start=1):
            train_patient_idx = patient_idx[train_pos]
            test_patient_idx = patient_idx[test_pos]
            train_cpcs, test_cpcs = fit_cpca_project(
                df=df,
                edges=edges,
                hc_idx=hc_idx,
                train_patient_idx=train_patient_idx,
                test_patient_idx=test_patient_idx,
                n_pooled_pcs=n_pooled_pcs,
                random_state=random_state + 1000 * repeat + fold,
            )
            preds = fold_predictions(df, train_patient_idx, test_patient_idx, train_cpcs, test_cpcs, n_cpcs_values)
            preds.insert(0, "fold", fold)
            preds.insert(0, "repeat", repeat + 1)
            preds.insert(0, "analysis", analysis)
            preds.insert(0, "strategy", strategy)
            preds.insert(0, "atlas", atlas)
            repeat_predictions.append(preds)
        repeat_df = pd.concat(repeat_predictions, ignore_index=True)
        all_predictions.append(repeat_df)
        for n_cpcs in n_cpcs_values:
            subset = repeat_df.loc[repeat_df["n_cpcs"].eq(n_cpcs)].copy()
            for phenotype in AFFECT_PHENOTYPES:
                r, p, n = partial_correlation(subset, "predicted_lv1_brain_score_sds_aligned", phenotype)
                repeat_metrics.append(
                    {
                        "atlas": atlas,
                        "strategy": strategy,
                        "analysis": analysis,
                        "repeat": repeat + 1,
                        "n_cpcs": n_cpcs,
                        "phenotype": phenotype,
                        "heldout_partial_r": r,
                        "heldout_p": p,
                        "n": n,
                    }
                )
        if repeat == 0 or (repeat + 1) % 5 == 0 or repeat + 1 == n_repeats:
            log(f"[{atlas}/{strategy}/{analysis}] repeat {repeat + 1}/{n_repeats}")

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(repeat_metrics)
    if existing_predictions is not None and existing_metrics is not None:
        keep_existing_pred = ~pd.to_numeric(existing_predictions["n_cpcs"], errors="coerce").isin(n_cpcs_values)
        keep_existing_metrics = ~pd.to_numeric(existing_metrics["n_cpcs"], errors="coerce").isin(n_cpcs_values)
        predictions = pd.concat([existing_predictions.loc[keep_existing_pred], predictions], ignore_index=True)
        metrics = pd.concat([existing_metrics.loc[keep_existing_metrics], metrics], ignore_index=True)
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)


def summarize(out_dir: Path) -> None:
    metrics = []
    predictions = []
    for path in out_dir.glob("*/*/*/cv_repeat_metrics.csv"):
        metrics.append(pd.read_csv(path))
    for path in out_dir.glob("*/*/*/cv_oof_predictions.csv"):
        predictions.append(pd.read_csv(path))
    if not metrics:
        return
    metrics_df = pd.concat(metrics, ignore_index=True)
    metrics_df.to_csv(out_dir / "all_cv_repeat_metrics.csv", index=False)

    summary_rows = []
    for keys, group in metrics_df.groupby(["atlas", "strategy", "analysis", "n_cpcs", "phenotype"]):
        vals = group["heldout_partial_r"].dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        t_stat, t_p = stats.ttest_1samp(vals, popmean=0.0)
        summary_rows.append(
            {
                "atlas": keys[0],
                "strategy": keys[1],
                "analysis": keys[2],
                "n_cpcs": keys[3],
                "phenotype": keys[4],
                "mean_heldout_partial_r": float(np.mean(vals)),
                "sd_heldout_partial_r": float(np.std(vals, ddof=1)),
                "median_heldout_partial_r": float(np.median(vals)),
                "ci025_repeat_r": float(np.percentile(vals, 2.5)),
                "ci975_repeat_r": float(np.percentile(vals, 97.5)),
                "prop_positive": float(np.mean(vals > 0)),
                "one_sample_t_p_against_zero": float(t_p),
                "n_repeats": int(vals.size),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "all_cv_summary_by_config.csv", index=False)

    if predictions:
        pred_df = pd.concat(predictions, ignore_index=True)
        pred_df.to_csv(out_dir / "all_cv_oof_predictions.csv", index=False)
        ensemble_rows = []
        for keys, group in pred_df.groupby(["atlas", "strategy", "analysis", "n_cpcs"]):
            subject_scores = (
                group.groupby("subject_id", as_index=False)
                .agg(
                    predicted_lv1_brain_score_sds_aligned=("predicted_lv1_brain_score_sds_aligned", "mean"),
                    group=("group", "first"),
                    age=("age", "first"),
                    female=("female", "first"),
                    Education_years=("Education_years", "first"),
                    mean_fd=("mean_fd", "first"),
                    SAS=("SAS", "first"),
                    SDS=("SDS", "first"),
                    HAMA=("HAMA", "first"),
                )
            )
            subject_scores.insert(0, "n_cpcs", keys[3])
            subject_scores.insert(0, "analysis", keys[2])
            subject_scores.insert(0, "strategy", keys[1])
            subject_scores.insert(0, "atlas", keys[0])
            subject_scores.to_csv(out_dir / f"ensemble_scores_{keys[0]}_{keys[1]}_{keys[2]}_cpc{keys[3]:02d}.csv", index=False)
            for phenotype in AFFECT_PHENOTYPES:
                r, p, n = partial_correlation(subject_scores, "predicted_lv1_brain_score_sds_aligned", phenotype)
                ensemble_rows.append(
                    {
                        "atlas": keys[0],
                        "strategy": keys[1],
                        "analysis": keys[2],
                        "n_cpcs": keys[3],
                        "phenotype": phenotype,
                        "ensemble_heldout_partial_r": r,
                        "ensemble_heldout_p": p,
                        "n": n,
                    }
                )
        ensemble = pd.DataFrame(ensemble_rows)
        ensemble.to_csv(out_dir / "all_cv_ensemble_partial_correlations.csv", index=False)
    else:
        ensemble = pd.DataFrame()

    write_summary(out_dir, summary, ensemble)


def md_table(df: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    work = df[columns].copy()
    for col in work.columns:
        if pd.api.types.is_numeric_dtype(work[col]):
            work[col] = work[col].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return work.to_markdown(index=False)


def write_summary(out_dir: Path, summary: pd.DataFrame, ensemble: pd.DataFrame) -> None:
    key_summary = summary[summary["phenotype"].isin(["SAS", "SDS"])].sort_values(
        ["analysis", "n_cpcs", "phenotype", "atlas", "strategy"]
    )
    key_ensemble = ensemble[ensemble["phenotype"].isin(["SAS", "SDS"])].sort_values(
        ["analysis", "n_cpcs", "phenotype", "atlas", "strategy"]
    )
    interpretation = [
        "## Interpretation",
        "",
        "Held-out validation preserves a modest affect-related signal, but it is clearly smaller than the in-sample PLS association. The most reproducible phenotype is SDS; SAS is directionally positive in several no-GSR settings but weaker, and HAMA should not be treated as supported by the current held-out results.",
        "",
    ]
    if not ensemble.empty:
        for phenotype in ["SDS", "SAS"]:
            candidates = ensemble.loc[ensemble["phenotype"].eq(phenotype)].dropna(
                subset=["ensemble_heldout_partial_r", "ensemble_heldout_p"]
            )
            if candidates.empty:
                continue
            best = candidates.sort_values(
                ["ensemble_heldout_p", "ensemble_heldout_partial_r"], ascending=[True, False]
            ).iloc[0]
            interpretation.append(
                f"- Best {phenotype} ensemble result: {best['atlas']} / {best['strategy']} / "
                f"{best['analysis']} / cPC{int(best['n_cpcs'])}, partial r="
                f"{best['ensemble_heldout_partial_r']:.3f}, p={best['ensemble_heldout_p']:.3g}, "
                f"n={int(best['n'])}."
            )
        primary = ensemble.loc[
            ensemble["atlas"].eq("schaefer400")
            & ensemble["strategy"].eq("no_gsr")
            & ensemble["analysis"].eq("main")
            & ensemble["phenotype"].isin(["SAS", "SDS"])
        ].copy()
        if not primary.empty:
            primary = primary.sort_values(["phenotype", "n_cpcs"])
            primary_bits = [
                f"{row.phenotype} cPC{int(row.n_cpcs)} r={row.ensemble_heldout_partial_r:.3f}, p={row.ensemble_heldout_p:.3g}"
                for row in primary.itertuples(index=False)
            ]
            interpretation.extend(
                [
                    "",
                    "Primary no-GSR Schaefer400 main-sample results are positive but not conventionally significant after held-out projection: "
                    + "; ".join(primary_bits)
                    + ". This supports cautious language: a partially generalizable affect/SDS dimension rather than a strong predictive biomarker.",
                ]
            )
    lines = [
        "# Cross-Validated Affect Dimension Validation",
        "",
        "Date: 2026-05-04",
        "",
        "## Design",
        "",
        "- Repeated K-fold held-out validation.",
        "- In each fold, held-out insomnia patients were excluded from cPCA and PLS fitting.",
        "- All eligible HC were used as the background group for cPCA in each fold.",
        "- PLS was trained only on training insomnia patients, then projected to held-out insomnia patients.",
        "- Test scores were sign-aligned so higher values correspond to higher SDS loading.",
        "- Final performance is the partial correlation between out-of-fold brain score and SAS/SDS/HAMA, controlling age, sex, education, and meanFD.",
        "",
        "## Repeat-Level Held-Out Performance",
        "",
        md_table(
            key_summary,
            [
                "atlas",
                "strategy",
                "analysis",
                "n_cpcs",
                "phenotype",
                "mean_heldout_partial_r",
                "median_heldout_partial_r",
                "ci025_repeat_r",
                "ci975_repeat_r",
                "prop_positive",
                "one_sample_t_p_against_zero",
                "n_repeats",
            ],
        ),
        "",
        "## Ensemble Out-of-Fold Performance",
        "",
        "Each subject's repeated out-of-fold scores were averaged before partial correlation.",
        "",
        md_table(
            key_ensemble,
            [
                "atlas",
                "strategy",
                "analysis",
                "n_cpcs",
                "phenotype",
                "ensemble_heldout_partial_r",
                "ensemble_heldout_p",
                "n",
            ],
        ),
        "",
        *interpretation,
        "",
    ]
    (out_dir / "CV_AFFECT_VALIDATION_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-validated held-out validation for affect contrastive FC dimensions.")
    parser.add_argument("--root", type=Path, default=_private_root())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--atlases", nargs="+", choices=["schaefer100", "schaefer200", "schaefer400"], default=["schaefer400"])
    parser.add_argument("--strategies", nargs="+", choices=["no_gsr", "default_gsr"], default=["no_gsr"])
    parser.add_argument("--analysis-sets", nargs="+", choices=["main", "low_motion"], default=["main"])
    parser.add_argument("--n-cpcs", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-pooled-pcs", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=20260504)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir or (root / "derivatives" / "contrastive_fc_pls_cv")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Root: {root}")
    log(f"Output: {out_dir}")
    for atlas in args.atlases:
        for strategy in args.strategies:
            for analysis in args.analysis_sets:
                run_config(
                    root=root,
                    out_dir=out_dir,
                    atlas=atlas,
                    strategy=strategy,
                    analysis=analysis,
                    n_cpcs_values=args.n_cpcs,
                    n_repeats=args.n_repeats,
                    n_splits=args.n_splits,
                    n_pooled_pcs=args.n_pooled_pcs,
                    random_state=args.random_state,
                )
    summarize(out_dir)
    log("CV validation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
