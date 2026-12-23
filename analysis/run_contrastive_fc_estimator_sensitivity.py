from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold


ROOT = _private_root()
SCRIPT_DIR = _SCRIPTS
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_cv_affect_validation as cv


DEFAULT_OUT = ROOT / "derivatives" / "contrastive_fc_estimator_sensitivity"
TS_DIR = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "timeseries_schaefer200_default_gsr"
)
PEARSON_EDGES = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "fc_edges"
    / "subject_fc_edges.npy"
)
EDGE_META = PEARSON_EDGES.parent / "schaefer200_edge_metadata.csv"
PRIMARY_SCORE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_cv"
    / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
)
PRIMARY_BASE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "low_motion"
)

ESTIMATORS = ["pearson", "shrinkage_correlation", "regularized_partial_correlation"]
BLUE = "#3B6F9C"
ORANGE = "#D9792B"
TEAL = "#4C8C87"
GREY = "#A8B0B8"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FC estimator sensitivity for the frozen Schaefer200 contrastive model.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--bootstraps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260504)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def file_sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def fisher_edges(matrix: np.ndarray, tri: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return np.arctanh(np.clip(matrix[tri], -0.999999, 0.999999)).astype(np.float32)


def build_estimator_edges(df: pd.DataFrame, out: Path, force: bool) -> dict[str, Path]:
    edge_dir = out / "fc_edges"
    edge_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "shrinkage_correlation": edge_dir / "subject_fc_edges_shrinkage_correlation.npy",
        "regularized_partial_correlation": edge_dir / "subject_fc_edges_regularized_partial_correlation.npy",
    }
    progress_path = edge_dir / "edge_build_progress.json"
    if all(path.exists() for path in paths.values()) and not force:
        log("Loading cached alternative FC edge matrices")
        return paths

    n_subjects = len(df)
    n_parcels = 200
    tri = np.triu_indices(n_parcels, 1)
    n_edges = len(tri[0])
    arrays = {
        key: np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_subjects, n_edges))
        for key, path in paths.items()
    }
    rows = []
    for pos, row in enumerate(df.itertuples(index=False), start=0):
        ts_path = TS_DIR / f"{row.group}_{row.subject_id}_schaefer200_default_gsr_clean_timeseries.npy"
        ts = np.load(require(ts_path)).astype(np.float64)
        if ts.shape != (240, 200) or not np.isfinite(ts).all():
            raise ValueError(f"Invalid time series {ts_path}: shape={ts.shape}, finite={np.isfinite(ts).all()}")
        lw = LedoitWolf(store_precision=True, assume_centered=False).fit(ts)
        cov = lw.covariance_
        sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        corr = cov / np.outer(sd, sd)
        np.fill_diagonal(corr, 1.0)
        arrays["shrinkage_correlation"][pos] = fisher_edges(corr, tri)

        precision = lw.precision_
        pd_sd = np.sqrt(np.clip(np.diag(precision), 1e-12, None))
        partial = -precision / np.outer(pd_sd, pd_sd)
        np.fill_diagonal(partial, 1.0)
        arrays["regularized_partial_correlation"][pos] = fisher_edges(partial, tri)
        rows.append(
            {
                "edge_row": pos,
                "group": row.group,
                "subject_id": row.subject_id,
                "ledoit_wolf_shrinkage": float(lw.shrinkage_),
            }
        )
        if (pos + 1) % 25 == 0 or pos + 1 == n_subjects:
            for arr in arrays.values():
                arr.flush()
            progress_path.write_text(
                json.dumps({"completed_subjects": pos + 1, "total_subjects": n_subjects}, indent=2),
                encoding="utf-8",
            )
            log(f"Alternative FC estimation {pos + 1}/{n_subjects}")
    pd.DataFrame(rows).to_csv(edge_dir / "ledoit_wolf_subject_qc.csv", index=False)
    return paths


def run_estimator_cv(
    estimator: str,
    df: pd.DataFrame,
    edges: np.ndarray,
    out: Path,
    repeats: int,
    folds: int,
    seed: int,
    resume: bool,
) -> pd.DataFrame:
    estimator_dir = out / "cv" / estimator
    estimator_dir.mkdir(parents=True, exist_ok=True)
    hc_idx, patient_idx = cv.eligible_indices(df, "low_motion")
    patient_idx = np.array(sorted(patient_idx), dtype=int)
    if len(hc_idx) != 95 or len(patient_idx) != 90:
        raise AssertionError(f"Expected HC=95 and INSOMNIA=90, got {len(hc_idx)} and {len(patient_idx)}")

    all_repeat_paths = []
    for repeat in range(repeats):
        repeat_path = estimator_dir / f"oof_repeat_{repeat + 1:02d}.csv"
        all_repeat_paths.append(repeat_path)
        if resume and repeat_path.exists():
            existing = pd.read_csv(repeat_path)
            if existing.subject_id.nunique() == 90:
                log(f"[{estimator}] repeat {repeat + 1}/{repeats} cached")
                continue
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed + repeat)
        parts = []
        for fold, (train_pos, test_pos) in enumerate(splitter.split(patient_idx), start=1):
            train_idx = patient_idx[train_pos]
            test_idx = patient_idx[test_pos]
            train_cpcs, test_cpcs = cv.fit_cpca_project(
                df=df,
                edges=edges,
                hc_idx=hc_idx,
                train_patient_idx=train_idx,
                test_patient_idx=test_idx,
                n_pooled_pcs=100,
                random_state=seed + 1000 * repeat + fold,
            )
            pred = cv.fold_predictions(df, train_idx, test_idx, train_cpcs, test_cpcs, [10])
            pred.insert(0, "fold", fold)
            pred.insert(0, "repeat", repeat + 1)
            pred.insert(0, "estimator", estimator)
            parts.append(pred)
        repeat_df = pd.concat(parts, ignore_index=True)
        if repeat_df.subject_id.nunique() != 90 or len(repeat_df) != 90:
            raise AssertionError(f"Invalid OOF coverage for {estimator} repeat {repeat + 1}")
        repeat_df.to_csv(repeat_path, index=False)
        log(f"[{estimator}] repeat {repeat + 1}/{repeats} complete")
    return pd.concat([pd.read_csv(path) for path in all_repeat_paths], ignore_index=True)


def residual_pair(df: pd.DataFrame, x_col: str, y_col: str) -> tuple[np.ndarray, np.ndarray]:
    cols = [x_col, y_col, *cv.PLS_COVARIATES]
    use = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    cov, _ = cv.covariate_matrix_apply(use, cv.PLS_COVARIATES)
    x = use[x_col].to_numpy(float)
    y = use[y_col].to_numpy(float)
    x = (x - x.mean()) / x.std(ddof=1)
    y = (y - y.mean()) / y.std(ddof=1)
    return x - cov @ (np.linalg.pinv(cov) @ x), y - cov @ (np.linalg.pinv(cov) @ y)


def permutation_p(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int) -> float:
    observed = stats.pearsonr(x, y).statistic
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        value = stats.pearsonr(x, rng.permutation(y)).statistic
        exceed += int(abs(value) >= abs(observed))
    return (exceed + 1) / (n_perm + 1)


def bootstrap_r(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if np.std(x[idx]) > 0 and np.std(y[idx]) > 0:
            vals.append(stats.pearsonr(x[idx], y[idx]).statistic)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_full_loading(df: pd.DataFrame, edges: np.ndarray, seed: int) -> np.ndarray:
    hc_idx, patient_idx = cv.eligible_indices(df, "low_motion")
    all_idx = np.concatenate([hc_idx, patient_idx])
    table = df.loc[all_idx].reset_index(drop=True)
    x = np.asarray(edges[df.loc[all_idx, "edge_row"].to_numpy(int)], dtype=np.float64)
    cov, _ = cv.covariate_matrix_apply(table, cv.CPCA_COVARIATES)
    resid = x - cov @ (np.linalg.pinv(cov) @ x)
    mean = resid.mean(axis=0)
    sd = resid.std(axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    z = (resid - mean) / sd
    pca = PCA(n_components=100, svd_solver="randomized", random_state=seed)
    pooled = pca.fit_transform(z)
    target = table.group.eq("INSOMNIA").to_numpy()
    background = table.group.eq("HC").to_numpy()
    st = pooled[target] - pooled[target].mean(axis=0)
    sb = pooled[background] - pooled[background].mean(axis=0)
    ct = st.T @ st / (len(st) - 1)
    cb = sb.T @ sb / (len(sb) - 1)
    eigvals, eigvecs = np.linalg.eigh(ct - cb)
    eigvecs = eigvecs[:, np.argsort(eigvals)[::-1]]
    patient_cpcs = pooled[target] @ eigvecs
    patient_table = table.loc[target].reset_index(drop=True)
    x_resid, _ = cv.residualize_train_apply(
        patient_cpcs[:, :10], patient_cpcs[:, :10], patient_table, patient_table, cv.PLS_COVARIATES
    )
    phen = patient_table[cv.AFFECT_PHENOTYPES].to_numpy(float)
    y_resid, _ = cv.residualize_train_apply(phen, phen, patient_table, patient_table, cv.PLS_COVARIATES)
    model = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6).fit(x_resid, y_resid)
    sign = np.sign(model.y_weights_[cv.AFFECT_PHENOTYPES.index("SDS"), 0]) or 1.0
    return (pca.components_.T @ eigvecs[:, :10] @ model.x_weights_[:, 0] * sign).astype(np.float64)


def network_contributions(loadings: dict[str, np.ndarray]) -> pd.DataFrame:
    edge_meta = pd.read_csv(require(EDGE_META))
    rows = []
    for estimator, values in loadings.items():
        if len(values) != len(edge_meta):
            raise AssertionError(f"Edge loading length mismatch for {estimator}")
        work = edge_meta[["network_pair"]].copy()
        work["loading"] = values
        for pair, group in work.groupby("network_pair", sort=False):
            rows.append(
                {
                    "estimator": estimator,
                    "network_pair": pair,
                    "mean_absolute_loading": float(np.mean(np.abs(group.loading))),
                    "root_mean_square_loading": float(np.sqrt(np.mean(group.loading**2))),
                }
            )
    return pd.DataFrame(rows)


def setup_style() -> None:
    sns.set_theme(style="white", context="paper")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "legend.frameon": False,
        }
    )


def export_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix, kwargs in {".png": {"dpi": 600}, ".tiff": {"dpi": 600}, ".svg": {}, ".pdf": {}}.items():
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", facecolor="white", **kwargs)


def make_figure(summary: pd.DataFrame, scores: pd.DataFrame, loading_similarity: pd.DataFrame, network: pd.DataFrame, out: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
    palette = {"pearson": ORANGE, "shrinkage_correlation": BLUE, "regularized_partial_correlation": TEAL}
    labels = {"pearson": "Pearson", "shrinkage_correlation": "Shrinkage correlation", "regularized_partial_correlation": "Regularized partial correlation"}

    ax = axes[0, 0]
    order = ESTIMATORS
    y = np.arange(len(order))[::-1]
    for yi, estimator in zip(y, order):
        row = summary.loc[summary.estimator.eq(estimator)].iloc[0]
        ax.plot([row.bootstrap_ci025, row.bootstrap_ci975], [yi, yi], color="#C8D0D7", lw=2)
        ax.scatter(row.partial_r_sds, yi, color=palette[estimator], s=34, edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(0, color="#6F767C", lw=0.8)
    ax.set_yticks(y, [labels[x] for x in order])
    ax.set_xlabel("Partial r with SDS")
    ax.set_title("Estimator-specific SDS association")
    ax.text(-0.14, 1.08, "a", transform=ax.transAxes, fontweight="bold", fontsize=11)

    ax = axes[0, 1]
    for estimator in ESTIMATORS[1:]:
        sub = scores[["subject_id", "pearson", estimator]].dropna()
        sns.regplot(
            data=sub,
            x="pearson",
            y=estimator,
            ax=ax,
            color=palette[estimator],
            scatter_kws={"s": 12, "alpha": 0.45},
            line_kws={"lw": 1.2},
            label=labels[estimator],
        )
    ax.set_xlabel("Pearson FC brain score")
    ax.set_ylabel("Alternative FC brain score")
    ax.set_title("Subject-level score convergence")
    ax.legend(fontsize=6.5)
    ax.text(-0.14, 1.08, "b", transform=ax.transAxes, fontweight="bold", fontsize=11)

    ax = axes[1, 0]
    pivot = loading_similarity.pivot(index="estimator_a", columns="estimator_b", values="spearman_r")
    pivot = pivot.reindex(index=ESTIMATORS, columns=ESTIMATORS)
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, square=True, cbar_kws={"label": "Spearman rho"}, ax=ax)
    ax.set_xticklabels([labels[x] for x in ESTIMATORS], rotation=35, ha="right")
    ax.set_yticklabels([labels[x] for x in ESTIMATORS], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Edge-loading similarity")
    ax.text(-0.14, 1.08, "c", transform=ax.transAxes, fontweight="bold", fontsize=11)

    ax = axes[1, 1]
    mean_net = network.groupby("network_pair", as_index=False).mean(numeric_only=True)
    top = mean_net.nlargest(10, "mean_absolute_loading").network_pair.tolist()
    plot = network[network.network_pair.isin(top)].copy()
    rank = mean_net.set_index("network_pair").loc[top].sort_values("mean_absolute_loading").index.tolist()
    plot["network_pair_display"] = plot["network_pair"].str.replace("__", "-", regex=False)
    rank_display = [value.replace("__", "-") for value in rank]
    sns.pointplot(
        data=plot,
        x="mean_absolute_loading",
        y="network_pair_display",
        hue="estimator",
        order=rank_display,
        hue_order=ESTIMATORS,
        palette=palette,
        linestyles="",
        markers=["o", "s", "D"],
        errorbar=None,
        dodge=0.45,
        ax=ax,
    )
    ax.set_xlabel("Mean absolute edge loading")
    ax.set_ylabel("")
    ax.set_title("Network contribution convergence")
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.text(-0.14, 1.08, "d", transform=ax.transAxes, fontweight="bold", fontsize=11)
    export_figure(fig, out / "figure_fc_estimator_sensitivity")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.repeats = 2
        args.folds = 2
        args.permutations = 20
        args.bootstraps = 100
        if args.output_dir == DEFAULT_OUT:
            args.output_dir = DEFAULT_OUT.parent / "contrastive_fc_estimator_sensitivity_smoke"
    out = args.output_dir.resolve()
    if args.force and out.exists():
        raise FileExistsError("Use a fresh private output directory: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for path in [TS_DIR, PEARSON_EDGES, EDGE_META, PRIMARY_SCORE]:
        require(path)
    df, pearson_edges = cv.load_dataset(ROOT, "schaefer200", "default_gsr", mmap=True)
    if pearson_edges.shape != (239, 19900):
        raise AssertionError(f"Unexpected Pearson matrix shape: {pearson_edges.shape}")
    alt_paths = build_estimator_edges(df, out, force=args.force)
    edge_map = {
        "pearson": pearson_edges,
        "shrinkage_correlation": np.load(alt_paths["shrinkage_correlation"], mmap_mode="r"),
        "regularized_partial_correlation": np.load(alt_paths["regularized_partial_correlation"], mmap_mode="r"),
    }

    # Exact reconstruction check for the frozen Pearson estimator.
    tri = np.triu_indices(200, 1)
    first_row = df.iloc[0]
    first_ts = np.load(TS_DIR / f"{first_row.group}_{first_row.subject_id}_schaefer200_default_gsr_clean_timeseries.npy")
    reconstructed = fisher_edges(np.corrcoef(first_ts, rowvar=False), tri)
    pearson_reconstruction_error = float(np.max(np.abs(reconstructed - np.asarray(pearson_edges[0]))))
    if pearson_reconstruction_error > 1e-5:
        raise AssertionError(f"Pearson reconstruction error too large: {pearson_reconstruction_error}")

    all_scores = []
    repeat_rows = []
    for estimator in ESTIMATORS:
        oof = run_estimator_cv(estimator, df, edge_map[estimator], out, args.repeats, args.folds, args.seed, args.resume)
        oof.to_csv(out / f"oof_predictions_{estimator}.csv", index=False)
        for repeat, group in oof.groupby("repeat"):
            r, p, n = cv.partial_correlation(group, "predicted_lv1_brain_score_sds_aligned", "SDS")
            repeat_rows.append({"estimator": estimator, "repeat": repeat, "partial_r_sds": r, "analytic_p": p, "n": n})
        score = (
            oof.groupby("subject_id", as_index=False)
            .agg(
                brain_score=("predicted_lv1_brain_score_sds_aligned", "mean"),
                group=("group", "first"),
                age=("age", "first"),
                female=("female", "first"),
                Education_years=("Education_years", "first"),
                mean_fd=("mean_fd", "first"),
                SDS=("SDS", "first"),
            )
        )
        score.insert(1, "estimator", estimator)
        all_scores.append(score)
    repeat_df = pd.DataFrame(repeat_rows)
    repeat_df.to_csv(out / "repeat_level_estimator_results.csv", index=False)
    scores_long = pd.concat(all_scores, ignore_index=True)
    scores_long.to_csv(out / "subject_estimator_brain_scores_long.csv", index=False)

    primary = pd.read_csv(PRIMARY_SCORE)[["subject_id", "predicted_lv1_brain_score_sds_aligned"]].rename(
        columns={"predicted_lv1_brain_score_sds_aligned": "frozen_primary_score"}
    )
    score_wide = scores_long.pivot(index="subject_id", columns="estimator", values="brain_score").reset_index()
    score_wide = score_wide.merge(primary, on="subject_id", how="left")
    pearson_frozen_r = float(stats.pearsonr(score_wide["pearson"], score_wide["frozen_primary_score"]).statistic)
    pearson_frozen_max_abs_error = float(
        np.max(np.abs(score_wide["pearson"] - score_wide["frozen_primary_score"]))
    )
    if pearson_frozen_r < 0.999999 or pearson_frozen_max_abs_error > 1e-10:
        raise AssertionError(
            "The rerun Pearson OOF score does not reproduce the frozen primary score: "
            f"r={pearson_frozen_r}, max_abs_error={pearson_frozen_max_abs_error}"
        )
    score_wide.to_csv(out / "subject_estimator_brain_scores_wide.csv", index=False)

    summary_rows = []
    for i, estimator in enumerate(ESTIMATORS):
        score = scores_long[scores_long.estimator.eq(estimator)].copy()
        x, y = residual_pair(score, "brain_score", "SDS")
        r = stats.pearsonr(x, y).statistic
        p = stats.pearsonr(x, y).pvalue
        p_perm = permutation_p(x, y, args.permutations, args.seed + i)
        ci025, ci975 = bootstrap_r(x, y, args.bootstraps, args.seed + 100 + i)
        alignment = np.nan
        if estimator != "pearson":
            merged = score[["subject_id", "brain_score", *cv.PLS_COVARIATES]].merge(
                scores_long[scores_long.estimator.eq("pearson")][["subject_id", "brain_score"]].rename(columns={"brain_score": "pearson_score"}),
                on="subject_id",
                how="inner",
            )
            xa, ya = residual_pair(merged, "brain_score", "pearson_score")
            alignment = stats.pearsonr(xa, ya).statistic
        reps = repeat_df[repeat_df.estimator.eq(estimator)].partial_r_sds
        summary_rows.append(
            {
                "estimator": estimator,
                "partial_r_sds": float(r),
                "analytic_p": float(p),
                "permutation_p": float(p_perm),
                "bootstrap_ci025": ci025,
                "bootstrap_ci975": ci975,
                "repeat_mean_r": float(reps.mean()),
                "repeat_sd_r": float(reps.std(ddof=1)),
                "repeat_prop_positive": float((reps > 0).mean()),
                "partial_r_with_pearson_score": alignment,
                "n": int(len(x)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "fc_estimator_sds_associations.csv", index=False)

    load_dir = out / "edge_loadings"
    load_dir.mkdir(exist_ok=True)
    loadings = {}
    for i, estimator in enumerate(ESTIMATORS):
        path = load_dir / f"edge_loading_{estimator}.npy"
        if args.resume and path.exists():
            loading = np.load(path)
        else:
            log(f"Fitting full-data loading for {estimator}")
            loading = fit_full_loading(df, edge_map[estimator], args.seed + i)
            np.save(path, loading)
        loadings[estimator] = loading

    similarity_rows = []
    for estimator_a in ESTIMATORS:
        for estimator_b in ESTIMATORS:
            similarity_rows.append(
                {
                    "estimator_a": estimator_a,
                    "estimator_b": estimator_b,
                    "spearman_r": float(stats.spearmanr(loadings[estimator_a], loadings[estimator_b]).statistic),
                    "pearson_r": float(stats.pearsonr(loadings[estimator_a], loadings[estimator_b]).statistic),
                }
            )
    loading_similarity = pd.DataFrame(similarity_rows)
    loading_similarity.to_csv(out / "edge_loading_similarity.csv", index=False)
    network = network_contributions(loadings)
    network.to_csv(out / "network_pair_estimator_contributions.csv", index=False)

    make_figure(summary, score_wide, loading_similarity, network, out)

    alternatives = summary[summary.estimator.ne("pearson")]
    decision = {
        "sample_n": 90,
        "hc_background_n": 95,
        "all_estimator_directions_positive": bool((summary.partial_r_sds > 0).all()),
        "at_least_one_alternative_permutation_p_lt_0_05": bool((alternatives.permutation_p < 0.05).any()),
        "all_alternative_score_alignments_positive": bool((alternatives.partial_r_with_pearson_score > 0).all()),
        "recommended_interpretation": "Estimator robustness is supported when alternative FC estimators preserve a positive SDS association and converge with the Pearson-derived subject score and edge pattern.",
        "analysis_role": "prespecified sensitivity analysis; it does not replace the Pearson FC primary model",
    }
    (out / "FC_ESTIMATOR_SENSITIVITY_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    lines = [
        "# FC estimator sensitivity summary",
        "",
        "The frozen Schaefer200 low-motion analysis was repeated with Pearson correlation, Ledoit-Wolf shrinkage correlation, and Ledoit-Wolf regularized partial correlation. All representation learning and prediction steps were refitted within the same repeated held-out folds.",
        "",
        "## SDS associations",
        "",
    ]
    for row in summary.itertuples():
        lines.append(
            f"- {row.estimator}: partial r = {row.partial_r_sds:.3f}, analytic P = {row.analytic_p:.4g}, permutation P = {row.permutation_p:.4g}, 95% bootstrap CI [{row.bootstrap_ci025:.3f}, {row.bootstrap_ci975:.3f}], n = {row.n}."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This package evaluates whether the main direction depends on ordinary Pearson correlation. Alternative estimators are treated as robustness checks, not as a new model search. Subject-score and loading similarities quantify representational convergence even when effect sizes differ.",
        ]
    )
    (out / "FC_ESTIMATOR_SENSITIVITY_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "output_dir": str(out),
        "estimators": ESTIMATORS,
        "repeats": args.repeats,
        "folds": args.folds,
        "permutations": args.permutations,
        "bootstraps": args.bootstraps,
        "seed": args.seed,
        "python": sys.version,
        "platform": platform.platform(),
        "pearson_edges_sha256": file_sha256(PEARSON_EDGES),
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    runtime = {"elapsed_seconds": time.time() - started, "completed_at": datetime.now().isoformat(timespec="seconds")}
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    qa = {
        "status": "PASS",
        "pearson_reconstruction_max_abs_error": pearson_reconstruction_error,
        "rerun_pearson_vs_frozen_score_r": pearson_frozen_r,
        "rerun_pearson_vs_frozen_score_max_abs_error": pearson_frozen_max_abs_error,
        "edge_matrix_shapes": {key: list(value.shape) for key, value in edge_map.items()},
        "oof_subjects_per_estimator": scores_long.groupby("estimator").subject_id.nunique().to_dict(),
        "expected_prediction_rows_per_estimator": int(args.repeats * 90),
        "figure_png_bytes": (out / "figure_fc_estimator_sensitivity.png").stat().st_size,
    }
    (out / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    log(f"Completed in {(time.time() - started) / 60:.1f} min")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
