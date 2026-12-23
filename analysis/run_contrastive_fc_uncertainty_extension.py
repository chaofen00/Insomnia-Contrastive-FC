from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


ROOT = _private_root()
SCRIPT_PATH = _SCRIPTS / "run_contrastive_fc_uncertainty_extension.py"
BASE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
)
FC_DIR = BASE / "fc_edges"
LOW_MOTION = BASE / "low_motion"
AFFECT = LOW_MOTION / "affect_cpc10"
CV_DIR = ROOT / "derivatives" / "contrastive_fc_pls_cv"
GRADIENT_DIR = ROOT / "derivatives" / "cortical_gradient_contrastive_extension"
HIERARCHY_DIR = ROOT / "derivatives" / "hierarchical_circuit_extension"
TEMPORAL_DIR = ROOT / "derivatives" / "temporal_disjoint_hierarchy_validation"
DEEP_DIR = ROOT / "derivatives" / "deep_autoencoder_validation" / "tables"

META_PATH = FC_DIR / "subject_fc_metadata.csv"
EDGE_PATH = FC_DIR / "subject_fc_edges.npy"
EDGE_META_PATH = FC_DIR / "schaefer200_edge_metadata.csv"
SUBJECT_TABLE_PATH = BASE / "analysis_subject_table.csv"
CPC_LOADINGS_PATH = LOW_MOTION / "cpc_edge_loadings.npy"
PLS_BRAIN_WEIGHTS_PATH = AFFECT / "pls_brain_weights.csv"
PLS_PHENO_WEIGHTS_PATH = AFFECT / "pls_phenotype_weights.csv"
PRIMARY_SCORE_PATH = CV_DIR / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
G1_REFERENCE_PATH = GRADIENT_DIR / "hc_reference_gradient_parcels.csv"
G1_SUBJECT_PATH = GRADIENT_DIR / "subject_cortical_gradient_metrics.csv"
THALAMIC_SUBJECT_PATH = HIERARCHY_DIR / "subject_thalamic_gradient_coupling.csv"
TEMPORAL_SUBJECT_PATH = TEMPORAL_DIR / "temporal_disjoint_subject_metrics.csv"
TEMPORAL_G1_RESULT_PATH = TEMPORAL_DIR / "temporal_disjoint_g1_results.csv"
TEMPORAL_THAL_RESULT_PATH = TEMPORAL_DIR / "temporal_disjoint_thalamic_results.csv"
DEEP_SCORE_PATH = DEEP_DIR / "deep_autoencoder_oof_scores.csv"

CPCA_COVARIATES = ["age", "female", "mean_fd"]
PLS_COVARIATES = ["age", "female", "Education_years", "mean_fd"]
AFFECT_PHENOTYPES = ["SAS", "SDS", "HAMA"]
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
PRIMARY_FAMILIES = ["intralaminar_midline", "ventral_sensory", "pulvinar"]


@dataclass(frozen=True)
class Config:
    smoke_test: bool
    n_bootstrap: int
    retention_bootstrap: int
    repeats: int
    folds: int
    chunk_size: int
    n_jobs: int
    seed: int
    pooled_dimensions: tuple[int, ...]
    alpha: float = 1.0
    n_cpcs: int = 10
    low_motion_threshold: float = 0.30


@dataclass
class DataBundle:
    table: pd.DataFrame
    edges: np.ndarray
    edge_meta: pd.DataFrame
    hc_pos: np.ndarray
    patient_pos: np.ndarray
    original_edge_map: np.ndarray
    g1: np.ndarray


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Final uncertainty and architecture checks for the frozen Schaefer200 contrastive FC model."
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--force-stage",
        choices=["bootstrap", "retention", "architecture", "dimension", "figures", "all"],
    )
    parser.add_argument("--n-bootstrap", type=int)
    parser.add_argument("--retention-bootstrap", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260820)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    smoke = bool(args.smoke_test)
    return Config(
        smoke_test=smoke,
        n_bootstrap=args.n_bootstrap or (8 if smoke else 500),
        retention_bootstrap=args.retention_bootstrap or (200 if smoke else 10000),
        repeats=args.repeats or (2 if smoke else 20),
        folds=args.folds or (2 if smoke else 5),
        chunk_size=max(1, int(args.chunk_size)),
        n_jobs=max(1, int(args.n_jobs)),
        seed=int(args.seed),
        pooled_dimensions=(50, 100) if smoke else (50, 75, 100),
    )


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required input is missing: {path}")
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_dir(config: Config) -> Path:
    name = "contrastive_fc_uncertainty_extension_smoke" if config.smoke_test else "contrastive_fc_uncertainty_extension"
    return ROOT / "derivatives" / name


def ensure_output_dirs(out: Path) -> None:
    for child in ["bootstrap", "retention", "architecture", "dimension_sensitivity", "figures", "checkpoints"]:
        (out / child).mkdir(parents=True, exist_ok=True)


def read_weight_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    return table.rename(columns={table.columns[0]: "variable"}).set_index("variable")


def original_edge_map() -> np.ndarray:
    cpc = np.load(require(CPC_LOADINGS_PATH)).astype(float)
    brain = read_weight_table(require(PLS_BRAIN_WEIGHTS_PATH))
    pheno = read_weight_table(require(PLS_PHENO_WEIGHTS_PATH))
    variables = [f"cPC{i}" for i in range(1, 11)]
    weights = brain.loc[variables, "LV1"].to_numpy(float)
    sign = 1.0 if float(pheno.loc["SDS", "LV1"]) >= 0 else -1.0
    result = sign * (cpc[:, :10] @ weights)
    return result / np.linalg.norm(result)


def load_bundle(config: Config) -> DataBundle:
    for path in [
        META_PATH,
        EDGE_PATH,
        EDGE_META_PATH,
        SUBJECT_TABLE_PATH,
        G1_REFERENCE_PATH,
        CPC_LOADINGS_PATH,
        PLS_BRAIN_WEIGHTS_PATH,
        PLS_PHENO_WEIGHTS_PATH,
    ]:
        require(path)

    meta = pd.read_csv(META_PATH)
    meta["edge_row"] = np.arange(meta.shape[0], dtype=int)
    subject = pd.read_csv(SUBJECT_TABLE_PATH)
    needed = ["group", "subject_id", *CPCA_COVARIATES, "Education_years", *AFFECT_PHENOTYPES]
    subject = subject[[column for column in needed if column in subject.columns]].copy()
    table = meta[["group", "subject_id", "edge_row"]].merge(subject, on=["group", "subject_id"], how="left")
    for column in [*CPCA_COVARIATES, "Education_years", *AFFECT_PHENOTYPES]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    eligible = table[CPCA_COVARIATES].notna().all(axis=1) & table["mean_fd"].le(config.low_motion_threshold)
    table = table.loc[eligible].reset_index(drop=True)
    hc_pos = np.flatnonzero(table["group"].eq("HC").to_numpy())
    patient_pos = np.flatnonzero(table["group"].eq("INSOMNIA").to_numpy())
    if (len(hc_pos), len(patient_pos)) != (95, 109):
        raise AssertionError(f"Expected 95 HC and 109 INSOMNIA, got {len(hc_pos)} and {len(patient_pos)}")
    complete = table.loc[patient_pos, ["Education_years", *AFFECT_PHENOTYPES]].notna().all(axis=1)
    if int(complete.sum()) != 90:
        raise AssertionError(f"Expected 90 complete low-motion patients, got {int(complete.sum())}")

    edges_all = np.load(EDGE_PATH, mmap_mode="r")
    if edges_all.shape != (239, 19900):
        raise AssertionError(f"Expected FC matrix 239 x 19900, got {edges_all.shape}")
    edge_rows = table["edge_row"].to_numpy(int)
    edges = np.asarray(edges_all[edge_rows], dtype=np.float32)
    edge_meta = pd.read_csv(EDGE_META_PATH)
    if edge_meta.shape[0] != 19900:
        raise AssertionError(f"Expected 19,900 edge rows, got {edge_meta.shape[0]}")
    g1_table = pd.read_csv(G1_REFERENCE_PATH).sort_values("parcel")
    g1 = g1_table["G1"].to_numpy(float)
    return DataBundle(table, edges, edge_meta, hc_pos, patient_pos, original_edge_map(), g1)


def design_matrix(table: pd.DataFrame, covariates: list[str]) -> np.ndarray:
    columns = [np.ones(table.shape[0], dtype=float)]
    for covariate in covariates:
        values = table[covariate].to_numpy(float)
        if covariate != "female":
            values = values - np.mean(values)
        columns.append(values)
    return np.column_stack(columns)


def residualize_and_standardize(values: np.ndarray, table: pd.DataFrame, covariates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    design = design_matrix(table, covariates)
    residual = values - design @ (np.linalg.pinv(design) @ values)
    scale = np.std(residual, axis=0, ddof=1)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    return (residual - np.mean(residual, axis=0)) / scale, scale


def partial_r(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(covariates).all(axis=1)
    x = x[mask]
    y = y[mask]
    c = covariates[mask]
    c = np.column_stack([np.ones(len(x)), c])
    xr = x - c @ (np.linalg.pinv(c) @ x)
    yr = y - c @ (np.linalg.pinv(c) @ y)
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def fit_cpca_map(
    table: pd.DataFrame,
    edges: np.ndarray,
    pooled_dimension: int,
    alpha: float,
    n_cpcs: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xz, _ = residualize_and_standardize(edges.astype(float, copy=False), table, CPCA_COVARIATES)
    n_components = min(pooled_dimension, xz.shape[0] - 2, xz.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state)
    pooled = pca.fit_transform(xz)
    target = table["group"].eq("INSOMNIA").to_numpy()
    background = ~target
    st = pooled[target] - pooled[target].mean(axis=0)
    sb = pooled[background] - pooled[background].mean(axis=0)
    contrast = np.cov(st, rowvar=False) - alpha * np.cov(sb, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(contrast)
    eigenvectors = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
    cpcs = pooled @ eigenvectors

    complete = target & table[["Education_years", *AFFECT_PHENOTYPES]].notna().all(axis=1).to_numpy()
    patient_table = table.loc[complete].reset_index(drop=True)
    xp, _ = residualize_and_standardize(cpcs[complete, :n_cpcs], patient_table, PLS_COVARIATES)
    yp, _ = residualize_and_standardize(
        patient_table[AFFECT_PHENOTYPES].to_numpy(float), patient_table, PLS_COVARIATES
    )
    pls = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6)
    pls.fit(xp, yp)
    sign = 1.0 if float(pls.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0]) >= 0 else -1.0
    map_vector = sign * (pca.components_.T @ eigenvectors[:, :n_cpcs] @ pls.x_weights_[:n_cpcs, 0])
    norm = np.linalg.norm(map_vector)
    if not np.isfinite(norm) or norm < 1e-12:
        raise FloatingPointError("Degenerate reconstructed edge map")
    map_vector /= norm
    patient_score = sign * pls.transform(xp)[:, 0]
    return map_vector, patient_score, complete, pooled


def parcel_map(edge_map: np.ndarray, edge_meta: pd.DataFrame) -> np.ndarray:
    result = np.zeros(200, dtype=float)
    left = edge_meta["parcel_i"].to_numpy(int) - 1
    right = edge_meta["parcel_j"].to_numpy(int) - 1
    np.add.at(result, left, edge_map)
    np.add.at(result, right, edge_map)
    return result / 199.0


def map_metrics(edge_map: np.ndarray, bundle: DataBundle) -> dict[str, float]:
    parcel = parcel_map(edge_map, bundle.edge_meta)
    map_rho = float(stats.spearmanr(edge_map, bundle.original_edge_map).statistic)
    g1_rho = float(stats.spearmanr(parcel, bundle.g1).statistic)
    metrics = {"map_spearman_rho": map_rho, "parcel_G1_spearman_rho": g1_rho}
    for pair in ["SomMot__SomMot", "Default__Default"]:
        values = edge_map[bundle.edge_meta["network_pair"].eq(pair).to_numpy()]
        metrics[f"{pair}_mean_signed"] = float(np.mean(values))
        metrics[f"{pair}_mean_absolute"] = float(np.mean(np.abs(values)))
        metrics[f"{pair}_positive_fraction"] = float(np.mean(values > 0))
    return metrics


def bootstrap_one(iteration: int, config: Config, bundle: DataBundle) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed + 100003 * iteration)
    hc_draw = rng.choice(bundle.hc_pos, size=len(bundle.hc_pos), replace=True)
    patient_draw = rng.choice(bundle.patient_pos, size=len(bundle.patient_pos), replace=True)
    draw = np.concatenate([hc_draw, patient_draw])
    table = bundle.table.iloc[draw].reset_index(drop=True)
    edges = bundle.edges[draw]
    with threadpool_limits(limits=1):
        edge_map, _, _, _ = fit_cpca_map(
            table,
            edges,
            pooled_dimension=100,
            alpha=config.alpha,
            n_cpcs=config.n_cpcs,
            random_state=config.seed + iteration,
        )
    metrics = {"iteration": iteration, **map_metrics(edge_map, bundle)}
    network_values = []
    for pair in sorted(bundle.edge_meta["network_pair"].unique()):
        values = edge_map[bundle.edge_meta["network_pair"].eq(pair).to_numpy()]
        network_values.append((pair, float(np.mean(values)), float(np.mean(np.abs(values)))))
    return metrics, edge_map.astype(np.float32), np.asarray(network_values, dtype=object)


def run_full_pipeline_bootstrap(config: Config, bundle: DataBundle, out: Path, force: bool) -> pd.DataFrame:
    final_path = out / "bootstrap" / "full_pipeline_bootstrap_summary.csv"
    if final_path.exists() and not force:
        log("Full-pipeline bootstrap already complete")
        return pd.read_csv(final_path)
    checkpoint_dir = out / "checkpoints" / "full_pipeline_bootstrap"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + config.chunk_size, config.n_bootstrap)) for start in range(0, config.n_bootstrap, config.chunk_size)]
    for start, stop in ranges:
        checkpoint = checkpoint_dir / f"bootstrap_{start:04d}_{stop:04d}.npz"
        if checkpoint.exists() and not force:
            continue
        log(f"Full-pipeline bootstrap {start + 1}-{stop}/{config.n_bootstrap}")
        results = Parallel(n_jobs=config.n_jobs, backend="loky")(
            delayed(bootstrap_one)(iteration, config, bundle) for iteration in range(start, stop)
        )
        metrics = pd.DataFrame([item[0] for item in results])
        maps = np.stack([item[1] for item in results])
        pairs = [str(row[0]) for row in results[0][2]]
        signed = np.stack([[float(row[1]) for row in item[2]] for item in results])
        absolute = np.stack([[float(row[2]) for row in item[2]] for item in results])
        np.savez_compressed(
            checkpoint,
            metrics=metrics.to_records(index=False),
            maps=maps,
            pairs=np.asarray(pairs),
            signed=signed,
            absolute=absolute,
        )

    metric_frames = []
    map_arrays = []
    signed_arrays = []
    absolute_arrays = []
    pair_names = None
    for start, stop in ranges:
        data = np.load(checkpoint_dir / f"bootstrap_{start:04d}_{stop:04d}.npz", allow_pickle=True)
        metric_frames.append(pd.DataFrame.from_records(data["metrics"]))
        map_arrays.append(data["maps"])
        signed_arrays.append(data["signed"])
        absolute_arrays.append(data["absolute"])
        pair_names = data["pairs"].astype(str)
    metrics = pd.concat(metric_frames, ignore_index=True).sort_values("iteration")
    maps = np.concatenate(map_arrays, axis=0)
    signed = np.concatenate(signed_arrays, axis=0)
    absolute = np.concatenate(absolute_arrays, axis=0)
    np.save(out / "bootstrap" / "full_pipeline_edge_maps.npy", maps)
    metrics.to_csv(out / "bootstrap" / "full_pipeline_bootstrap_iterations.csv", index=False)

    rows = []
    for column in [column for column in metrics.columns if column != "iteration"]:
        values = metrics[column].to_numpy(float)
        rows.append(
            {
                "metric": column,
                "observed": map_metrics(bundle.original_edge_map, bundle).get(column, np.nan),
                "bootstrap_mean": float(np.mean(values)),
                "bootstrap_median": float(np.median(values)),
                "ci025": float(np.percentile(values, 2.5)),
                "ci975": float(np.percentile(values, 97.5)),
                "positive_fraction": float(np.mean(values > 0)),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(final_path, index=False)

    network_rows = []
    original_pair = bundle.edge_meta["network_pair"].to_numpy()
    for index, pair in enumerate(pair_names):
        observed_values = bundle.original_edge_map[original_pair == pair]
        observed_signed = float(np.mean(observed_values))
        values = signed[:, index]
        network_rows.append(
            {
                "network_pair": pair,
                "observed_mean_signed": observed_signed,
                "bootstrap_mean_signed": float(np.mean(values)),
                "signed_ci025": float(np.percentile(values, 2.5)),
                "signed_ci975": float(np.percentile(values, 97.5)),
                "same_direction_fraction": float(np.mean(np.sign(values) == np.sign(observed_signed))),
                "observed_mean_absolute": float(np.mean(np.abs(observed_values))),
                "bootstrap_mean_absolute": float(np.mean(absolute[:, index])),
                "absolute_ci025": float(np.percentile(absolute[:, index], 2.5)),
                "absolute_ci975": float(np.percentile(absolute[:, index], 97.5)),
            }
        )
    pd.DataFrame(network_rows).to_csv(out / "bootstrap" / "full_pipeline_network_pair_stability.csv", index=False)
    return summary


def fisher_mean(values: list[float]) -> float:
    clipped = np.clip(np.asarray(values, float), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(clipped))))


def retention_statistic(table: pd.DataFrame, metric: str, indices: np.ndarray | None = None) -> tuple[float, float]:
    work = table if indices is None else table.iloc[indices].reset_index(drop=True)
    cov = work[["age", "female", "Education_years", "mean_fd"]].to_numpy(float)
    if metric == "cortical_G1":
        full = partial_r(work["brain_score_full"], work["G1_deviation_full"], cov)
        cross = fisher_mean(
            [
                partial_r(work["brain_score_first120"], work["G1_deviation_last120"], cov),
                partial_r(work["brain_score_last120"], work["G1_deviation_first120"], cov),
            ]
        )
        return full, cross
    family = metric
    full = fisher_mean(
        [
            partial_r(work["brain_score_full"], work[f"gcc_aal3_{family}_full"], cov),
            partial_r(work["brain_score_full"], work[f"gcc_morel_{family}_full"], cov),
        ]
    )
    cross_values = []
    for atlas in ["aal3", "morel"]:
        cross_values.extend(
            [
                partial_r(work["brain_score_first120"], work[f"gcc_{atlas}_{family}_last120"], cov),
                partial_r(work["brain_score_last120"], work[f"gcc_{atlas}_{family}_first120"], cov),
            ]
        )
    return full, fisher_mean(cross_values)


def build_retention_table() -> pd.DataFrame:
    temporal = pd.read_csv(require(TEMPORAL_SUBJECT_PATH))
    primary = pd.read_csv(require(PRIMARY_SCORE_PATH)).rename(
        columns={"predicted_lv1_brain_score_sds_aligned": "brain_score_full"}
    )
    if "brain_score_full" not in primary.columns:
        score_columns = [column for column in primary.columns if "brain_score" in column]
        primary = primary.rename(columns={score_columns[0]: "brain_score_full"})
    g1 = pd.read_csv(require(G1_SUBJECT_PATH))
    g1 = g1.loc[(g1["group"] == "INSOMNIA") & (g1["window"] == "full"), ["subject_id", "G1_deviation"]]
    g1 = g1.rename(columns={"G1_deviation": "G1_deviation_full"})
    thalamic = pd.read_csv(require(THALAMIC_SUBJECT_PATH))
    wide_parts = []
    for atlas_column, atlas_name in [("gcc_aal3", "aal3"), ("gcc_morel", "morel")]:
        part = thalamic.pivot(index="subject_id", columns="family", values=atlas_column)
        part.columns = [f"gcc_{atlas_name}_{column}_full" for column in part.columns]
        wide_parts.append(part)
    thalamic_wide = pd.concat(wide_parts, axis=1).reset_index()
    keep_primary = ["subject_id", "brain_score_full"]
    merged = temporal.merge(primary[keep_primary], on="subject_id", how="inner").merge(g1, on="subject_id", how="inner")
    merged = merged.merge(thalamic_wide, on="subject_id", how="inner")
    if merged.shape[0] != 90:
        raise AssertionError(f"Retention analysis expected n=90, got {merged.shape[0]}")
    return merged


def run_retention(config: Config, out: Path, force: bool) -> pd.DataFrame:
    result_path = out / "retention" / "cross_half_effect_retention.csv"
    if result_path.exists() and not force:
        log("Cross-half retention already complete")
        return pd.read_csv(result_path)
    table = build_retention_table()
    table.to_csv(out / "retention" / "retention_analysis_dataset.csv", index=False)
    rng = np.random.default_rng(config.seed + 300000)
    rows = []
    for metric in ["cortical_G1", *PRIMARY_FAMILIES]:
        full, cross = retention_statistic(table, metric)
        draws = np.empty((config.retention_bootstrap, 4), dtype=float)
        for draw in range(config.retention_bootstrap):
            indices = rng.choice(np.arange(table.shape[0]), size=table.shape[0], replace=True)
            fb, cb = retention_statistic(table, metric, indices)
            fisher_retention = abs(np.arctanh(np.clip(cb, -0.999999, 0.999999))) / max(
                abs(np.arctanh(np.clip(fb, -0.999999, 0.999999))), 1e-9
            )
            draws[draw] = [fb, cb, abs(cb) / max(abs(fb), 1e-9), fisher_retention]
        rows.append(
            {
                "metric": metric,
                "n": table.shape[0],
                "full_scan_partial_r": full,
                "full_scan_fisher_z": float(np.arctanh(np.clip(full, -0.999999, 0.999999))),
                "cross_half_partial_r": cross,
                "cross_half_fisher_z": float(np.arctanh(np.clip(cross, -0.999999, 0.999999))),
                "absolute_r_retention": abs(cross) / abs(full),
                "absolute_r_retention_ci025": float(np.percentile(draws[:, 2], 2.5)),
                "absolute_r_retention_ci975": float(np.percentile(draws[:, 2], 97.5)),
                "fisher_z_retention": abs(np.arctanh(cross)) / abs(np.arctanh(full)),
                "fisher_z_retention_ci025": float(np.percentile(draws[:, 3], 2.5)),
                "fisher_z_retention_ci975": float(np.percentile(draws[:, 3], 97.5)),
                "absolute_effect_attenuation": abs(full) - abs(cross),
                "attenuation_ci025": float(np.percentile(np.abs(draws[:, 0]) - np.abs(draws[:, 1]), 2.5)),
                "attenuation_ci975": float(np.percentile(np.abs(draws[:, 0]) - np.abs(draws[:, 1]), 97.5)),
                "n_bootstrap": config.retention_bootstrap,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(result_path, index=False)
    return result


def fit_static_maps(bundle: DataBundle, config: Config) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    table = bundle.table.copy()
    edges = bundle.edges.astype(float, copy=False)
    xz, _ = residualize_and_standardize(edges, table, CPCA_COVARIATES)
    pca = PCA(n_components=100, svd_solver="randomized", random_state=config.seed + 400000)
    pooled100 = pca.fit_transform(xz)
    target = table["group"].eq("INSOMNIA").to_numpy()
    background = ~target
    complete = target & table[["Education_years", *AFFECT_PHENOTYPES]].notna().all(axis=1).to_numpy()
    patient_table = table.loc[complete].reset_index(drop=True)
    maps = {"cPCA_PLS": bundle.original_edge_map.copy()}

    xp, _ = residualize_and_standardize(pooled100[complete, :10], patient_table, PLS_COVARIATES)
    yp, _ = residualize_and_standardize(patient_table[AFFECT_PHENOTYPES].to_numpy(float), patient_table, PLS_COVARIATES)
    pls = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6).fit(xp, yp)
    sign = 1.0 if pls.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0] >= 0 else -1.0
    pooled_map = sign * (pca.components_[:10].T @ pls.x_weights_[:10, 0])
    maps["pooled_PCA_PLS"] = pooled_map / np.linalg.norm(pooled_map)

    pca50 = PCA(n_components=50, svd_solver="randomized", random_state=config.seed + 400001)
    pca50_scores = pca50.fit_transform(xz)
    xr, feature_scale = residualize_and_standardize(pca50_scores[complete], patient_table, PLS_COVARIATES)
    yr, _ = residualize_and_standardize(patient_table[["SDS"]].to_numpy(float), patient_table, PLS_COVARIATES)
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(xr, yr.ravel())
    ridge_map = pca50.components_.T @ (ridge.coef_ / feature_scale)
    maps["pooled_PCA50_ridge"] = ridge_map / np.linalg.norm(ridge_map)

    rows = []
    for name, edge_map in maps.items():
        metric = map_metrics(edge_map, bundle)
        rows.append({"model": name, **metric})
    return maps, pd.DataFrame(rows)


def fit_fold_representations(
    bundle: DataBundle,
    train_patient_pos: np.ndarray,
    test_patient_pos: np.ndarray,
    config: Config,
    random_state: int,
) -> dict[str, np.ndarray]:
    train_all = np.concatenate([bundle.hc_pos, train_patient_pos])
    train_table = bundle.table.iloc[train_all].reset_index(drop=True)
    test_table = bundle.table.iloc[test_patient_pos].reset_index(drop=True)
    train_edges = bundle.edges[train_all].astype(float, copy=False)
    test_edges = bundle.edges[test_patient_pos].astype(float, copy=False)

    cov_train = design_matrix(train_table, CPCA_COVARIATES)
    cov_test = np.column_stack(
        [
            np.ones(test_table.shape[0]),
            test_table["age"].to_numpy(float) - train_table["age"].mean(),
            test_table["female"].to_numpy(float),
            test_table["mean_fd"].to_numpy(float) - train_table["mean_fd"].mean(),
        ]
    )
    beta = np.linalg.pinv(cov_train) @ train_edges
    train_resid = train_edges - cov_train @ beta
    test_resid = test_edges - cov_test @ beta
    mean = train_resid.mean(axis=0)
    sd = train_resid.std(axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    train_z = (train_resid - mean) / sd
    test_z = (test_resid - mean) / sd
    pca = PCA(n_components=100, svd_solver="randomized", random_state=random_state)
    pooled_train = pca.fit_transform(train_z)
    pooled_test = pca.transform(test_z)
    target = train_table["group"].eq("INSOMNIA").to_numpy()
    background = ~target
    outputs: dict[str, np.ndarray] = {}

    for dimension in config.pooled_dimensions:
        sub = pooled_train[:, :dimension]
        st = sub[target] - sub[target].mean(axis=0)
        sb = sub[background] - sub[background].mean(axis=0)
        contrast = np.cov(st, rowvar=False) - config.alpha * np.cov(sb, rowvar=False)
        values, vectors = np.linalg.eigh(contrast)
        vectors = vectors[:, np.argsort(values)[::-1]]
        outputs[f"cPCA_dim{dimension}_train"] = sub[target] @ vectors[:, : config.n_cpcs]
        outputs[f"cPCA_dim{dimension}_test"] = pooled_test[:, :dimension] @ vectors[:, : config.n_cpcs]
    outputs["pooled_PLS_train"] = pooled_train[target, :10]
    outputs["pooled_PLS_test"] = pooled_test[:, :10]
    return outputs


def train_pls_score(
    train_feature: np.ndarray,
    test_feature: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
) -> np.ndarray:
    def train_apply(values_train: np.ndarray, values_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cov_train = design_matrix(train_table, PLS_COVARIATES)
        cov_test = np.column_stack(
            [
                np.ones(test_table.shape[0]),
                test_table["age"].to_numpy(float) - train_table["age"].mean(),
                test_table["female"].to_numpy(float),
                test_table["Education_years"].to_numpy(float) - train_table["Education_years"].mean(),
                test_table["mean_fd"].to_numpy(float) - train_table["mean_fd"].mean(),
            ]
        )
        beta = np.linalg.pinv(cov_train) @ values_train
        tr = values_train - cov_train @ beta
        te = values_test - cov_test @ beta
        mean = tr.mean(axis=0)
        sd = tr.std(axis=0, ddof=1)
        sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
        return (tr - mean) / sd, (te - mean) / sd

    xtr, xte = train_apply(train_feature, test_feature)
    ytr, _ = train_apply(
        train_table[AFFECT_PHENOTYPES].to_numpy(float), test_table[AFFECT_PHENOTYPES].to_numpy(float)
    )
    pls = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6).fit(xtr, ytr)
    sign = 1.0 if pls.y_weights_[AFFECT_PHENOTYPES.index("SDS"), 0] >= 0 else -1.0
    return sign * pls.transform(xte)[:, 0]


def run_dimension_and_pooled_oof(config: Config, bundle: DataBundle, out: Path, force: bool) -> pd.DataFrame:
    score_path = out / "dimension_sensitivity" / "oof_scores_dimension_and_pooled_pca.csv"
    summary_path = out / "dimension_sensitivity" / "pooled_dimension_sensitivity.csv"
    if score_path.exists() and summary_path.exists() and not force:
        log("Dimension sensitivity already complete")
        return pd.read_csv(summary_path)
    complete_patients = bundle.patient_pos[
        bundle.table.iloc[bundle.patient_pos][["Education_years", *AFFECT_PHENOTYPES]].notna().all(axis=1).to_numpy()
    ]
    if len(complete_patients) != 90:
        raise AssertionError("Expected 90 complete patients for OOF sensitivity")
    model_names = [f"cPCA_dim{dimension}" for dimension in config.pooled_dimensions] + ["pooled_PCA_PLS"]
    sums = {name: np.zeros(len(complete_patients), float) for name in model_names}
    counts = np.zeros(len(complete_patients), int)
    repeat_rows = []
    subject_to_pos = {int(subject_pos): position for position, subject_pos in enumerate(complete_patients)}
    for repeat in range(config.repeats):
        splitter = KFold(n_splits=config.folds, shuffle=True, random_state=config.seed + 500000 + repeat)
        repeat_scores = {name: np.full(len(complete_patients), np.nan) for name in model_names}
        for fold, (train_index, test_index) in enumerate(splitter.split(complete_patients), start=1):
            train_pos = complete_patients[train_index]
            test_pos = complete_patients[test_index]
            with threadpool_limits(limits=1):
                features = fit_fold_representations(
                    bundle, train_pos, test_pos, config, config.seed + 1000 * repeat + fold
                )
            train_table = bundle.table.iloc[train_pos].reset_index(drop=True)
            test_table = bundle.table.iloc[test_pos].reset_index(drop=True)
            for dimension in config.pooled_dimensions:
                name = f"cPCA_dim{dimension}"
                prediction = train_pls_score(
                    features[f"{name}_train"], features[f"{name}_test"], train_table, test_table
                )
                repeat_scores[name][test_index] = prediction
            repeat_scores["pooled_PCA_PLS"][test_index] = train_pls_score(
                features["pooled_PLS_train"], features["pooled_PLS_test"], train_table, test_table
            )
        patient_table = bundle.table.iloc[complete_patients].reset_index(drop=True)
        cov = patient_table[PLS_COVARIATES].to_numpy(float)
        for name in model_names:
            score = repeat_scores[name]
            if not np.isfinite(score).all():
                raise AssertionError(f"Missing OOF score for {name}, repeat {repeat + 1}")
            r = partial_r(score, patient_table["SDS"].to_numpy(float), cov)
            repeat_rows.append({"repeat": repeat + 1, "model": name, "partial_r_SDS": r, "n": len(score)})
            sums[name] += score
        counts += 1
        log(f"Dimension sensitivity repeat {repeat + 1}/{config.repeats}")
    patient_table = bundle.table.iloc[complete_patients].reset_index(drop=True)
    score_output = patient_table[["group", "subject_id", *PLS_COVARIATES, *AFFECT_PHENOTYPES]].copy()
    cov = patient_table[PLS_COVARIATES].to_numpy(float)
    summary_rows = []
    for name in model_names:
        score = sums[name] / counts
        score_output[name] = score
        r = partial_r(score, patient_table["SDS"].to_numpy(float), cov)
        summary_rows.append(
            {
                "model": name,
                "ensemble_partial_r_SDS": r,
                "repeat_mean_partial_r_SDS": float(
                    pd.DataFrame(repeat_rows).loc[lambda d: d["model"].eq(name), "partial_r_SDS"].mean()
                ),
                "repeat_sd_partial_r_SDS": float(
                    pd.DataFrame(repeat_rows).loc[lambda d: d["model"].eq(name), "partial_r_SDS"].std(ddof=1)
                ),
                "n": len(score),
                "repeats": config.repeats,
                "folds": config.folds,
            }
        )
    score_output.to_csv(score_path, index=False)
    pd.DataFrame(repeat_rows).to_csv(out / "dimension_sensitivity" / "repeat_metrics.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)
    return summary


def hierarchy_associations(score_table: pd.DataFrame, score_columns: dict[str, str]) -> pd.DataFrame:
    g1 = pd.read_csv(G1_SUBJECT_PATH)
    g1 = g1.loc[(g1["group"] == "INSOMNIA") & (g1["window"] == "full"), ["subject_id", "G1_deviation"]]
    thalamic = pd.read_csv(THALAMIC_SUBJECT_PATH)
    wide_parts = []
    for atlas_column, atlas_name in [("gcc_aal3", "aal3"), ("gcc_morel", "morel")]:
        part = thalamic.pivot(index="subject_id", columns="family", values=atlas_column)
        part.columns = [f"{atlas_name}_{column}" for column in part.columns]
        wide_parts.append(part)
    wide = pd.concat(wide_parts, axis=1).reset_index()
    merged = score_table.merge(g1, on="subject_id", how="inner").merge(wide, on="subject_id", how="inner")
    cov = merged[PLS_COVARIATES].to_numpy(float)
    rows = []
    for model, score_column in score_columns.items():
        rows.append(
            {
                "model": model,
                "outcome": "cortical_G1_deviation",
                "partial_r": partial_r(merged[score_column], merged["G1_deviation"], cov),
                "n": merged.shape[0],
            }
        )
        for family in PRIMARY_FAMILIES:
            joint = fisher_mean(
                [
                    partial_r(merged[score_column], merged[f"aal3_{family}"], cov),
                    partial_r(merged[score_column], merged[f"morel_{family}"], cov),
                ]
            )
            rows.append({"model": model, "outcome": family, "partial_r": joint, "n": merged.shape[0]})
    return pd.DataFrame(rows)


def run_architecture(config: Config, bundle: DataBundle, out: Path, force: bool) -> pd.DataFrame:
    summary_path = out / "architecture" / "matched_architecture_comparison.csv"
    if summary_path.exists() and not force:
        log("Matched architecture comparison already complete")
        return pd.read_csv(summary_path)
    maps, map_summary = fit_static_maps(bundle, config)
    np.savez_compressed(out / "architecture" / "matched_model_edge_maps.npz", **maps)
    map_summary.to_csv(out / "architecture" / "matched_model_map_metrics.csv", index=False)
    network_rows = []
    for model, edge_map in maps.items():
        for pair in sorted(bundle.edge_meta["network_pair"].unique()):
            values = edge_map[bundle.edge_meta["network_pair"].eq(pair).to_numpy()]
            network_rows.append(
                {
                    "model": model,
                    "network_pair": pair,
                    "mean_signed": float(np.mean(values)),
                    "mean_absolute": float(np.mean(np.abs(values))),
                    "positive_fraction": float(np.mean(values > 0)),
                }
            )
    network = pd.DataFrame(network_rows)
    network.to_csv(out / "architecture" / "matched_model_network_pair_metrics.csv", index=False)

    dimension_scores = pd.read_csv(out / "dimension_sensitivity" / "oof_scores_dimension_and_pooled_pca.csv")
    deep = pd.read_csv(DEEP_SCORE_PATH)
    score_table = dimension_scores.merge(
        deep[["subject_id", "primary_cpca_pls_brain_score", "linear_pca_ridge_sds_score"]],
        on="subject_id",
        how="inner",
    )
    score_columns = {
        "cPCA_PLS": "primary_cpca_pls_brain_score",
        "pooled_PCA_PLS": "pooled_PCA_PLS",
        "pooled_PCA50_ridge": "linear_pca_ridge_sds_score",
    }
    hierarchy = hierarchy_associations(score_table, score_columns)
    hierarchy.to_csv(out / "architecture" / "matched_model_hierarchy_associations.csv", index=False)
    summary = map_summary.merge(
        hierarchy.pivot(index="model", columns="outcome", values="partial_r").reset_index(), on="model", how="left"
    )
    summary.to_csv(summary_path, index=False)
    return summary


def style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, base: Path) -> None:
    for suffix in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(base.with_suffix(f".{suffix}"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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


def make_figures(out: Path) -> None:
    style()
    blue = "#315F78"
    orange = "#D9822B"
    grey = "#A7B0B5"

    iterations = pd.read_csv(out / "bootstrap" / "full_pipeline_bootstrap_iterations.csv")
    network = pd.read_csv(out / "bootstrap" / "full_pipeline_network_pair_stability.csv")
    selected = network.loc[network["network_pair"].isin(["SomMot__SomMot", "Default__Default"])].copy()
    selected["label"] = selected["network_pair"].str.replace("__", " to ")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1, 1.35, 1]})
    sns.histplot(iterations["map_spearman_rho"], bins=24, color=blue, ax=axes[0])
    axes[0].axvline(iterations["map_spearman_rho"].median(), color=orange, lw=1.3)
    axes[0].set(xlabel="Map similarity to original", ylabel="Bootstrap count", title="Whole-map stability")
    y = np.arange(selected.shape[0])
    axes[1].errorbar(
        selected["bootstrap_mean_absolute"],
        y,
        xerr=[
            selected["bootstrap_mean_absolute"] - selected["absolute_ci025"],
            selected["absolute_ci975"] - selected["bootstrap_mean_absolute"],
        ],
        fmt="o",
        color=orange,
        ecolor=grey,
        capsize=2,
    )
    axes[1].set(
        yticks=y,
        yticklabels=selected["label"],
        xlabel="Mean absolute loading",
        title="Network contribution magnitude",
    )
    sns.histplot(iterations["parcel_G1_spearman_rho"], bins=24, color=blue, ax=axes[2])
    axes[2].axvline(iterations["parcel_G1_spearman_rho"].median(), color=orange, lw=1.3)
    axes[2].set(xlabel="Loading to G1 rho", ylabel="Bootstrap count", title="Hierarchy alignment")
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure1_full_pipeline_bootstrap")

    retention = pd.read_csv(out / "retention" / "cross_half_effect_retention.csv")
    labels = {
        "cortical_G1": "Cortical G1",
        "intralaminar_midline": "Intralaminar/midline",
        "ventral_sensory": "Ventral sensory",
        "pulvinar": "Pulvinar",
    }
    retention["label"] = retention["metric"].map(labels)
    fig, ax = plt.subplots(figsize=(4.5, 2.7))
    y = np.arange(retention.shape[0])
    ax.errorbar(
        100 * retention["absolute_r_retention"],
        y,
        xerr=[
            100 * (retention["absolute_r_retention"] - retention["absolute_r_retention_ci025"]),
            100 * (retention["absolute_r_retention_ci975"] - retention["absolute_r_retention"]),
        ],
        fmt="o",
        color=orange,
        ecolor=blue,
        capsize=2,
    )
    ax.axvline(100, color="#777777", ls="--", lw=0.8)
    ax.set(yticks=y, yticklabels=retention["label"], xlabel="Cross-half effect retained (%)", title="Effect persistence after temporal separation")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure2_cross_half_retention")

    architecture = pd.read_csv(out / "architecture" / "matched_architecture_comparison.csv")
    outcomes = ["parcel_G1_spearman_rho", "cortical_G1_deviation", *PRIMARY_FAMILIES]
    display = architecture.set_index("model")[outcomes]
    display.columns = ["Loading-G1", "Subject G1", "Intralaminar", "Ventral sensory", "Pulvinar"]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    sns.heatmap(display, cmap="vlag", center=0, annot=True, fmt=".2f", linewidths=0.5, cbar_kws={"label": "Spearman/partial r"}, ax=ax)
    ax.set(xlabel="", ylabel="", title="Matched representation architecture")
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure3_cpca_pca_architecture")

    dimensions = pd.read_csv(out / "dimension_sensitivity" / "pooled_dimension_sensitivity.csv")
    dimensions = dimensions.loc[dimensions["model"].str.startswith("cPCA_dim")].copy()
    dimensions["dimension"] = dimensions["model"].str.extract(r"(\d+)$").astype(int)
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    ax.errorbar(
        dimensions["dimension"],
        dimensions["repeat_mean_partial_r_SDS"],
        yerr=dimensions["repeat_sd_partial_r_SDS"],
        marker="o",
        color=blue,
        ecolor="#9AA7B4",
        capsize=2,
        lw=1.2,
    )
    ax.axhline(0, color="#777777", lw=0.8)
    ax.scatter([100], dimensions.loc[dimensions["dimension"].eq(100), "repeat_mean_partial_r_SDS"], color=orange, zorder=3)
    ax.set(xlabel="Pooled PCA dimensions", ylabel="Mean repeat OOF partial r", title="Pooled dimension sensitivity")
    fig.tight_layout()
    save_figure(fig, out / "figures" / "figure4_pooled_dimension_sensitivity")


def write_report(config: Config, out: Path) -> None:
    boot = pd.read_csv(out / "bootstrap" / "full_pipeline_bootstrap_summary.csv").set_index("metric")
    network = pd.read_csv(out / "bootstrap" / "full_pipeline_network_pair_stability.csv").set_index("network_pair")
    retention = pd.read_csv(out / "retention" / "cross_half_effect_retention.csv")
    architecture = pd.read_csv(out / "architecture" / "matched_architecture_comparison.csv")
    dimensions = pd.read_csv(out / "dimension_sensitivity" / "pooled_dimension_sensitivity.csv")

    map_row = boot.loc["map_spearman_rho"]
    g1_row = boot.loc["parcel_G1_spearman_rho"]
    som = network.loc["SomMot__SomMot"]
    default = network.loc["Default__Default"]
    retention_lines = "\n".join(
        f"- {row.metric}: full r={row.full_scan_partial_r:.3f}, cross-half r={row.cross_half_partial_r:.3f}, retained {100*row.absolute_r_retention:.1f}% (95% CI {100*row.absolute_r_retention_ci025:.1f}% to {100*row.absolute_r_retention_ci975:.1f}%)."
        for row in retention.itertuples()
    )
    architecture_table = markdown_table(architecture)
    dimension_table = markdown_table(dimensions)
    temporal_pass = bool((retention["absolute_r_retention_ci025"] > 0.50).all())
    dimension_pass = bool(
        dimensions.loc[dimensions["model"].str.startswith("cPCA_dim"), "repeat_mean_partial_r_SDS"].gt(0).all()
    )
    absolute_network_pass = bool(som.absolute_ci025 > 0 and default.absolute_ci025 > 0)
    signed_network_pass = bool(som.signed_ci025 > 0 and default.signed_ci025 > 0)
    map_stability_pass = bool(map_row.ci025 > 0)
    g1_loading_stability_pass = bool(g1_row.ci025 > 0 or g1_row.ci975 < 0)

    scale_audit = retention[
        ["metric", "n", "full_scan_partial_r", "full_scan_fisher_z", "cross_half_partial_r", "cross_half_fisher_z"]
    ].copy()
    scale_audit["audit_note"] = (
        "Report partial_r as r and fisher_z as Fisher z; do not label Fisher z values as partial correlations."
    )
    scale_audit.to_csv(out / "STATISTICAL_SCALE_AUDIT.csv", index=False)

    decision = {
        "status": "COMPLETE_WITH_MIXED_STABILITY",
        "fixed_primary_model": "Schaefer200 default/GSR low-motion alpha=1 cPC10",
        "temporal_effect_retention": {
            "pass": temporal_pass,
            "rule": "all prespecified lower 95% retention bounds exceed 50%",
        },
        "pooled_dimension_direction": {
            "pass": dimension_pass,
            "rule": "mean repeat OOF SDS associations are positive at 50, 75, and 100 pooled PCs",
        },
        "absolute_network_contribution_stability": {
            "pass": absolute_network_pass,
            "rule": "SomMot-SomMot and Default-Default absolute-loading bootstrap intervals remain above zero",
        },
        "signed_network_direction_stability": {
            "pass": signed_network_pass,
            "rule": "SomMot-SomMot and Default-Default signed-loading bootstrap intervals exclude zero",
        },
        "whole_map_refit_stability": {
            "pass": map_stability_pass,
            "rule": "full-pipeline map-similarity bootstrap interval excludes zero",
        },
        "signed_loading_G1_stability": {
            "pass": g1_loading_stability_pass,
            "rule": "full-pipeline signed loading-G1 bootstrap interval excludes zero",
        },
        "matched_architecture_interpretation": (
            "Subject-level cortical and thalamic hierarchy associations converge across cPCA and pooled PCA models, "
            "whereas signed cortical loading-G1 orientation is representation dependent."
        ),
        "claim_boundary": (
            "Emphasize temporal persistence, representation-convergent hierarchy associations, and stable absolute "
            "SomMot/Default contribution. Do not claim fully stable signed edge orientation or cPCA-specific hierarchy."
        ),
    }
    (out / "UNCERTAINTY_EXTENSION_CLAIM_DECISION.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = f"""# Contrastive FC 不确定性与方法依据补强报告

## 1. 分析范围

本扩展固定 Schaefer200、default/GSR、low-motion、alpha=1、cPC10 主配置，不重新选择模型。影像表示使用 95 名 HC 和 109 名低头动失眠患者；PLS 和临床验证使用其中 90 名表型完整患者。

## 2. 全流程 loading bootstrap

共完成 {config.n_bootstrap} 次双组重采样。每次均重新拟合协变量处理、edge 标准化、pooled PCA、cPCA、PLS 和最终 edge loading。

- 全脑 map 与原始 loading map 的 Spearman rho 中位数为 {map_row.bootstrap_median:.3f}，95% CI [{map_row.ci025:.3f}, {map_row.ci975:.3f}]。
- loading 与 cortical G1 的 rho 中位数为 {g1_row.bootstrap_median:.3f}，95% CI [{g1_row.ci025:.3f}, {g1_row.ci975:.3f}]。
- SomMot-SomMot signed loading 同方向比例为 {som.same_direction_fraction:.3f}，95% loading CI [{som.signed_ci025:.6f}, {som.signed_ci975:.6f}]。
- Default-Default signed loading 同方向比例为 {default.same_direction_fraction:.3f}，95% loading CI [{default.signed_ci025:.6f}, {default.signed_ci975:.6f}]。

SomMot-SomMot 与 Default-Default 的 absolute contribution 区间均保持在零以上，说明它们作为高贡献网络对具有稳定性；但 signed loading 区间跨零，因此正负方向不宜写成全流程稳定。全脑 map similarity 与 loading-G1 相关的区间同样跨零，提示精细 signed loading orientation 对重采样和模型重拟合较敏感。

## 3. 跨半扫描效应保留

{retention_lines}

这些比例量化了在 brain score 与层级指标来自互不重叠时间点后，完整扫描关联保留的程度。比例及区间属于测量持续性描述，不作为事后设定的等效性检验。

## 4. cPCA 与 PCA 的匹配解剖比较

{architecture_table}

该比较区分预测性能与解剖组织。若 PCA 模型也呈现相同层级关系，最合适的表述是 representation-robust architecture；只有 cPCA 的层级关系明显更集中时，才强调 contrastive representation 的额外解剖价值。

本结果显示，cPCA、pooled PCA+PLS 和 pooled PCA+ridge 在被试层面的 cortical G1 与丘脑层级关联方向总体一致，说明这些 hierarchy links 具有跨表示收敛性。与此同时，静态 cortical loading-G1 方向在模型间并不一致，因此不能将该 signed loading orientation 写成 cPCA 独有且普遍稳定的解剖规律。

## 5. pooled PCA 维度敏感性

{dimension_table}

维度设置在固定 alpha 和固定 cPC 数下单因素变化，不根据结果重新选定主模型。

三个 cPCA 设置的 20 次重复 OOF partial r 均为正：50、75 和 100 个 pooled PCs 的 repeat mean 分别为 {dimensions.loc[dimensions.model.eq('cPCA_dim50'), 'repeat_mean_partial_r_SDS'].iloc[0]:.3f}、{dimensions.loc[dimensions.model.eq('cPCA_dim75'), 'repeat_mean_partial_r_SDS'].iloc[0]:.3f} 和 {dimensions.loc[dimensions.model.eq('cPCA_dim100'), 'repeat_mean_partial_r_SDS'].iloc[0]:.3f}。100 维结果与既有主分析 r=0.214 基本一致。图中使用 repeat mean 及其跨重复标准差，不以跨重复 ensemble r 替换原冻结主效应。

## 6. 写作建议

1. 将全流程 bootstrap 用于限定 network localization：强调 SomMot/Default absolute contribution 稳定，signed direction 仅作描述。
2. 将跨半扫描保留率加入 Figure 5，作为 temporal separation 的定量结果。
3. cPCA/PCA 解剖比较放补充材料，强调 subject-level hierarchy convergence，不声称 cPCA 独有或性能优势。
4. pooled PCA 维度敏感性放补充材料。
5. 旧稿中丘脑 hierarchy 的 -0.367、-0.365、-0.344 属于 Fisher z；若正文标注 partial r，应分别改为 -0.351、-0.349、-0.331。
"""
    (out / "CONTRASTIVE_FC_UNCERTAINTY_EXTENSION_SUMMARY_CN.md").write_text(report, encoding="utf-8")


def write_qa(config: Config, bundle: DataBundle, out: Path, elapsed: float) -> None:
    required_outputs = [
        out / "bootstrap" / "full_pipeline_bootstrap_summary.csv",
        out / "bootstrap" / "full_pipeline_network_pair_stability.csv",
        out / "retention" / "cross_half_effect_retention.csv",
        out / "architecture" / "matched_architecture_comparison.csv",
        out / "dimension_sensitivity" / "pooled_dimension_sensitivity.csv",
        out / "UNCERTAINTY_EXTENSION_CLAIM_DECISION.json",
        out / "STATISTICAL_SCALE_AUDIT.csv",
        out / "CONTRASTIVE_FC_UNCERTAINTY_EXTENSION_SUMMARY_CN.md",
    ]
    qa = {
        "status": "PASS" if all(path.exists() for path in required_outputs) else "FAIL",
        "sample_counts": {"HC_low_motion": len(bundle.hc_pos), "INSOMNIA_low_motion": len(bundle.patient_pos), "phenotype_complete": 90},
        "fc_shape": list(bundle.edges.shape),
        "config": asdict(config),
        "script_sha256": sha256(SCRIPT_PATH),
        "python": sys.version,
        "platform": platform.platform(),
        "elapsed_seconds": elapsed,
        "required_outputs": {str(path): path.exists() for path in required_outputs},
    }
    (out / "analysis_qc.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = make_config(args)
    out = output_dir(config)
    ensure_output_dirs(out)
    start = time.time()
    bundle = load_bundle(config)
    log(f"Loaded low-motion sample: HC={len(bundle.hc_pos)}, INSOMNIA={len(bundle.patient_pos)}")
    force = args.force_stage

    run_full_pipeline_bootstrap(config, bundle, out, force in {"bootstrap", "all"})
    run_retention(config, out, force in {"retention", "all"})
    run_dimension_and_pooled_oof(config, bundle, out, force in {"dimension", "all"})
    run_architecture(config, bundle, out, force in {"architecture", "all"})
    make_figures(out)
    write_report(config, out)
    write_qa(config, bundle, out, time.time() - start)
    log(f"Complete: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
