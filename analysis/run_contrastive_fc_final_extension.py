#!/usr/bin/env python
"""Final strengthening analyses for the insomnia Contrastive FC manuscript.

This workflow is intentionally independent of existing result folders. It adds:

1. Formal clinical-specificity contrasts and matched outcome prediction.
2. Equal-weight multiverse consensus scores.
3. Selection-aware nested validation across 12 low-motion specifications.
4. Scan-length and split-half reliability for the fixed primary model.
5. A gated generalized contrastive PCA sensitivity analysis.

All supervised transformations are fit without outer-test patients. Expensive
outcome-independent representations and permutation chunks are cached so the
production run can resume after interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_contrastive_fc_final_hardening as hard
import run_cv_affect_validation as cv


DEFAULT_ROOT = _private_root()
DEFAULT_OUTPUT = "contrastive_fc_final_extension"

PRIMARY_ATLAS = "schaefer200"
PRIMARY_STRATEGY = "default_gsr"
PRIMARY_ANALYSIS = "low_motion"
PRIMARY_N_CPCS = 10
PRIMARY_CONFIG = "schaefer200__default_gsr__low_motion__cpc10"

ATLASES = ("schaefer100", "schaefer200", "schaefer400")
STRATEGIES = ("default_gsr", "no_gsr")
N_CPCS_VALUES = (5, 10)
BASE_COVARIATES = ("age", "female", "Education_years", "mean_fd")
AFFECT_ENDPOINTS = ("SAS", "SDS", "HAMA")
CLINICAL_ENDPOINTS = (
    "SDS",
    "SAS",
    "HAMA",
    "ISI",
    "PSQI",
    "sleep efficiency",
    "total sleep time",
)
SLEEP_ENDPOINTS = ("ISI", "PSQI", "sleep efficiency", "total sleep time")
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)

DEFAULT_REPEATS = 20
DEFAULT_SPLITS = 5
DEFAULT_INNER_SPLITS = 5
DEFAULT_PERMUTATIONS = 1000
DEFAULT_BOOTSTRAPS = 200
DEFAULT_CHUNK_SIZE = 25
DEFAULT_RANDOM_STATE = 20260504
PERMUTATION_SEED = 20260730
BOOTSTRAP_SEED = 20260731
CACHE_VERSION = 1
NESTED_IMPLEMENTATION_VERSION = 2
EPS = 1e-12

WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("tr120_start001", 0, 120),
    ("tr120_start061", 60, 180),
    ("tr120_start121", 120, 240),
    ("tr160_start001", 0, 160),
    ("tr160_start041", 40, 200),
    ("tr160_start081", 80, 240),
    ("tr200_start001", 0, 200),
    ("tr200_start041", 40, 240),
    ("tr240_full", 0, 240),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run final Contrastive FC strengthening analyses."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "specificity",
            "consensus",
            "nested",
            "scan_length",
            "gcpca",
            "report",
        ),
        default="all",
    )
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_SPLITS)
    parser.add_argument("--n-inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--n-permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--n-bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use 2 repeats, 2 folds, 20 permutations and 20 bootstraps.",
    )
    return parser.parse_args()


@dataclass(frozen=True)
class Settings:
    n_repeats: int
    n_splits: int
    n_inner_splits: int
    n_permutations: int
    n_bootstraps: int
    chunk_size: int
    random_state: int
    smoke: bool


class RunContext:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = args.root.resolve()
        self.output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else self.root / "derivatives" / DEFAULT_OUTPUT
        )
        if args.smoke and args.output_dir is None:
            self.output_dir = (
                self.root / "derivatives" / f"{DEFAULT_OUTPUT}_smoke"
            )
        self.settings = Settings(
            n_repeats=2 if args.smoke else args.n_repeats,
            n_splits=2 if args.smoke else args.n_splits,
            n_inner_splits=2 if args.smoke else args.n_inner_splits,
            n_permutations=20 if args.smoke else args.n_permutations,
            n_bootstraps=20 if args.smoke else args.n_bootstraps,
            chunk_size=min(10, args.chunk_size) if args.smoke else args.chunk_size,
            random_state=args.random_state,
            smoke=args.smoke,
        )
        self.cache_dir = self.output_dir / "cache"
        self.chunk_dir = self.output_dir / "chunks"
        self.figure_dir = self.output_dir / "figures"
        self.source_data_dir = self.figure_dir / "source_data"
        self.log_path = self.output_dir / "run.log"
        for path in (
            self.output_dir,
            self.cache_dir,
            self.chunk_dir,
            self.figure_dir,
            self.source_data_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        for name in (
            "specificity",
            "consensus",
            "nested_selection",
            "scan_length",
            "gcpca",
        ):
            (self.output_dir / name).mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def signature(self) -> str:
        s = self.settings
        return (
            f"v{CACHE_VERSION}_r{s.n_repeats}_k{s.n_splits}"
            f"_ik{s.n_inner_splits}_p{s.n_permutations}"
            f"_rs{s.random_state}_ps{PERMUTATION_SEED}"
        )


def atomic_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_csv(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_pickle(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def bh_fdr(values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(values), dtype=float)
    result = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return result
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    result[valid] = restored
    return result


def empirical_p(null: np.ndarray, observed: float, two_sided: bool) -> float:
    values = np.asarray(null, dtype=float)
    values = values[np.isfinite(values)]
    if not np.isfinite(observed) or len(values) == 0:
        return float("nan")
    if two_sided:
        exceed = np.sum(np.abs(values) >= abs(observed) - 1e-15)
    else:
        exceed = np.sum(values >= observed - 1e-15)
    return float((exceed + 1) / (len(values) + 1))


def design_matrix(
    table: pd.DataFrame,
    covariates: Sequence[str] = BASE_COVARIATES,
    means: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    learned = {} if means is None else dict(means)
    columns = [np.ones(len(table), dtype=float)]
    for name in covariates:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(float)
        if name == "female":
            columns.append(values)
        else:
            if name not in learned:
                learned[name] = float(np.mean(values))
            columns.append(values - learned[name])
    return np.column_stack(columns), learned


def residualize_vector(
    values: np.ndarray,
    table: pd.DataFrame,
    covariates: Sequence[str] = BASE_COVARIATES,
) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    design, _ = design_matrix(table, covariates)
    return x - design @ (np.linalg.pinv(design) @ x)


def partial_corr(
    x: np.ndarray,
    y: np.ndarray,
    table: pd.DataFrame,
    covariates: Sequence[str] = BASE_COVARIATES,
) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    complete = np.isfinite(x) & np.isfinite(y)
    for name in covariates:
        complete &= np.isfinite(
            pd.to_numeric(table[name], errors="coerce").to_numpy(float)
        )
    work = table.loc[complete].reset_index(drop=True)
    xr = residualize_vector(x[complete], work, covariates)
    yr = residualize_vector(y[complete], work, covariates)
    if len(work) <= len(covariates) + 3:
        return float("nan"), float("nan"), int(len(work))
    r, p = stats.pearsonr(xr, yr)
    return float(r), float(p), int(len(work))


def zscore_train_apply(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    mean = float(np.mean(train))
    sd = float(np.std(train, ddof=1))
    if not np.isfinite(sd) or sd < EPS:
        sd = 1.0
    return (train - mean) / sd, (test - mean) / sd, mean, sd


def fit_covariate_residual_train_apply(
    train_y: np.ndarray,
    test_y: np.ndarray,
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    covariates: Sequence[str] = BASE_COVARIATES,
) -> tuple[np.ndarray, np.ndarray]:
    c_train, means = design_matrix(train_table, covariates)
    c_test, _ = design_matrix(test_table, covariates, means)
    beta = np.linalg.pinv(c_train) @ np.asarray(train_y, dtype=float)
    train_resid = np.asarray(train_y, dtype=float) - c_train @ beta
    test_resid = np.asarray(test_y, dtype=float) - c_test @ beta
    train_z, test_z, _mean, _sd = zscore_train_apply(train_resid, test_resid)
    return train_z, test_z


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def primary_cache_path(root: Path) -> Path:
    return (
        root
        / "derivatives"
        / "contrastive_fc_final_hardening"
        / "cache"
        / "fold_features__schaefer200__default_gsr__low_motion.pkl"
    )


def hardening_cache_path(
    root: Path, atlas: str, strategy: str, analysis: str
) -> Path:
    return (
        root
        / "derivatives"
        / "contrastive_fc_final_hardening"
        / "cache"
        / f"fold_features__{atlas}__{strategy}__{analysis}.pkl"
    )


def load_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        return pickle.load(handle)


def clinical_table_for_primary(root: Path, patient_table: pd.DataFrame) -> pd.DataFrame:
    path = (
        root
        / "derivatives"
        / "contrastive_fc_pls_atlas_replication"
        / PRIMARY_ATLAS
        / PRIMARY_STRATEGY
        / "analysis_subject_table.csv"
    )
    source = pd.read_csv(path)
    source = source.loc[source["group"].eq("INSOMNIA")].copy()
    keep = ["subject_id", *CLINICAL_ENDPOINTS]
    extra = source[[col for col in keep if col in source.columns]].copy()
    merged = patient_table.merge(extra, on="subject_id", how="left", suffixes=("", "_extra"))
    for endpoint in CLINICAL_ENDPOINTS:
        if endpoint not in merged and f"{endpoint}_extra" in merged:
            merged[endpoint] = merged[f"{endpoint}_extra"]
        elif f"{endpoint}_extra" in merged:
            merged[endpoint] = merged[endpoint].fillna(merged[f"{endpoint}_extra"])
        merged[endpoint] = pd.to_numeric(merged[endpoint], errors="coerce")
    return merged


def severity_matrix(table: pd.DataFrame) -> np.ndarray:
    values = table[list(CLINICAL_ENDPOINTS)].to_numpy(dtype=float).copy()
    for endpoint in ("sleep efficiency", "total sleep time"):
        values[:, CLINICAL_ENDPOINTS.index(endpoint)] *= -1.0
    return values


def input_qc(context: RunContext) -> dict[str, Any]:
    payload = load_pickle(primary_cache_path(context.root))
    table = clinical_table_for_primary(
        context.root, payload["patient_table"].reset_index(drop=True)
    )
    assertions = {
        "patient_n_is_90": len(table) == 90,
        "hc_n_is_95": int(payload["n_hc"]) == 95,
        "all_clinical_complete": bool(
            table[list(CLINICAL_ENDPOINTS)].notna().all().all()
        ),
        "covariates_complete": bool(
            table[list(BASE_COVARIATES)].notna().all().all()
        ),
    }
    ts_dir = (
        context.root
        / "derivatives"
        / "contrastive_fc_pls_atlas_replication"
        / "schaefer200"
        / "default_gsr"
        / "timeseries_schaefer200_default_gsr"
    )
    sample_ts = sorted(ts_dir.glob("*_clean_timeseries.npy"))
    shapes = set()
    for path in sample_ts:
        shapes.add(tuple(np.load(path, mmap_mode="r").shape))
    assertions["timeseries_count_is_239"] = len(sample_ts) == 239
    assertions["timeseries_shape_is_240x200"] = shapes == {(240, 200)}
    if not all(assertions.values()):
        failed = [key for key, value in assertions.items() if not value]
        raise AssertionError(f"Input QC failed: {failed}")
    return {
        "assertions": assertions,
        "patient_n": len(table),
        "hc_n": int(payload["n_hc"]),
        "timeseries_n": len(sample_ts),
        "timeseries_shapes": sorted([list(shape) for shape in shapes]),
    }


def chunk_ranges(n: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(n, start + size)) for start in range(0, n, size)]


def save_run_config(context: RunContext, qc: dict[str, Any]) -> None:
    script_path = Path(__file__).resolve()
    config_material = {
        "settings": asdict(context.settings),
        "cache_version": CACHE_VERSION,
        "nested_implementation_version": NESTED_IMPLEMENTATION_VERSION,
        "permutation_seed": PERMUTATION_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "primary_config": PRIMARY_CONFIG,
        "clinical_endpoints": list(CLINICAL_ENDPOINTS),
        "ridge_alphas": list(RIDGE_ALPHAS),
        "windows": [
            {"name": name, "start_zero_based": start, "stop_exclusive": stop}
            for name, start, stop in WINDOWS
        ],
    }
    config_sha256 = hashlib.sha256(
        json.dumps(
            config_material, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    payload = {
        "root": str(context.root),
        "output_dir": str(context.output_dir),
        "stage": context.args.stage,
        "settings": asdict(context.settings),
        "signature": context.signature(),
        "config_sha256": config_sha256,
        "cache_version": CACHE_VERSION,
        "nested_implementation_version": NESTED_IMPLEMENTATION_VERSION,
        "permutation_seed": PERMUTATION_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "primary_config": PRIMARY_CONFIG,
        "clinical_endpoints": list(CLINICAL_ENDPOINTS),
        "ridge_alphas": list(RIDGE_ALPHAS),
        "windows": [
            {"name": name, "start_zero_based": start, "stop_exclusive": stop}
            for name, start, stop in WINDOWS
        ],
        "input_qc": qc,
        "script_sha256": file_sha256(script_path),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scipy": package_version("scipy"),
            "scikit_learn": package_version("scikit-learn"),
            "nilearn": package_version("nilearn"),
            "generalized_contrastive_pca": package_version(
                "generalized-contrastive-pca"
            ),
        },
    }
    atomic_write_json(context.output_dir / "run_config.json", payload)


def extension_fold_cache_path(
    context: RunContext, atlas: str, strategy: str, analysis: str
) -> Path:
    return (
        context.cache_dir
        / f"fold_features__{atlas}__{strategy}__{analysis}__{context.signature()}.pkl"
    )


def build_fold_payload(
    context: RunContext, atlas: str, strategy: str, analysis: str
) -> dict[str, Any]:
    """Load production hardening cache or build a compatible smoke/custom cache."""
    production_compatible = (
        context.settings.n_repeats == DEFAULT_REPEATS
        and context.settings.n_splits == DEFAULT_SPLITS
        and context.settings.random_state == DEFAULT_RANDOM_STATE
    )
    source_path = hardening_cache_path(context.root, atlas, strategy, analysis)
    if production_compatible and source_path.exists():
        payload = load_pickle(source_path)
        expected = {
            "n_repeats": context.settings.n_repeats,
            "n_splits": context.settings.n_splits,
            "random_state": context.settings.random_state,
        }
        if all(payload["metadata"].get(key) == value for key, value in expected.items()):
            return payload

    cache_path = extension_fold_cache_path(context, atlas, strategy, analysis)
    metadata = {
        "cache_version": CACHE_VERSION,
        "atlas": atlas,
        "strategy": strategy,
        "analysis": analysis,
        "n_repeats": context.settings.n_repeats,
        "n_splits": context.settings.n_splits,
        "n_pooled_pcs": 100,
        "random_state": context.settings.random_state,
        "pls_covariates": list(BASE_COVARIATES),
    }
    if cache_path.exists() and not context.args.force:
        cached = load_pickle(cache_path)
        if cached.get("metadata") == metadata:
            return cached

    context.log(f"Building fold payload: {atlas}/{strategy}/{analysis}")
    table, edges = cv.load_dataset(context.root, atlas, strategy)
    hc_idx, patient_idx = cv.eligible_indices(table, analysis)
    patient_table = (
        table.loc[patient_idx]
        .copy()
        .sort_values("subject_id")
        .reset_index(drop=False)
        .rename(columns={"index": "source_index"})
    )
    patient_idx = patient_table["source_index"].to_numpy(dtype=int)
    patient_table = patient_table.drop(columns=["source_index"])
    folds: list[dict[str, Any]] = []
    for repeat in range(context.settings.n_repeats):
        splitter = KFold(
            n_splits=context.settings.n_splits,
            shuffle=True,
            random_state=context.settings.random_state + repeat,
        )
        for fold_number, (train_pos, test_pos) in enumerate(
            splitter.split(patient_idx), start=1
        ):
            train_idx = patient_idx[train_pos]
            test_idx = patient_idx[test_pos]
            train_cpcs, test_cpcs = cv.fit_cpca_project(
                df=table,
                edges=edges,
                hc_idx=hc_idx,
                train_patient_idx=train_idx,
                test_patient_idx=test_idx,
                n_pooled_pcs=100,
                random_state=(
                    context.settings.random_state
                    + 1000 * repeat
                    + fold_number
                ),
            )
            train_table = table.loc[train_idx].reset_index(drop=True)
            test_table = table.loc[test_idx].reset_index(drop=True)
            x_train, x_test = cv.residualize_train_apply(
                train_cpcs[:, : max(N_CPCS_VALUES)],
                test_cpcs[:, : max(N_CPCS_VALUES)],
                train_table,
                test_table,
                list(BASE_COVARIATES),
            )
            cov_train, _ = cv.covariate_matrix_apply(
                train_table, list(BASE_COVARIATES)
            )
            folds.append(
                {
                    "repeat": repeat + 1,
                    "fold": fold_number,
                    "train_pos": np.asarray(train_pos, dtype=np.int16),
                    "test_pos": np.asarray(test_pos, dtype=np.int16),
                    "x_train_z10": np.asarray(x_train, dtype=np.float32),
                    "x_test_z10": np.asarray(x_test, dtype=np.float32),
                    "cov_train": np.asarray(cov_train, dtype=np.float64),
                }
            )
    payload = {
        "metadata": metadata,
        "patient_table": patient_table,
        "n_hc": int(len(hc_idx)),
        "n_patients": int(len(patient_idx)),
        "folds": folds,
    }
    atomic_pickle(payload, cache_path)
    return payload


def make_fl_setup(
    table: pd.DataFrame, values: np.ndarray
) -> dict[str, np.ndarray]:
    design, _ = design_matrix(table)
    beta = np.linalg.pinv(design) @ values
    fitted = design @ beta
    return {"fitted": fitted, "residual": values - fitted}


def fl_permuted_batch(
    setup: dict[str, np.ndarray], permutation_ids: np.ndarray
) -> np.ndarray:
    residual = setup["residual"]
    fitted = setup["fitted"]
    result = np.empty(
        (len(permutation_ids), residual.shape[0], residual.shape[1]), dtype=float
    )
    for row, permutation_id in enumerate(permutation_ids):
        rng = np.random.default_rng(
            PERMUTATION_SEED + 1_000_003 * int(permutation_id)
        )
        donor = rng.permutation(residual.shape[0])
        result[row] = fitted + residual[donor]
    return result


def vector_partial_r(
    score_batch: np.ndarray,
    y_batch: np.ndarray,
    table: pd.DataFrame,
) -> np.ndarray:
    """Partial correlations for aligned batches of score and outcome vectors."""
    scores = np.asarray(score_batch, dtype=float)
    outcomes = np.asarray(y_batch, dtype=float)
    design, _ = design_matrix(table)
    maker = np.eye(len(table)) - design @ np.linalg.pinv(design)
    sr = np.einsum("ij,pj->pi", maker, scores, optimize=True)
    yr = np.einsum("ij,pj->pi", maker, outcomes, optimize=True)
    sr -= sr.mean(axis=1, keepdims=True)
    yr -= yr.mean(axis=1, keepdims=True)
    numerator = np.sum(sr * yr, axis=1)
    denominator = np.sqrt(np.sum(sr * sr, axis=1) * np.sum(yr * yr, axis=1))
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > EPS,
    )


def clinical_contrast_statistics(
    score_batch: np.ndarray,
    clinical_batch: np.ndarray,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return endpoint correlations and planned/pairwise SDS contrasts."""
    endpoint_r = np.column_stack(
        [
            vector_partial_r(
                score_batch, clinical_batch[:, :, endpoint_index], table
            )
            for endpoint_index in range(len(CLINICAL_ENDPOINTS))
        ]
    )
    sds = endpoint_r[:, CLINICAL_ENDPOINTS.index("SDS")]
    pairwise = np.column_stack(
        [
            sds - endpoint_r[:, CLINICAL_ENDPOINTS.index(endpoint)]
            for endpoint in CLINICAL_ENDPOINTS
            if endpoint != "SDS"
        ]
    )
    affect_mean = np.mean(
        endpoint_r[
            :,
            [
                CLINICAL_ENDPOINTS.index("SAS"),
                CLINICAL_ENDPOINTS.index("HAMA"),
            ],
        ],
        axis=1,
    )
    sleep_mean = np.mean(
        endpoint_r[
            :,
            [CLINICAL_ENDPOINTS.index(endpoint) for endpoint in SLEEP_ENDPOINTS],
        ],
        axis=1,
    )
    contrasts = np.column_stack([sds - affect_mean, sds - sleep_mean, pairwise])
    return endpoint_r, contrasts


def run_specificity_contrasts(context: RunContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = context.output_dir / "specificity"
    result_path = out_dir / "clinical_specificity_contrasts.csv"
    endpoint_path = out_dir / "clinical_endpoint_correlations.csv"
    null_path = out_dir / "clinical_specificity_permutation_long.csv"
    if (
        result_path.exists()
        and endpoint_path.exists()
        and null_path.exists()
        and not context.args.force
    ):
        return pd.read_csv(result_path), pd.read_csv(endpoint_path)

    payload = build_fold_payload(
        context, PRIMARY_ATLAS, PRIMARY_STRATEGY, PRIMARY_ANALYSIS
    )
    table = clinical_table_for_primary(
        context.root, payload["patient_table"].reset_index(drop=True)
    )
    clinical = severity_matrix(table)
    actual_affect = table[list(AFFECT_ENDPOINTS)].to_numpy(float)[None, :, :]
    observed_score = hard.predict_scores_batch(
        payload, actual_affect, PRIMARY_N_CPCS
    )
    endpoint_r, contrasts = clinical_contrast_statistics(
        observed_score, clinical[None, :, :], table
    )

    setup = make_fl_setup(table, clinical)
    chunk_files: list[Path] = []
    for start, stop in chunk_ranges(
        context.settings.n_permutations, context.settings.chunk_size
    ):
        chunk_path = (
            context.chunk_dir
            / f"specificity__{context.signature()}__{start + 1:04d}-{stop:04d}.csv"
        )
        chunk_files.append(chunk_path)
        if chunk_path.exists() and not context.args.force:
            continue
        permutation_ids = np.arange(start + 1, stop + 1, dtype=int)
        permuted_clinical = fl_permuted_batch(setup, permutation_ids)
        permuted_affect = permuted_clinical[
            :,
            :,
            [CLINICAL_ENDPOINTS.index(endpoint) for endpoint in AFFECT_ENDPOINTS],
        ]
        score_batch = hard.predict_scores_batch(
            payload, permuted_affect, PRIMARY_N_CPCS
        )
        null_endpoint, null_contrasts = clinical_contrast_statistics(
            score_batch, permuted_clinical, table
        )
        rows: list[dict[str, Any]] = []
        contrast_names = [
            "SDS_vs_affect_block",
            "SDS_vs_sleep_block",
            *[
                f"SDS_vs_{endpoint}"
                for endpoint in CLINICAL_ENDPOINTS
                if endpoint != "SDS"
            ],
        ]
        for row_index, permutation_id in enumerate(permutation_ids):
            for col, endpoint in enumerate(CLINICAL_ENDPOINTS):
                rows.append(
                    {
                        "permutation": int(permutation_id),
                        "family": "endpoint_r",
                        "test": endpoint,
                        "statistic": float(null_endpoint[row_index, col]),
                    }
                )
            for col, name in enumerate(contrast_names):
                rows.append(
                    {
                        "permutation": int(permutation_id),
                        "family": "contrast",
                        "test": name,
                        "statistic": float(null_contrasts[row_index, col]),
                    }
                )
        atomic_write_csv(pd.DataFrame(rows), chunk_path)
        context.log(f"Specificity permutations {start + 1}-{stop}")

    null = pd.concat([pd.read_csv(path) for path in chunk_files], ignore_index=True)
    null = null.loc[
        null["permutation"].le(context.settings.n_permutations)
    ].copy()
    atomic_write_csv(null, null_path)

    endpoint_rows: list[dict[str, Any]] = []
    for col, endpoint in enumerate(CLINICAL_ENDPOINTS):
        observed = float(endpoint_r[0, col])
        values = null.loc[
            null["family"].eq("endpoint_r") & null["test"].eq(endpoint),
            "statistic",
        ].to_numpy(float)
        endpoint_rows.append(
            {
                "endpoint": endpoint,
                "severity_oriented": endpoint
                in ("sleep efficiency", "total sleep time"),
                "partial_r": observed,
                "permutation_p_one_sided": empirical_p(
                    values, observed, two_sided=False
                ),
                "permutation_p_two_sided": empirical_p(
                    values, observed, two_sided=True
                ),
                "n": len(table),
            }
        )
    endpoint_table = pd.DataFrame(endpoint_rows)
    endpoint_table["permutation_q_two_sided"] = bh_fdr(
        endpoint_table["permutation_p_two_sided"]
    )
    atomic_write_csv(endpoint_table, endpoint_path)

    contrast_names = [
        "SDS_vs_affect_block",
        "SDS_vs_sleep_block",
        *[
            f"SDS_vs_{endpoint}"
            for endpoint in CLINICAL_ENDPOINTS
            if endpoint != "SDS"
        ],
    ]
    contrast_rows: list[dict[str, Any]] = []
    for col, name in enumerate(contrast_names):
        observed = float(contrasts[0, col])
        values = null.loc[
            null["family"].eq("contrast") & null["test"].eq(name),
            "statistic",
        ].to_numpy(float)
        contrast_rows.append(
            {
                "contrast": name,
                "family": "planned_block" if col < 2 else "single_endpoint",
                "observed_delta_r": observed,
                "permutation_p_one_sided": empirical_p(
                    values, observed, two_sided=False
                ),
                "permutation_p_two_sided": empirical_p(
                    values, observed, two_sided=True
                ),
                "n": len(table),
            }
        )
    contrast_table = pd.DataFrame(contrast_rows)
    contrast_table["permutation_q_two_sided"] = np.nan
    for family, indices in contrast_table.groupby("family").groups.items():
        contrast_table.loc[indices, "permutation_q_two_sided"] = bh_fdr(
            contrast_table.loc[indices, "permutation_p_two_sided"]
        )
    atomic_write_csv(contrast_table, result_path)
    return contrast_table, endpoint_table


def residualize_target_batch(
    y_batch: np.ndarray,
    train_pos: np.ndarray,
    test_pos: np.ndarray,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    c_train, means = design_matrix(table.iloc[train_pos].reset_index(drop=True))
    c_test, _ = design_matrix(
        table.iloc[test_pos].reset_index(drop=True), means=means
    )
    train = y_batch[:, train_pos]
    test = y_batch[:, test_pos]
    beta = np.einsum(
        "ij,pj->pi", np.linalg.pinv(c_train), train, optimize=True
    )
    train_resid = train - np.einsum("ni,pi->pn", c_train, beta, optimize=True)
    test_resid = test - np.einsum("ni,pi->pn", c_test, beta, optimize=True)
    mean = train_resid.mean(axis=1, keepdims=True)
    sd = train_resid.std(axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < EPS)] = 1.0
    return (train_resid - mean) / sd, (test_resid - mean) / sd


def unique_sds_target_batch(
    clinical_batch: np.ndarray,
    train_pos: np.ndarray,
    test_pos: np.ndarray,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-specific SDS residual after covariates and concurrent symptoms."""
    sds_index = CLINICAL_ENDPOINTS.index("SDS")
    predictor_endpoints = ("SAS", "HAMA", "ISI", "PSQI", "sleep efficiency")
    train_table = table.iloc[train_pos].reset_index(drop=True)
    test_table = table.iloc[test_pos].reset_index(drop=True)
    base_train, means = design_matrix(train_table)
    base_test, _ = design_matrix(test_table, means=means)
    train_targets = clinical_batch[:, train_pos, sds_index]
    test_targets = clinical_batch[:, test_pos, sds_index]
    result_train = np.empty_like(train_targets)
    result_test = np.empty_like(test_targets)
    for permutation in range(clinical_batch.shape[0]):
        extra_train: list[np.ndarray] = []
        extra_test: list[np.ndarray] = []
        for endpoint in predictor_endpoints:
            endpoint_index = CLINICAL_ENDPOINTS.index(endpoint)
            tr = clinical_batch[permutation, train_pos, endpoint_index]
            te = clinical_batch[permutation, test_pos, endpoint_index]
            mean = float(np.mean(tr))
            extra_train.append(tr - mean)
            extra_test.append(te - mean)
        design_train = np.column_stack([base_train, *extra_train])
        design_test = np.column_stack([base_test, *extra_test])
        beta = np.linalg.pinv(design_train) @ train_targets[permutation]
        train_resid = train_targets[permutation] - design_train @ beta
        test_resid = test_targets[permutation] - design_test @ beta
        mean = float(np.mean(train_resid))
        sd = float(np.std(train_resid, ddof=1))
        if not np.isfinite(sd) or sd < EPS:
            sd = 1.0
        result_train[permutation] = (train_resid - mean) / sd
        result_test[permutation] = (test_resid - mean) / sd
    return result_train, result_test


def ridge_predict_batch(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train_batch: np.ndarray,
    alpha: float,
) -> np.ndarray:
    x_train = np.asarray(x_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)
    x_mean = x_train.mean(axis=0, keepdims=True)
    xc = x_train - x_mean
    xt = x_test - x_mean
    penalty = np.eye(xc.shape[1], dtype=float) * float(alpha)
    beta = np.linalg.solve(
        xc.T @ xc + penalty,
        xc.T @ y_train_batch.T,
    )
    return (xt @ beta).T


def select_ridge_alpha_batch(
    x_train: np.ndarray,
    y_train_batch: np.ndarray,
    n_splits: int,
    random_state: int,
) -> np.ndarray:
    n_draws, n_samples = y_train_batch.shape
    splitter = KFold(
        n_splits=min(n_splits, max(2, n_samples // 8)),
        shuffle=True,
        random_state=random_state,
    )
    loss = np.zeros((n_draws, len(RIDGE_ALPHAS)), dtype=float)
    for inner_train, inner_test in splitter.split(np.arange(n_samples)):
        for alpha_index, alpha in enumerate(RIDGE_ALPHAS):
            pred = ridge_predict_batch(
                x_train[inner_train],
                x_train[inner_test],
                y_train_batch[:, inner_train],
                alpha,
            )
            loss[:, alpha_index] += np.mean(
                np.abs(pred - y_train_batch[:, inner_test]), axis=1
            )
    return np.argmin(loss, axis=1)


def matched_prediction_batch(
    context: RunContext,
    payload: dict[str, Any],
    table: pd.DataFrame,
    clinical_batch: np.ndarray,
    endpoint: str,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    n_draws = clinical_batch.shape[0]
    n_subjects = len(table)
    prediction_sum = np.zeros((n_draws, n_subjects), dtype=float)
    target_sum = np.zeros((n_draws, n_subjects), dtype=float)
    test_counts = np.zeros(n_subjects, dtype=int)
    selection_rows: list[dict[str, Any]] = []
    endpoint_index = (
        CLINICAL_ENDPOINTS.index(endpoint)
        if endpoint != "unique_SDS"
        else None
    )
    for fold in payload["folds"]:
        train_pos = np.asarray(fold["train_pos"], dtype=int)
        test_pos = np.asarray(fold["test_pos"], dtype=int)
        x_train = np.asarray(fold["x_train_z10"][:, :PRIMARY_N_CPCS], dtype=float)
        x_test = np.asarray(fold["x_test_z10"][:, :PRIMARY_N_CPCS], dtype=float)
        if endpoint == "unique_SDS":
            y_train, y_test = unique_sds_target_batch(
                clinical_batch, train_pos, test_pos, table
            )
        else:
            y_train, y_test = residualize_target_batch(
                clinical_batch[:, :, int(endpoint_index)],
                train_pos,
                test_pos,
                table,
            )
        chosen = select_ridge_alpha_batch(
            x_train,
            y_train,
            context.settings.n_inner_splits,
            context.settings.random_state
            + 10_000 * int(fold["repeat"])
            + int(fold["fold"]),
        )
        fold_pred = np.empty((n_draws, len(test_pos)), dtype=float)
        for alpha_index, alpha in enumerate(RIDGE_ALPHAS):
            draw_mask = chosen == alpha_index
            if not draw_mask.any():
                continue
            fold_pred[draw_mask] = ridge_predict_batch(
                x_train,
                x_test,
                y_train[draw_mask],
                alpha,
            )
        prediction_sum[:, test_pos] += fold_pred
        target_sum[:, test_pos] += y_test
        test_counts[test_pos] += 1
        if n_draws == 1:
            selection_rows.append(
                {
                    "endpoint": endpoint,
                    "repeat": int(fold["repeat"]),
                    "fold": int(fold["fold"]),
                    "selected_alpha": float(RIDGE_ALPHAS[int(chosen[0])]),
                    "n_train": len(train_pos),
                    "n_test": len(test_pos),
                }
            )
    if np.any(test_counts != context.settings.n_repeats):
        raise AssertionError(
            f"Unexpected OOF counts for {endpoint}: {np.unique(test_counts)}"
        )
    return (
        prediction_sum / test_counts[None, :],
        target_sum / test_counts[None, :],
        pd.DataFrame(selection_rows),
    )


def prediction_metrics(
    predictions: np.ndarray,
    targets_z: np.ndarray,
    raw_endpoint: np.ndarray,
    table: pd.DataFrame,
) -> dict[str, float]:
    r, parametric_p, n = partial_corr(
        predictions, raw_endpoint, table, BASE_COVARIATES
    )
    return {
        "partial_r": r,
        "parametric_p": parametric_p,
        "cv_r2": float(r2_score(targets_z, predictions)),
        "standardized_mae": float(mean_absolute_error(targets_z, predictions)),
        "n": n,
    }


def run_outcome_specificity(
    context: RunContext,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = context.output_dir / "specificity"
    metrics_path = out_dir / "outcome_specific_prediction_metrics.csv"
    scores_path = out_dir / "outcome_specific_oof_predictions.csv"
    selection_path = out_dir / "outcome_specific_ridge_selection.csv"
    null_path = out_dir / "outcome_specific_permutation_long.csv"
    difference_path = out_dir / "outcome_specific_paired_differences.csv"
    if (
        metrics_path.exists()
        and scores_path.exists()
        and null_path.exists()
        and difference_path.exists()
        and not context.args.force
    ):
        return pd.read_csv(metrics_path), pd.read_csv(scores_path)

    payload = build_fold_payload(
        context, PRIMARY_ATLAS, PRIMARY_STRATEGY, PRIMARY_ANALYSIS
    )
    table = clinical_table_for_primary(
        context.root, payload["patient_table"].reset_index(drop=True)
    )
    clinical = severity_matrix(table)
    observed_batch = clinical[None, :, :]
    score_table = table[
        ["subject_id", *BASE_COVARIATES, *CLINICAL_ENDPOINTS]
    ].copy()
    metric_rows: list[dict[str, Any]] = []
    selection_tables: list[pd.DataFrame] = []
    observed_predictions: dict[str, np.ndarray] = {}
    observed_targets: dict[str, np.ndarray] = {}

    for endpoint in (*CLINICAL_ENDPOINTS, "unique_SDS"):
        pred, target, selected = matched_prediction_batch(
            context, payload, table, observed_batch, endpoint
        )
        observed_predictions[endpoint] = pred[0]
        observed_targets[endpoint] = target[0]
        selection_tables.append(selected)
        score_table[f"predicted_{endpoint}"] = pred[0]
        score_table[f"target_z_{endpoint}"] = target[0]
        if endpoint == "unique_SDS":
            raw_endpoint = table["SDS"].to_numpy(float)
        else:
            raw_endpoint = clinical[:, CLINICAL_ENDPOINTS.index(endpoint)]
        metrics = prediction_metrics(
            pred[0], target[0], raw_endpoint, table
        )
        metric_rows.append({"endpoint": endpoint, **metrics})
        context.log(
            f"Outcome prediction {endpoint}: r={metrics['partial_r']:.3f}, "
            f"R2={metrics['cv_r2']:.3f}"
        )

    atomic_write_csv(score_table, scores_path)
    atomic_write_csv(
        pd.concat(selection_tables, ignore_index=True), selection_path
    )

    fl_setup = make_fl_setup(table, clinical)
    chunk_files: list[Path] = []
    for start, stop in chunk_ranges(
        context.settings.n_permutations, context.settings.chunk_size
    ):
        chunk_path = (
            context.chunk_dir
            / f"outcome_specific__{context.signature()}__"
            f"{start + 1:04d}-{stop:04d}.csv"
        )
        chunk_files.append(chunk_path)
        if chunk_path.exists() and not context.args.force:
            continue
        permutation_ids = np.arange(start + 1, stop + 1, dtype=int)
        permuted = fl_permuted_batch(fl_setup, permutation_ids)
        rows: list[dict[str, Any]] = []
        for endpoint in (*CLINICAL_ENDPOINTS, "unique_SDS"):
            pred, target, _selected = matched_prediction_batch(
                context, payload, table, permuted, endpoint
            )
            raw_index = (
                CLINICAL_ENDPOINTS.index("SDS")
                if endpoint == "unique_SDS"
                else CLINICAL_ENDPOINTS.index(endpoint)
            )
            r_values = vector_partial_r(
                pred, permuted[:, :, raw_index], table
            )
            r2_values = np.asarray(
                [
                    r2_score(target[row], pred[row])
                    for row in range(len(permutation_ids))
                ],
                dtype=float,
            )
            for row, permutation_id in enumerate(permutation_ids):
                rows.append(
                    {
                        "permutation": int(permutation_id),
                        "endpoint": endpoint,
                        "partial_r": float(r_values[row]),
                        "cv_r2": float(r2_values[row]),
                    }
                )
        atomic_write_csv(pd.DataFrame(rows), chunk_path)
        context.log(f"Outcome-specific permutations {start + 1}-{stop}")

    null = pd.concat([pd.read_csv(path) for path in chunk_files], ignore_index=True)
    null = null.loc[
        null["permutation"].le(context.settings.n_permutations)
    ].copy()
    atomic_write_csv(null, null_path)

    metrics_table = pd.DataFrame(metric_rows)
    metrics_table["permutation_p_one_sided"] = np.nan
    metrics_table["permutation_p_two_sided"] = np.nan
    metrics_table["r2_permutation_p_one_sided"] = np.nan
    for index, row in metrics_table.iterrows():
        subset = null.loc[null["endpoint"].eq(row["endpoint"])]
        metrics_table.loc[index, "permutation_p_one_sided"] = empirical_p(
            subset["partial_r"].to_numpy(float),
            float(row["partial_r"]),
            two_sided=False,
        )
        metrics_table.loc[index, "permutation_p_two_sided"] = empirical_p(
            subset["partial_r"].to_numpy(float),
            float(row["partial_r"]),
            two_sided=True,
        )
        metrics_table.loc[index, "r2_permutation_p_one_sided"] = empirical_p(
            subset["cv_r2"].to_numpy(float),
            float(row["cv_r2"]),
            two_sided=False,
        )
    metrics_table["permutation_q_two_sided"] = bh_fdr(
        metrics_table["permutation_p_two_sided"]
    )
    atomic_write_csv(metrics_table, metrics_path)

    sds_observed = float(
        metrics_table.loc[metrics_table["endpoint"].eq("SDS"), "partial_r"].iloc[0]
    )
    null_wide = (
        null.loc[null["endpoint"].isin(CLINICAL_ENDPOINTS)]
        .pivot(index="permutation", columns="endpoint", values="partial_r")
        .sort_index()
    )
    difference_rows: list[dict[str, Any]] = []
    for endpoint in CLINICAL_ENDPOINTS:
        if endpoint == "SDS":
            continue
        endpoint_observed = float(
            metrics_table.loc[
                metrics_table["endpoint"].eq(endpoint), "partial_r"
            ].iloc[0]
        )
        observed_delta = sds_observed - endpoint_observed
        null_delta = (
            null_wide["SDS"].to_numpy(float)
            - null_wide[endpoint].to_numpy(float)
        )
        difference_rows.append(
            {
                "contrast": f"SDS_prediction_vs_{endpoint}",
                "observed_delta_r": observed_delta,
                "permutation_p_one_sided": empirical_p(
                    null_delta, observed_delta, False
                ),
                "permutation_p_two_sided": empirical_p(
                    null_delta, observed_delta, True
                ),
                "n": len(table),
            }
        )
    difference_table = pd.DataFrame(difference_rows)
    difference_table["permutation_q_two_sided"] = bh_fdr(
        difference_table["permutation_p_two_sided"]
    )
    atomic_write_csv(difference_table, difference_path)
    return metrics_table, score_table


def zscore_rows(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    mean = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < EPS)] = 1.0
    return (x - mean) / sd


def loo_calibrated_prediction(score: np.ndarray, target: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=float)
    result = np.empty(len(score), dtype=float)
    all_indices = np.arange(len(score))
    for index in all_indices:
        train = all_indices != index
        design = np.column_stack([np.ones(train.sum()), score[train]])
        beta = np.linalg.pinv(design) @ target[train]
        result[index] = beta[0] + beta[1] * score[index]
    return result


def consensus_metrics(
    score: np.ndarray, table: pd.DataFrame, target_raw: np.ndarray
) -> dict[str, float]:
    r, p, n = partial_corr(score, target_raw, table)
    target_resid = residualize_vector(target_raw, table)
    target_resid = (
        target_resid - np.mean(target_resid)
    ) / max(float(np.std(target_resid, ddof=1)), EPS)
    calibrated = loo_calibrated_prediction(score, target_resid)
    return {
        "partial_r": r,
        "parametric_p": p,
        "cv_r2": float(r2_score(target_resid, calibrated)),
        "standardized_mae": float(mean_absolute_error(target_resid, calibrated)),
        "n": n,
    }


def all_consensus_payloads(
    context: RunContext,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    low: dict[str, dict[str, Any]] = {}
    main: dict[str, dict[str, Any]] = {}
    for atlas in ATLASES:
        for strategy in STRATEGIES:
            low[f"{atlas}__{strategy}__low_motion"] = build_fold_payload(
                context, atlas, strategy, "low_motion"
            )
            main[f"{atlas}__{strategy}__main"] = build_fold_payload(
                context, atlas, strategy, "main"
            )
    return low, main


def scores_for_payload_batch(
    payload: dict[str, Any],
    y_batch: np.ndarray,
) -> dict[str, np.ndarray]:
    prefix = "__".join(
        [
            str(payload["metadata"]["atlas"]),
            str(payload["metadata"]["strategy"]),
            str(payload["metadata"]["analysis"]),
        ]
    )
    return {
        f"{prefix}__cpc{n_cpcs:02d}": hard.predict_scores_batch(
            payload, y_batch, n_cpcs
        )
        for n_cpcs in N_CPCS_VALUES
    }


def run_consensus(context: RunContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = context.output_dir / "consensus"
    metrics_path = out_dir / "consensus_metrics.csv"
    scores_path = out_dir / "consensus_subject_scores.csv"
    null_path = out_dir / "consensus_permutation_null.csv"
    if (
        metrics_path.exists()
        and scores_path.exists()
        and null_path.exists()
        and not context.args.force
    ):
        return pd.read_csv(metrics_path), pd.read_csv(scores_path)

    low_payloads, main_payloads = all_consensus_payloads(context)
    reference = next(iter(low_payloads.values()))
    low_table = reference["patient_table"].reset_index(drop=True)
    low_ids = low_table["subject_id"].astype(str).tolist()
    low_y = low_table[list(AFFECT_ENDPOINTS)].to_numpy(float)[None, :, :]
    main_reference = next(iter(main_payloads.values()))
    main_table = main_reference["patient_table"].reset_index(drop=True)
    main_ids = main_table["subject_id"].astype(str).tolist()
    main_y = main_table[list(AFFECT_ENDPOINTS)].to_numpy(float)[None, :, :]
    main_id_to_pos = {
        subject: index for index, subject in enumerate(main_ids)
    }
    low_in_main = np.asarray([main_id_to_pos[subject] for subject in low_ids])

    low_scores: dict[str, np.ndarray] = {}
    for payload in low_payloads.values():
        low_scores.update(scores_for_payload_batch(payload, low_y))
    main_scores: dict[str, np.ndarray] = {}
    for payload in main_payloads.values():
        for config, values in scores_for_payload_batch(payload, main_y).items():
            main_scores[config] = values[:, low_in_main]
    low_stack = np.stack(list(low_scores.values()), axis=1)
    main_stack = np.stack(list(main_scores.values()), axis=1)
    consensus12 = np.mean(zscore_rows(low_stack[0]).reshape(low_stack.shape[1], -1), axis=0)
    expanded_matrix = np.concatenate([low_stack[0], main_stack[0]], axis=0)
    consensus24 = np.mean(zscore_rows(expanded_matrix), axis=0)

    clinical_table = clinical_table_for_primary(context.root, low_table)
    target_sds = clinical_table["SDS"].to_numpy(float)
    primary_score = low_scores[PRIMARY_CONFIG][0]
    score_table = clinical_table[
        ["subject_id", *BASE_COVARIATES, "SDS"]
    ].copy()
    score_table["consensus_12"] = consensus12
    score_table["consensus_24"] = consensus24
    score_table["fixed_primary_score"] = primary_score
    atomic_write_csv(score_table, scores_path)

    metric_rows: list[dict[str, Any]] = []
    for name, score, n_models in (
        ("low_motion_12", consensus12, 12),
        ("expanded_24_restricted_n90", consensus24, 24),
    ):
        metrics = consensus_metrics(score, clinical_table, target_sds)
        alignment, alignment_p, _ = partial_corr(
            score, primary_score, clinical_table
        )
        metric_rows.append(
            {
                "consensus": name,
                "n_models": n_models,
                **metrics,
                "alignment_with_fixed_primary_r": alignment,
                "alignment_with_fixed_primary_p": alignment_p,
            }
        )

    low_setup = hard.y_residual_setup(low_table, BASE_COVARIATES)
    main_setup = hard.y_residual_setup(main_table, BASE_COVARIATES)
    chunk_files: list[Path] = []
    for start, stop in chunk_ranges(
        context.settings.n_permutations, context.settings.chunk_size
    ):
        chunk_path = (
            context.chunk_dir
            / f"consensus__{context.signature()}__{start + 1:04d}-{stop:04d}.csv"
        )
        chunk_files.append(chunk_path)
        if chunk_path.exists() and not context.args.force:
            continue
        permutation_ids = np.arange(start + 1, stop + 1, dtype=int)
        donor_maps = hard.donor_maps_for_chunk(
            main_ids, low_ids, permutation_ids
        )
        low_y_batch = hard.permuted_y_batch(low_setup, donor_maps)
        main_y_batch = hard.permuted_y_batch(main_setup, donor_maps)
        chunk_low: list[np.ndarray] = []
        for payload in low_payloads.values():
            chunk_low.extend(
                scores_for_payload_batch(payload, low_y_batch).values()
            )
        chunk_main: list[np.ndarray] = []
        for payload in main_payloads.values():
            values = scores_for_payload_batch(payload, main_y_batch)
            chunk_main.extend([score[:, low_in_main] for score in values.values()])
        low_matrix = np.stack(chunk_low, axis=1)
        main_matrix = np.stack(chunk_main, axis=1)
        low_z = np.stack(
            [zscore_rows(low_matrix[row]) for row in range(len(permutation_ids))]
        )
        main_z = np.stack(
            [zscore_rows(main_matrix[row]) for row in range(len(permutation_ids))]
        )
        c12 = low_z.mean(axis=1)
        c24 = np.concatenate([low_z, main_z], axis=1).mean(axis=1)
        sds_perm = low_y_batch[:, :, AFFECT_ENDPOINTS.index("SDS")]
        r12 = vector_partial_r(c12, sds_perm, clinical_table)
        r24 = vector_partial_r(c24, sds_perm, clinical_table)
        rows: list[dict[str, Any]] = []
        for row, permutation_id in enumerate(permutation_ids):
            for name, value in (
                ("low_motion_12", r12[row]),
                ("expanded_24_restricted_n90", r24[row]),
            ):
                rows.append(
                    {
                        "permutation": int(permutation_id),
                        "consensus": name,
                        "partial_r": float(value),
                    }
                )
        atomic_write_csv(pd.DataFrame(rows), chunk_path)
        context.log(f"Consensus permutations {start + 1}-{stop}")

    null = pd.concat([pd.read_csv(path) for path in chunk_files], ignore_index=True)
    null = null.loc[
        null["permutation"].le(context.settings.n_permutations)
    ].copy()
    atomic_write_csv(null, null_path)
    metrics_table = pd.DataFrame(metric_rows)
    metrics_table["permutation_p_one_sided"] = np.nan
    metrics_table["permutation_p_two_sided"] = np.nan
    for index, row in metrics_table.iterrows():
        values = null.loc[
            null["consensus"].eq(row["consensus"]), "partial_r"
        ].to_numpy(float)
        metrics_table.loc[index, "permutation_p_one_sided"] = empirical_p(
            values, float(row["partial_r"]), False
        )
        metrics_table.loc[index, "permutation_p_two_sided"] = empirical_p(
            values, float(row["partial_r"]), True
        )
    atomic_write_csv(metrics_table, metrics_path)
    return metrics_table, score_table


def nested_inner_cache_path(
    context: RunContext, atlas: str, strategy: str
) -> Path:
    return (
        context.cache_dir
        / (
            f"nested_inner_features_v{NESTED_IMPLEMENTATION_VERSION}__"
            f"{atlas}__{strategy}__{context.signature()}.pkl"
        )
    )


def build_nested_inner_payload(
    context: RunContext,
    atlas: str,
    strategy: str,
    outer_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build patient-cross-fitted cPCA features inside every outer fold.

    The HC background remains fixed. For each outer fold, every inner
    validation patient is excluded from cPCA, edge standardization, and
    covariate fitting. The cache is updated after each outer fold so a long
    build can resume without repeating completed representations.
    """
    cache_path = nested_inner_cache_path(context, atlas, strategy)
    metadata = {
        "implementation_version": NESTED_IMPLEMENTATION_VERSION,
        "atlas": atlas,
        "strategy": strategy,
        "analysis": PRIMARY_ANALYSIS,
        "n_repeats": context.settings.n_repeats,
        "n_outer_splits": context.settings.n_splits,
        "n_inner_splits": context.settings.n_inner_splits,
        "random_state": context.settings.random_state,
        "n_pooled_pcs": 100,
        "covariates": list(BASE_COVARIATES),
    }
    payload: dict[str, Any] = {
        "metadata": metadata,
        "outer_folds": [None] * len(outer_payload["folds"]),
    }
    if cache_path.exists() and not context.args.force:
        cached = load_pickle(cache_path)
        if cached.get("metadata") == metadata:
            payload = cached

    table, edges = cv.load_dataset(context.root, atlas, strategy)
    hc_idx, _patient_idx = cv.eligible_indices(table, PRIMARY_ANALYSIS)
    insomnia = table.loc[table["group"].eq("INSOMNIA"), ["subject_id"]].copy()
    if insomnia["subject_id"].duplicated().any():
        raise AssertionError(f"Duplicate INSOMNIA subject IDs for {atlas}/{strategy}")
    source_lookup = {
        str(subject): int(index)
        for index, subject in insomnia["subject_id"].items()
    }
    patient_table = outer_payload["patient_table"].reset_index(drop=True)
    patient_source_idx = np.asarray(
        [source_lookup[str(subject)] for subject in patient_table["subject_id"]],
        dtype=int,
    )
    atlas_rank = {"schaefer100": 1, "schaefer200": 2, "schaefer400": 3}[atlas]
    strategy_rank = {"default_gsr": 1, "no_gsr": 2}[strategy]

    for outer_index, outer_fold in enumerate(outer_payload["folds"]):
        if payload["outer_folds"][outer_index] is not None and not context.args.force:
            continue
        outer_train_pos = np.asarray(outer_fold["train_pos"], dtype=int)
        outer_test_pos = np.asarray(outer_fold["test_pos"], dtype=int)
        outer_train_source = patient_source_idx[outer_train_pos]
        outer_train_table = table.loc[outer_train_source].reset_index(drop=True)
        inner_splitter = KFold(
            n_splits=min(
                context.settings.n_inner_splits,
                max(2, len(outer_train_pos) // 8),
            ),
            shuffle=True,
            random_state=(
                context.settings.random_state
                + 100_000 * int(outer_fold["repeat"])
                + 100 * int(outer_fold["fold"])
            ),
        )
        inner_folds: list[dict[str, Any]] = []
        for inner_number, (inner_train_rel, inner_test_rel) in enumerate(
            inner_splitter.split(np.arange(len(outer_train_pos))), start=1
        ):
            train_source = outer_train_source[inner_train_rel]
            test_source = outer_train_source[inner_test_rel]
            train_cpcs, test_cpcs = cv.fit_cpca_project(
                df=table,
                edges=edges,
                hc_idx=hc_idx,
                train_patient_idx=train_source,
                test_patient_idx=test_source,
                n_pooled_pcs=100,
                random_state=(
                    context.settings.random_state
                    + 10_000_000 * atlas_rank
                    + 1_000_000 * strategy_rank
                    + 10_000 * int(outer_fold["repeat"])
                    + 100 * int(outer_fold["fold"])
                    + inner_number
                ),
            )
            inner_train_table = outer_train_table.iloc[
                inner_train_rel
            ].reset_index(drop=True)
            inner_test_table = outer_train_table.iloc[
                inner_test_rel
            ].reset_index(drop=True)
            x_train, x_test = cv.residualize_train_apply(
                train_cpcs[:, : max(N_CPCS_VALUES)],
                test_cpcs[:, : max(N_CPCS_VALUES)],
                inner_train_table,
                inner_test_table,
                list(BASE_COVARIATES),
            )
            global_inner_train = outer_train_pos[inner_train_rel]
            global_inner_test = outer_train_pos[inner_test_rel]
            if np.intersect1d(global_inner_test, outer_test_pos).size:
                raise AssertionError("Inner validation overlaps outer test")
            if np.intersect1d(global_inner_train, outer_test_pos).size:
                raise AssertionError("Inner training overlaps outer test")
            inner_folds.append(
                {
                    "inner_fold": inner_number,
                    "train_rel": np.asarray(inner_train_rel, dtype=np.int16),
                    "test_rel": np.asarray(inner_test_rel, dtype=np.int16),
                    "x_train_z10": np.asarray(x_train, dtype=np.float32),
                    "x_test_z10": np.asarray(x_test, dtype=np.float32),
                }
            )
        payload["outer_folds"][outer_index] = {
            "repeat": int(outer_fold["repeat"]),
            "fold": int(outer_fold["fold"]),
            "outer_train_pos": np.asarray(outer_train_pos, dtype=np.int16),
            "outer_test_pos": np.asarray(outer_test_pos, dtype=np.int16),
            "inner_folds": inner_folds,
        }
        atomic_pickle(payload, cache_path)
        context.log(
            f"Nested inner cPCA {atlas}/{strategy}: "
            f"outer fold {outer_index + 1}/{len(outer_payload['folds'])}"
        )
    return payload


def nested_candidate_payloads(
    context: RunContext,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Return low-motion candidates in deterministic simplest-first order."""
    candidates: list[dict[str, Any]] = []
    outer_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    inner_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    atlas_rank = {"schaefer100": 0, "schaefer200": 1, "schaefer400": 2}
    strategy_rank = {"default_gsr": 0, "no_gsr": 1}
    for n_cpcs in N_CPCS_VALUES:
        for atlas in ATLASES:
            for strategy in STRATEGIES:
                key = (atlas, strategy)
                if key not in outer_payloads:
                    outer_payloads[key] = build_fold_payload(
                        context, atlas, strategy, PRIMARY_ANALYSIS
                    )
                    inner_payloads[key] = build_nested_inner_payload(
                        context,
                        atlas,
                        strategy,
                        outer_payloads[key],
                    )
                payload = outer_payloads[key]
                candidates.append(
                    {
                        "config_id": (
                            f"{atlas}__{strategy}__low_motion__cpc{n_cpcs:02d}"
                        ),
                        "atlas": atlas,
                        "strategy": strategy,
                        "n_cpcs": n_cpcs,
                        "payload": payload,
                        "inner_payload": inner_payloads[key],
                        "sort_key": (
                            n_cpcs,
                            atlas_rank[atlas],
                            strategy_rank[strategy],
                        ),
                    }
                )
    candidates.sort(key=lambda item: item["sort_key"])
    reference = candidates[0]["payload"]["patient_table"].reset_index(drop=True)
    reference_ids = reference["subject_id"].astype(str).tolist()
    for candidate in candidates:
        table = candidate["payload"]["patient_table"].reset_index(drop=True)
        if table["subject_id"].astype(str).tolist() != reference_ids:
            raise AssertionError(
                f"Candidate subject order mismatch: {candidate['config_id']}"
            )
        if len(candidate["payload"]["folds"]) != len(
            candidates[0]["payload"]["folds"]
        ):
            raise AssertionError("Candidate fold-count mismatch")
        for fold_ref, fold_candidate in zip(
            candidates[0]["payload"]["folds"],
            candidate["payload"]["folds"],
        ):
            if not np.array_equal(
                fold_ref["train_pos"], fold_candidate["train_pos"]
            ) or not np.array_equal(
                fold_ref["test_pos"], fold_candidate["test_pos"]
            ):
                raise AssertionError(
                    f"Candidate fold mismatch: {candidate['config_id']}"
                )
    return candidates, reference


def residualize_clinical_train_apply_batch(
    y_batch: np.ndarray,
    train_rel: np.ndarray,
    test_rel: np.ndarray,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    c_train, means = design_matrix(table.iloc[train_rel].reset_index(drop=True))
    c_test, _ = design_matrix(
        table.iloc[test_rel].reset_index(drop=True), means=means
    )
    train = np.asarray(y_batch[:, train_rel, :], dtype=float)
    test = np.asarray(y_batch[:, test_rel, :], dtype=float)
    beta = np.einsum(
        "ij,pjk->pik", np.linalg.pinv(c_train), train, optimize=True
    )
    train_resid = train - np.einsum(
        "ni,pik->pnk", c_train, beta, optimize=True
    )
    test_resid = test - np.einsum(
        "ni,pik->pnk", c_test, beta, optimize=True
    )
    mean = train_resid.mean(axis=1, keepdims=True)
    sd = train_resid.std(axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < EPS)] = 1.0
    return (train_resid - mean) / sd, (test_resid - mean) / sd


def inner_oof_pls_batch(
    inner_outer_fold: dict[str, Any],
    y_outer_batch: np.ndarray,
    outer_train_table: pd.DataFrame,
    n_cpcs: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_draws, n_subjects, _n_endpoints = y_outer_batch.shape
    score = np.zeros((n_draws, n_subjects), dtype=float)
    target = np.zeros((n_draws, n_subjects), dtype=float)
    count = np.zeros(n_subjects, dtype=int)
    for inner_fold in inner_outer_fold["inner_folds"]:
        train_rel = np.asarray(inner_fold["train_rel"], dtype=int)
        test_rel = np.asarray(inner_fold["test_rel"], dtype=int)
        y_train_z, y_test_z = residualize_clinical_train_apply_batch(
            y_outer_batch,
            train_rel,
            test_rel,
            outer_train_table,
        )
        fold_score = hard.pls1_test_scores_batch(
            np.asarray(
                inner_fold["x_train_z10"][:, :n_cpcs], dtype=float
            ),
            np.asarray(
                inner_fold["x_test_z10"][:, :n_cpcs], dtype=float
            ),
            y_train_z,
        )
        score[:, test_rel] = fold_score
        target[:, test_rel] = y_test_z[:, :, AFFECT_ENDPOINTS.index("SDS")]
        count[test_rel] += 1
    if np.any(count != 1):
        raise AssertionError("Inner OOF predictions are not exactly once")
    return zscore_rows(score), target


def rowwise_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = np.asarray(x, dtype=float) - np.mean(x, axis=1, keepdims=True)
    yc = np.asarray(y, dtype=float) - np.mean(y, axis=1, keepdims=True)
    numerator = np.sum(xc * yc, axis=1)
    denominator = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > EPS,
    )


def nested_predictions_batch(
    context: RunContext,
    candidates: list[dict[str, Any]],
    table: pd.DataFrame,
    y_batch: np.ndarray,
    record_selection: bool,
) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    """Fully nested specification selection with fold-specific representations."""
    n_draws = y_batch.shape[0]
    n_subjects = len(table)
    score_sum = np.zeros((n_draws, n_subjects), dtype=float)
    calibrated_sum = np.zeros((n_draws, n_subjects), dtype=float)
    target_sum = np.zeros((n_draws, n_subjects), dtype=float)
    test_counts = np.zeros(n_subjects, dtype=int)
    selection_rows: list[dict[str, Any]] = []
    fold_count = len(candidates[0]["payload"]["folds"])
    for fold_index in range(fold_count):
        reference_fold = candidates[0]["payload"]["folds"][fold_index]
        train_pos = np.asarray(reference_fold["train_pos"], dtype=int)
        test_pos = np.asarray(reference_fold["test_pos"], dtype=int)
        cov_train = np.asarray(reference_fold["cov_train"], dtype=float)
        y_train_z = hard.residualize_y_train_batch(
            y_batch[:, train_pos, :], cov_train
        )
        outer_train_table = table.iloc[train_pos].reset_index(drop=True)
        inner_scores: list[np.ndarray] = []
        inner_targets: list[np.ndarray] = []
        outer_scores: list[np.ndarray] = []
        for candidate in candidates:
            fold = candidate["payload"]["folds"][fold_index]
            x_train = np.asarray(
                fold["x_train_z10"][:, : candidate["n_cpcs"]], dtype=float
            )
            x_test = np.asarray(
                fold["x_test_z10"][:, : candidate["n_cpcs"]], dtype=float
            )
            inner_outer_fold = candidate["inner_payload"]["outer_folds"][
                fold_index
            ]
            if inner_outer_fold is None:
                raise AssertionError("Missing nested inner cPCA fold")
            inner, inner_target = inner_oof_pls_batch(
                inner_outer_fold,
                y_batch[:, train_pos, :],
                outer_train_table,
                candidate["n_cpcs"],
            )
            outer_all = hard.pls1_test_scores_batch(
                x_train,
                np.vstack([x_train, x_test]),
                y_train_z,
            )
            outer_train = outer_all[:, : len(train_pos)]
            outer_test = outer_all[:, len(train_pos) :]
            outer_mean = outer_train.mean(axis=1, keepdims=True)
            outer_sd = outer_train.std(axis=1, ddof=1, keepdims=True)
            outer_sd[~np.isfinite(outer_sd) | (outer_sd < EPS)] = 1.0
            outer = (outer_test - outer_mean) / outer_sd
            inner_scores.append(inner)
            inner_targets.append(inner_target)
            outer_scores.append(outer)
        selection_metric = np.column_stack(
            [
                rowwise_corr(values, target)
                for values, target in zip(inner_scores, inner_targets)
            ]
        )
        selection_metric = np.nan_to_num(selection_metric, nan=-np.inf)
        selected = np.argmax(selection_metric, axis=1)
        selected_outer = np.empty((n_draws, len(test_pos)), dtype=float)
        for candidate_index in range(len(candidates)):
            draw_mask = selected == candidate_index
            if draw_mask.any():
                selected_outer[draw_mask] = outer_scores[candidate_index][draw_mask]
        score_sum[:, test_pos] += selected_outer
        test_counts[test_pos] += 1

        y_sds = y_batch[:, :, AFFECT_ENDPOINTS.index("SDS")]
        sds_train_z, sds_test_z = residualize_target_batch(
            y_sds, train_pos, test_pos, table
        )
        for draw in range(n_draws):
            chosen_index = int(selected[draw])
            inner_selected = inner_scores[chosen_index][draw]
            design = np.column_stack(
                [np.ones(len(train_pos)), inner_selected]
            )
            beta = np.linalg.pinv(design) @ sds_train_z[draw]
            calibrated = beta[0] + beta[1] * selected_outer[draw]
            calibrated_sum[draw, test_pos] += calibrated
            target_sum[draw, test_pos] += sds_test_z[draw]
        if record_selection and n_draws == 1:
            chosen_index = int(selected[0])
            outer_test_ids = table.iloc[test_pos]["subject_id"].astype(str)
            outer_train_ids = set(
                table.iloc[train_pos]["subject_id"].astype(str)
            )
            if any(subject in outer_train_ids for subject in outer_test_ids):
                raise AssertionError("Outer train/test subject overlap")
            selection_rows.append(
                {
                    "repeat": int(reference_fold["repeat"]),
                    "fold": int(reference_fold["fold"]),
                    "selected_config": candidates[chosen_index]["config_id"],
                    "inner_partial_r": float(
                        selection_metric[0, chosen_index]
                    ),
                    "n_outer_train": len(train_pos),
                    "n_outer_test": len(test_pos),
                    "outer_test_subjects": "|".join(outer_test_ids),
                    "inner_representation_refit": True,
                }
            )
    if np.any(test_counts != context.settings.n_repeats):
        raise AssertionError(
            f"Nested OOF count mismatch: {np.unique(test_counts)}"
        )
    raw = score_sum / test_counts[None, :]
    calibrated_sum /= test_counts[None, :]
    target_sum /= test_counts[None, :]
    stacked = np.stack([calibrated_sum, target_sum], axis=0)
    return raw, stacked, pd.DataFrame(selection_rows)


def run_nested_selection(
    context: RunContext,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = context.output_dir / "nested_selection"
    metrics_path = out_dir / "nested_selection_metrics.csv"
    scores_path = out_dir / "nested_selection_oof_scores.csv"
    frequency_path = out_dir / "nested_model_selection_frequency.csv"
    fold_path = out_dir / "nested_fold_selections.csv"
    null_path = out_dir / "nested_selection_permutation_null.csv"
    if (
        metrics_path.exists()
        and scores_path.exists()
        and null_path.exists()
        and not context.args.force
    ):
        existing_metrics = pd.read_csv(metrics_path)
        if (
            "nested_implementation_version" in existing_metrics
            and int(existing_metrics["nested_implementation_version"].iloc[0])
            == NESTED_IMPLEMENTATION_VERSION
        ):
            return existing_metrics, pd.read_csv(scores_path)

    candidates, base_table = nested_candidate_payloads(context)
    table = clinical_table_for_primary(context.root, base_table)
    y_actual = table[list(AFFECT_ENDPOINTS)].to_numpy(float)[None, :, :]
    score, calibrated_and_target, selections = nested_predictions_batch(
        context, candidates, table, y_actual, record_selection=True
    )
    assert calibrated_and_target is not None
    calibrated = calibrated_and_target[0, 0]
    target_z = calibrated_and_target[1, 0]
    raw_score = score[0]
    r, parametric_p, n = partial_corr(
        calibrated, table["SDS"].to_numpy(float), table
    )
    raw_r, raw_p, _ = partial_corr(
        raw_score, table["SDS"].to_numpy(float), table
    )
    calibration_design = np.column_stack(
        [np.ones(len(calibrated)), calibrated]
    )
    calibration_beta = np.linalg.pinv(calibration_design) @ target_z
    calibration_slope = float(calibration_beta[1])
    metrics = pd.DataFrame(
        [
            {
                "analysis": "fully_nested_selection_12_low_motion",
                "nested_implementation_version": NESTED_IMPLEMENTATION_VERSION,
                "partial_r": r,
                "parametric_p": parametric_p,
                "raw_score_partial_r": raw_r,
                "raw_score_parametric_p": raw_p,
                "cv_r2": float(r2_score(target_z, calibrated)),
                "standardized_mae": float(
                    mean_absolute_error(target_z, calibrated)
                ),
                "calibration_slope": calibration_slope,
                "n": n,
                "n_candidate_models": len(candidates),
            }
        ]
    )
    scores = table[
        ["subject_id", *BASE_COVARIATES, "SDS"]
    ].copy()
    scores["nested_raw_brain_score"] = raw_score
    scores["nested_calibrated_sds_prediction"] = calibrated
    scores["nested_target_sds_z"] = target_z
    atomic_write_csv(scores, scores_path)
    atomic_write_csv(selections, fold_path)
    frequency = (
        selections.groupby("selected_config", as_index=False)
        .size()
        .rename(columns={"size": "selection_count"})
    )
    frequency["selection_proportion"] = (
        frequency["selection_count"] / len(selections)
    )
    probabilities = frequency["selection_proportion"].to_numpy(float)
    selection_entropy = float(
        -np.sum(probabilities * np.log(probabilities + EPS))
        / np.log(len(candidates))
    )
    frequency["normalized_selection_entropy"] = selection_entropy
    atomic_write_csv(frequency, frequency_path)

    setup = hard.y_residual_setup(
        table[list(dict.fromkeys(["subject_id", *BASE_COVARIATES, *AFFECT_ENDPOINTS]))],
        BASE_COVARIATES,
    )
    ids = table["subject_id"].astype(str).tolist()
    chunk_files: list[Path] = []
    for start, stop in chunk_ranges(
        context.settings.n_permutations, context.settings.chunk_size
    ):
        chunk_path = (
            context.chunk_dir
            / (
                f"nested_impl{NESTED_IMPLEMENTATION_VERSION}__"
                f"{context.signature()}__{start + 1:04d}-{stop:04d}.csv"
            )
        )
        chunk_files.append(chunk_path)
        if chunk_path.exists() and not context.args.force:
            continue
        permutation_ids = np.arange(start + 1, stop + 1, dtype=int)
        donor_maps = hard.donor_maps_for_chunk(ids, ids, permutation_ids)
        y_batch = hard.permuted_y_batch(setup, donor_maps)
        _null_scores, calibrated_and_target, _selection = nested_predictions_batch(
            context, candidates, table, y_batch, record_selection=False
        )
        if calibrated_and_target is None:
            raise AssertionError("Missing calibrated nested predictions")
        null_calibrated = calibrated_and_target[0]
        r_values = vector_partial_r(
            null_calibrated,
            y_batch[:, :, AFFECT_ENDPOINTS.index("SDS")],
            table,
        )
        atomic_write_csv(
            pd.DataFrame(
                {
                    "permutation": permutation_ids,
                    "partial_r": r_values,
                }
            ),
            chunk_path,
        )
        context.log(f"Nested permutations {start + 1}-{stop}")
    null = pd.concat([pd.read_csv(path) for path in chunk_files], ignore_index=True)
    null = null.loc[
        null["permutation"].le(context.settings.n_permutations)
    ].copy()
    atomic_write_csv(null, null_path)
    metrics["permutation_p_one_sided"] = empirical_p(
        null["partial_r"].to_numpy(float), r, False
    )
    metrics["permutation_p_two_sided"] = empirical_p(
        null["partial_r"].to_numpy(float), r, True
    )
    metrics["normalized_selection_entropy"] = selection_entropy
    atomic_write_csv(metrics, metrics_path)
    return metrics, scores


def window_edge_cache_path(context: RunContext, window_name: str) -> Path:
    return context.cache_dir / f"scan_edges__{window_name}.npy"


def primary_timeseries_dir(root: Path) -> Path:
    return (
        root
        / "derivatives"
        / "contrastive_fc_pls_atlas_replication"
        / "schaefer200"
        / "default_gsr"
        / "timeseries_schaefer200_default_gsr"
    )


def primary_edge_metadata(root: Path) -> pd.DataFrame:
    path = (
        root
        / "derivatives"
        / "contrastive_fc_pls_atlas_replication"
        / "schaefer200"
        / "default_gsr"
        / "fc_edges"
        / "subject_fc_metadata.csv"
    )
    return pd.read_csv(path)


def fc_edges_from_timeseries(timeseries: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(np.asarray(timeseries, dtype=float), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -0.999999, 0.999999)
    upper = np.triu_indices(corr.shape[0], k=1)
    return np.arctanh(corr[upper]).astype(np.float32)


def load_or_build_window_edges(
    context: RunContext, window_name: str, start: int, stop: int
) -> np.ndarray:
    path = window_edge_cache_path(context, window_name)
    meta = primary_edge_metadata(context.root)
    expected_shape = (len(meta), 19900)
    if path.exists() and not context.args.force:
        array = np.load(path, mmap_mode="r")
        if array.shape == expected_shape and np.isfinite(array).all():
            return array
        del array
    temporary = path.with_suffix(".tmp.npy")
    edges = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=expected_shape,
    )
    ts_dir = primary_timeseries_dir(context.root)
    for row_index, row in meta.iterrows():
        filename = (
            f"{row['group']}_{row['subject_id']}_"
            "schaefer200_default_gsr_clean_timeseries.npy"
        )
        timeseries = np.load(ts_dir / filename, mmap_mode="r")
        if timeseries.shape != (240, 200):
            raise AssertionError(f"Unexpected timeseries shape: {filename}")
        edges[row_index] = fc_edges_from_timeseries(timeseries[start:stop])
        if row_index == 0 or (row_index + 1) % 40 == 0:
            context.log(
                f"Window edges {window_name}: {row_index + 1}/{len(meta)}"
            )
    edges.flush()
    del edges
    temporary.replace(path)
    return np.load(path, mmap_mode="r")


def collapsed_primary_fold_model(
    context: RunContext,
    table: pd.DataFrame,
    edges: np.ndarray,
    hc_idx: np.ndarray,
    patient_idx: np.ndarray,
    train_pos: np.ndarray,
    test_pos: np.ndarray,
    repeat: int,
    fold_number: int,
) -> dict[str, Any]:
    train_idx = patient_idx[train_pos]
    test_idx = patient_idx[test_pos]
    cpca_idx = np.concatenate([hc_idx, train_idx])
    cpca_table = table.loc[cpca_idx].reset_index(drop=True)
    patient_train_table = table.loc[train_idx].reset_index(drop=True)
    patient_test_table = table.loc[test_idx].reset_index(drop=True)

    x_fit = np.asarray(
        edges[table.loc[cpca_idx, "edge_row"].to_numpy(dtype=int)],
        dtype=np.float64,
    )
    cpca_cov_train, cpca_means = cv.covariate_matrix_apply(
        cpca_table, list(cv.CPCA_COVARIATES)
    )
    edge_beta = np.linalg.pinv(cpca_cov_train) @ x_fit
    x_resid = x_fit - cpca_cov_train @ edge_beta
    edge_mean = x_resid.mean(axis=0)
    edge_sd = x_resid.std(axis=0, ddof=1)
    edge_sd[~np.isfinite(edge_sd) | (edge_sd < EPS)] = 1.0
    x_z = (x_resid - edge_mean) / edge_sd
    n_components = min(100, x_z.shape[0] - 2, x_z.shape[1])
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=context.settings.random_state
        + 1000 * (repeat - 1)
        + fold_number,
    )
    pooled = pca.fit_transform(x_z)
    target = cpca_table["group"].eq("INSOMNIA").to_numpy()
    background = ~target
    target_centered = pooled[target] - pooled[target].mean(axis=0)
    background_centered = pooled[background] - pooled[background].mean(axis=0)
    ct = target_centered.T @ target_centered / max(target_centered.shape[0] - 1, 1)
    cb = background_centered.T @ background_centered / max(
        background_centered.shape[0] - 1, 1
    )
    eigenvalues, eigenvectors = np.linalg.eigh(ct - cb)
    eigenvectors = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
    if eigenvectors[0, 0] < 0:
        eigenvectors[:, 0] *= -1
    projection = eigenvectors[:, :PRIMARY_N_CPCS]
    train_cpcs = pooled[target] @ projection

    pls_cov_train, pls_means = cv.covariate_matrix_apply(
        patient_train_table, list(BASE_COVARIATES)
    )
    cpc_beta = np.linalg.pinv(pls_cov_train) @ train_cpcs
    cpc_resid = train_cpcs - pls_cov_train @ cpc_beta
    cpc_mean = cpc_resid.mean(axis=0)
    cpc_sd = cpc_resid.std(axis=0, ddof=1)
    cpc_sd[~np.isfinite(cpc_sd) | (cpc_sd < EPS)] = 1.0
    x_train_z = (cpc_resid - cpc_mean) / cpc_sd

    y_raw = patient_train_table[list(AFFECT_ENDPOINTS)].to_numpy(float)
    y_beta = np.linalg.pinv(pls_cov_train) @ y_raw
    y_resid = y_raw - pls_cov_train @ y_beta
    y_mean = y_resid.mean(axis=0)
    y_sd = y_resid.std(axis=0, ddof=1)
    y_sd[~np.isfinite(y_sd) | (y_sd < EPS)] = 1.0
    y_z = (y_resid - y_mean) / y_sd
    x_center = x_train_z.mean(axis=0)
    cross_cov = (x_train_z - x_center).T @ (y_z - y_z.mean(axis=0))
    u, _singular, vh = np.linalg.svd(cross_cov, full_matrices=False)
    x_weight = u[:, 0]
    sign = np.sign(vh[0, AFFECT_ENDPOINTS.index("SDS")])
    if sign == 0:
        sign = 1.0
    x_weight *= sign

    q = x_weight / cpc_sd
    pooled_weight = projection @ q
    z_edge_weight = pca.components_.T @ pooled_weight
    raw_edge_weight = z_edge_weight / edge_sd
    cpca_cov_projection = edge_beta @ raw_edge_weight
    pls_cov_projection = cpc_beta @ q
    intercept = -float(
        edge_mean @ raw_edge_weight
        + pca.mean_ @ z_edge_weight
        + cpc_mean @ q
        + x_center @ x_weight
    )
    cpca_test_cov, _ = cv.covariate_matrix_apply(
        patient_test_table, list(cv.CPCA_COVARIATES), cpca_means
    )
    pls_test_cov, _ = cv.covariate_matrix_apply(
        patient_test_table, list(BASE_COVARIATES), pls_means
    )
    return {
        "repeat": repeat,
        "fold": fold_number,
        "train_pos": train_pos.astype(np.int16),
        "test_pos": test_pos.astype(np.int16),
        "test_edge_rows": table.loc[test_idx, "edge_row"].to_numpy(dtype=int),
        "raw_edge_weight": raw_edge_weight.astype(np.float32),
        "cpca_cov_projection": cpca_cov_projection.astype(np.float64),
        "pls_cov_projection": pls_cov_projection.astype(np.float64),
        "cpca_test_cov": cpca_test_cov.astype(np.float64),
        "pls_test_cov": pls_test_cov.astype(np.float64),
        "intercept": intercept,
    }


def apply_collapsed_model(
    model: dict[str, Any], edge_matrix: np.ndarray
) -> np.ndarray:
    rows = np.asarray(model["test_edge_rows"], dtype=int)
    raw = np.asarray(edge_matrix[rows], dtype=np.float64)
    score = raw @ np.asarray(model["raw_edge_weight"], dtype=float)
    score -= np.asarray(model["cpca_test_cov"]) @ np.asarray(
        model["cpca_cov_projection"]
    )
    score -= np.asarray(model["pls_test_cov"]) @ np.asarray(
        model["pls_cov_projection"]
    )
    score += float(model["intercept"])
    return np.asarray(score, dtype=float)


def build_scan_models(
    context: RunContext,
) -> tuple[list[dict[str, Any]], pd.DataFrame, np.ndarray]:
    cache_path = context.cache_dir / f"scan_fold_models__{context.signature()}.pkl"
    table, edges = cv.load_dataset(
        context.root, PRIMARY_ATLAS, PRIMARY_STRATEGY
    )
    hc_idx, patient_idx = cv.eligible_indices(table, PRIMARY_ANALYSIS)
    patient_table = (
        table.loc[patient_idx]
        .copy()
        .sort_values("subject_id")
        .reset_index(drop=False)
        .rename(columns={"index": "source_index"})
    )
    patient_idx = patient_table["source_index"].to_numpy(dtype=int)
    patient_table = patient_table.drop(columns=["source_index"])
    if cache_path.exists() and not context.args.force:
        cached = load_pickle(cache_path)
        return cached["models"], patient_table, patient_idx
    models: list[dict[str, Any]] = []
    for repeat in range(context.settings.n_repeats):
        splitter = KFold(
            n_splits=context.settings.n_splits,
            shuffle=True,
            random_state=context.settings.random_state + repeat,
        )
        for fold_number, (train_pos, test_pos) in enumerate(
            splitter.split(patient_idx), start=1
        ):
            context.log(
                f"Scan model repeat {repeat + 1}/{context.settings.n_repeats}, "
                f"fold {fold_number}/{context.settings.n_splits}"
            )
            models.append(
                collapsed_primary_fold_model(
                    context,
                    table,
                    edges,
                    hc_idx,
                    patient_idx,
                    train_pos,
                    test_pos,
                    repeat + 1,
                    fold_number,
                )
            )
    atomic_pickle(
        {
            "signature": context.signature(),
            "models": models,
            "patient_ids": patient_table["subject_id"].astype(str).tolist(),
        },
        cache_path,
    )
    return models, patient_table, patient_idx


def scores_from_scan_models(
    models: list[dict[str, Any]],
    edge_matrix: np.ndarray,
    n_subjects: int,
    n_repeats: int,
) -> np.ndarray:
    result = np.zeros(n_subjects, dtype=float)
    count = np.zeros(n_subjects, dtype=int)
    for model in models:
        test_pos = np.asarray(model["test_pos"], dtype=int)
        result[test_pos] += apply_collapsed_model(model, edge_matrix)
        count[test_pos] += 1
    if np.any(count != n_repeats):
        raise AssertionError(f"Scan model count mismatch: {np.unique(count)}")
    return result / count


def icc_2_1(matrix: np.ndarray) -> float:
    values = np.asarray(matrix, dtype=float)
    n, k = values.shape
    grand = values.mean()
    subject_mean = values.mean(axis=1)
    rater_mean = values.mean(axis=0)
    ms_subject = k * np.sum((subject_mean - grand) ** 2) / max(n - 1, 1)
    ms_rater = n * np.sum((rater_mean - grand) ** 2) / max(k - 1, 1)
    residual = values - subject_mean[:, None] - rater_mean[None, :] + grand
    ms_error = np.sum(residual**2) / max((n - 1) * (k - 1), 1)
    denominator = (
        ms_subject
        + (k - 1) * ms_error
        + k * (ms_rater - ms_error) / max(n, 1)
    )
    return float((ms_subject - ms_error) / denominator) if abs(denominator) > EPS else float("nan")


def circular_block_resample(
    timeseries: np.ndarray,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_tr = timeseries.shape[0]
    blocks = int(math.ceil(n_tr / block_length))
    starts = rng.integers(0, n_tr, size=blocks)
    indices = np.concatenate(
        [
            (start + np.arange(block_length, dtype=int)) % n_tr
            for start in starts
        ]
    )[:n_tr]
    return np.asarray(timeseries[indices], dtype=float)


def run_scan_length(
    context: RunContext,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = context.output_dir / "scan_length"
    metrics_path = out_dir / "scan_length_metrics.csv"
    scores_path = out_dir / "scan_window_subject_scores.csv"
    bootstrap_path = out_dir / "subject_score_block_bootstrap.csv"
    reliability_path = out_dir / "split_half_reliability.csv"
    paired_path = out_dir / "scan_length_paired_bootstrap.csv"
    if (
        metrics_path.exists()
        and scores_path.exists()
        and bootstrap_path.exists()
        and paired_path.exists()
        and not context.args.force
    ):
        return pd.read_csv(metrics_path), pd.read_csv(scores_path)

    window_edges = {
        name: load_or_build_window_edges(context, name, start, stop)
        for name, start, stop in WINDOWS
    }
    models, patient_base, _patient_idx = build_scan_models(context)
    table = clinical_table_for_primary(context.root, patient_base)
    score_table = table[
        ["subject_id", *BASE_COVARIATES, "SDS"]
    ].copy()
    scores: dict[str, np.ndarray] = {}
    for name, _start, _stop in WINDOWS:
        scores[name] = scores_from_scan_models(
            models,
            window_edges[name],
            len(table),
            context.settings.n_repeats,
        )
        score_table[name] = scores[name]
    atomic_write_csv(score_table, scores_path)

    full = scores["tr240_full"]
    metric_rows: list[dict[str, Any]] = []
    for name, start, stop in WINDOWS:
        score = scores[name]
        sds_r, sds_p, n = partial_corr(
            score, table["SDS"].to_numpy(float), table
        )
        full_r, full_p = stats.pearsonr(score, full)
        motion_r, motion_p, _ = partial_corr(
            score,
            table["mean_fd"].to_numpy(float),
            table,
            ("age", "female", "Education_years"),
        )
        metric_rows.append(
            {
                "window": name,
                "n_tr": stop - start,
                "start_tr_one_based": start + 1,
                "stop_tr_inclusive": stop,
                "partial_r_sds": sds_r,
                "parametric_p_sds": sds_p,
                "correlation_with_full_score": float(full_r),
                "correlation_with_full_p": float(full_p),
                "motion_partial_r": motion_r,
                "motion_p": motion_p,
                "n": n,
            }
        )
    metrics = pd.DataFrame(metric_rows)

    half_a = scores["tr120_start001"]
    half_b = scores["tr120_start121"]
    half_r, half_p = stats.pearsonr(half_a, half_b)
    icc = icc_2_1(np.column_stack([half_a, half_b]))
    spearman_brown = float(2 * half_r / (1 + half_r)) if half_r > -1 else float("nan")
    reliability = pd.DataFrame(
        [
            {
                "comparison": "first_120_vs_last_120",
                "pearson_r": float(half_r),
                "pearson_p": float(half_p),
                "icc_2_1": icc,
                "spearman_brown": spearman_brown,
                "n": len(table),
                "reliability_class": (
                    "good"
                    if icc >= 0.60
                    else "moderate"
                    if icc >= 0.40
                    else "poor"
                ),
            }
        ]
    )
    atomic_write_csv(reliability, reliability_path)

    setup = make_fl_setup(
        table, table[["SDS"]].to_numpy(float)
    )
    permutation_ids = np.arange(
        1, context.settings.n_permutations + 1, dtype=int
    )
    permuted_sds = fl_permuted_batch(setup, permutation_ids)[:, :, 0]
    observed_window_r = metrics["partial_r_sds"].to_numpy(float)
    null_r = np.column_stack(
        [
            vector_partial_r(
                np.repeat(scores[name][None, :], len(permutation_ids), axis=0),
                permuted_sds,
                table,
            )
            for name, _start, _stop in WINDOWS
        ]
    )
    max_abs = np.max(np.abs(null_r), axis=1)
    metrics["fixed_score_maxT_p"] = [
        float((1 + np.sum(max_abs >= abs(value))) / (len(max_abs) + 1))
        for value in observed_window_r
    ]
    full_index = [name for name, _start, _stop in WINDOWS].index("tr240_full")
    null_delta = null_r - null_r[:, [full_index]]
    max_abs_delta = np.max(
        np.abs(np.delete(null_delta, full_index, axis=1)), axis=1
    )
    observed_delta = observed_window_r - observed_window_r[full_index]
    metrics["delta_r_vs_full"] = observed_delta
    metrics["delta_maxT_p"] = [
        (
            1.0
            if index == full_index
            else float(
                (1 + np.sum(max_abs_delta >= abs(value)))
                / (len(max_abs_delta) + 1)
            )
        )
        for index, value in enumerate(observed_delta)
    ]
    atomic_write_csv(metrics, metrics_path)

    paired_rows: list[dict[str, Any]] = []
    paired_rng = np.random.default_rng(BOOTSTRAP_SEED + 8_000_000)
    for index, (name, start, stop) in enumerate(WINDOWS):
        if index == full_index:
            continue
        draws = np.empty(context.settings.n_bootstraps, dtype=float)
        for bootstrap in range(context.settings.n_bootstraps):
            sampled = paired_rng.integers(0, len(table), size=len(table))
            sampled_table = table.iloc[sampled].reset_index(drop=True)
            window_r, _window_p, _window_n = partial_corr(
                scores[name][sampled],
                sampled_table["SDS"].to_numpy(float),
                sampled_table,
            )
            full_boot_r, _full_boot_p, _full_boot_n = partial_corr(
                full[sampled],
                sampled_table["SDS"].to_numpy(float),
                sampled_table,
            )
            draws[bootstrap] = window_r - full_boot_r
        lower_tail = (
            np.sum(draws <= 0.0) + 1
        ) / (context.settings.n_bootstraps + 1)
        upper_tail = (
            np.sum(draws >= 0.0) + 1
        ) / (context.settings.n_bootstraps + 1)
        paired_rows.append(
            {
                "window": name,
                "n_tr": stop - start,
                "observed_delta_r_vs_full": observed_delta[index],
                "bootstrap_ci025": float(np.quantile(draws, 0.025)),
                "bootstrap_ci975": float(np.quantile(draws, 0.975)),
                "paired_bootstrap_p_two_sided": float(
                    min(1.0, 2.0 * min(lower_tail, upper_tail))
                ),
                "delta_maxT_p": float(metrics.loc[index, "delta_maxT_p"]),
                "n_bootstraps": context.settings.n_bootstraps,
                "n": len(table),
            }
        )
    atomic_write_csv(pd.DataFrame(paired_rows), paired_path)

    bootstrap_rows: list[dict[str, Any]] = []
    ts_dir = primary_timeseries_dir(context.root)
    meta = primary_edge_metadata(context.root)
    meta_lookup = {
        (str(row.group), str(row.subject_id)): int(index)
        for index, row in meta.iterrows()
    }
    models_by_subject: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(table))
    }
    for model in models:
        for local, subject_pos in enumerate(np.asarray(model["test_pos"], dtype=int)):
            sliced = dict(model)
            sliced["test_pos"] = np.asarray([subject_pos], dtype=np.int16)
            sliced["test_edge_rows"] = np.asarray([0], dtype=int)
            sliced["cpca_test_cov"] = np.asarray(model["cpca_test_cov"])[local : local + 1]
            sliced["pls_test_cov"] = np.asarray(model["pls_test_cov"])[local : local + 1]
            models_by_subject[int(subject_pos)].append(sliced)
    for subject_pos, row in table.iterrows():
        filename = (
            f"INSOMNIA_{row['subject_id']}_"
            "schaefer200_default_gsr_clean_timeseries.npy"
        )
        timeseries = np.load(ts_dir / filename)
        draws = np.empty(context.settings.n_bootstraps, dtype=float)
        for bootstrap in range(context.settings.n_bootstraps):
            rng = np.random.default_rng(
                BOOTSTRAP_SEED + 100_003 * subject_pos + bootstrap
            )
            sampled = circular_block_resample(timeseries, 10, rng)
            edge = fc_edges_from_timeseries(sampled)[None, :]
            values = [
                float(apply_collapsed_model(model, edge)[0])
                for model in models_by_subject[subject_pos]
            ]
            draws[bootstrap] = float(np.mean(values))
        bootstrap_rows.append(
            {
                "subject_id": row["subject_id"],
                "n_bootstraps": context.settings.n_bootstraps,
                "block_length_tr": 10,
                "score_mean": float(np.mean(draws)),
                "score_sd": float(np.std(draws, ddof=1)),
                "score_ci025": float(np.quantile(draws, 0.025)),
                "score_ci975": float(np.quantile(draws, 0.975)),
                "full_score": float(full[subject_pos]),
            }
        )
        if subject_pos == 0 or (subject_pos + 1) % 15 == 0:
            context.log(
                f"Block bootstrap subjects {subject_pos + 1}/{len(table)}"
            )
    atomic_write_csv(pd.DataFrame(bootstrap_rows), bootstrap_path)
    return metrics, score_table


def main() -> None:
    args = parse_args()
    context = RunContext(args)
    started = time.time()
    context.log(f"Root: {context.root}")
    context.log(f"Output: {context.output_dir}")
    context.log(f"Stage: {args.stage}; signature={context.signature()}")
    qc = input_qc(context)
    save_run_config(context, qc)

    if args.stage not in ("all", "specificity", "scan_length"):
        raise ValueError("This release covers outcome-specific and scan-length analyses.")
    if args.stage in ("all","specificity"):
        run_outcome_specificity(context)
    if args.stage in ("all","scan_length"):
        run_scan_length(context)

if __name__ == "__main__":
    main()
