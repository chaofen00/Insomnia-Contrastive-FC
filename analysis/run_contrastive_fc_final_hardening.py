#!/usr/bin/env python
"""Final inferential hardening for the contrastive FC manuscript.

This script adds three analyses without changing any existing result:

1. A sex-dependence audit using full-workflow permutation inference.
2. A model-selection-aware permutation test across the 24 previously tested
   atlas, nuisance, sample, and cPC specifications.
3. A matched cPCA ablation in the fixed primary sample, including an alpha
   path and non-contrastive PCA references.

The expensive, outcome-independent fold representations are cached. Permutation
results are written in deterministic chunks so an interrupted run can resume.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_cv_affect_validation as cv


DEFAULT_ROOT = _private_root()
DEFAULT_OUTPUT_NAME = "contrastive_fc_final_hardening"

ATLASES = ("schaefer100", "schaefer200", "schaefer400")
STRATEGIES = ("default_gsr", "no_gsr")
ANALYSES = ("main", "low_motion")
N_CPCS_VALUES = (5, 10)
AFFECT_PHENOTYPES = ("SAS", "SDS", "HAMA")
BASE_COVARIATES = ("age", "female", "Education_years", "mean_fd")
WITHIN_SEX_COVARIATES = ("age", "Education_years", "mean_fd")

PRIMARY_ATLAS = "schaefer200"
PRIMARY_STRATEGY = "default_gsr"
PRIMARY_ANALYSIS = "low_motion"
PRIMARY_N_CPCS = 10
PRIMARY_CONFIG_ID = (
    f"{PRIMARY_ATLAS}__{PRIMARY_STRATEGY}__{PRIMARY_ANALYSIS}"
    f"__cpc{PRIMARY_N_CPCS:02d}"
)

DEFAULT_N_REPEATS = 20
DEFAULT_N_SPLITS = 5
DEFAULT_N_POOLED_PCS = 100
DEFAULT_N_PERMUTATIONS = 1000
DEFAULT_N_BOOTSTRAPS = 5000
DEFAULT_CHUNK_SIZE = 25
DEFAULT_RANDOM_STATE = 20260504
PERMUTATION_SEED = 20260723
BOOTSTRAP_SEED = 20260724

ABLATION_ALPHAS = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0)
ABLATION_MODEL_ORDER = (
    "pooled_pca",
    "cpca_alpha_0",
    "cpca_alpha_0p1",
    "cpca_alpha_0p5",
    "cpca_alpha_1",
    "cpca_alpha_2",
    "cpca_alpha_5",
)

CACHE_VERSION = 2
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run final hardening analyses for the contrastive FC manuscript."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--stage",
        choices=("all", "cache", "selection", "sex", "ablation", "report"),
        default="all",
    )
    parser.add_argument(
        "--n-permutations", type=int, default=DEFAULT_N_PERMUTATIONS
    )
    parser.add_argument("--n-bootstraps", type=int, default=DEFAULT_N_BOOTSTRAPS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--n-pooled-pcs", type=int, default=DEFAULT_N_POOLED_PCS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Rebuild fold-representation caches even when compatible caches exist.",
    )
    return parser.parse_args()


class RunContext:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = args.root.resolve()
        self.output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else self.root / "derivatives" / DEFAULT_OUTPUT_NAME
        )
        self.cache_dir = self.output_dir / "cache"
        self.chunk_dir = self.output_dir / "chunks"
        self.log_path = self.output_dir / "run.log"
        for path in (self.output_dir, self.cache_dir, self.chunk_dir):
            path.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def run_signature(context: RunContext) -> str:
    """Return a stable signature for resumable permutation chunks."""
    return (
        f"v{CACHE_VERSION}"
        f"_r{context.args.n_repeats}"
        f"_k{context.args.n_splits}"
        f"_pc{context.args.n_pooled_pcs}"
        f"_rs{context.args.random_state}"
        f"_ps{PERMUTATION_SEED}"
    )


def matches_original_cv_settings(context: RunContext) -> bool:
    """Whether recomputed scores should match the prior production CV table."""
    return (
        context.args.n_repeats == DEFAULT_N_REPEATS
        and context.args.n_splits == DEFAULT_N_SPLITS
        and context.args.n_pooled_pcs == DEFAULT_N_POOLED_PCS
        and context.args.random_state == DEFAULT_RANDOM_STATE
    )


def bh_fdr(values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(values), dtype=float)
    result = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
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


def config_id(
    atlas: str, strategy: str, analysis: str, n_cpcs: int | None = None
) -> str:
    stem = f"{atlas}__{strategy}__{analysis}"
    return stem if n_cpcs is None else f"{stem}__cpc{n_cpcs:02d}"


def alpha_model_id(alpha: float) -> str:
    text = f"{alpha:g}".replace(".", "p")
    return f"cpca_alpha_{text}"


def zscore_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = float(np.nanstd(values, ddof=1))
    if not np.isfinite(sd) or sd < EPS:
        sd = 1.0
    return (values - float(np.nanmean(values))) / sd


def covariate_design(
    table: pd.DataFrame, covariates: Iterable[str]
) -> np.ndarray:
    columns = [np.ones(len(table), dtype=float)]
    for name in covariates:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)
        if name == "female":
            columns.append(values)
        else:
            columns.append(values - float(np.mean(values)))
    return np.column_stack(columns)


def residual_maker(design: np.ndarray) -> np.ndarray:
    return np.eye(design.shape[0], dtype=float) - design @ np.linalg.pinv(design)


def partial_corr_arrays(
    x: np.ndarray,
    y: np.ndarray,
    table: pd.DataFrame,
    covariates: Iterable[str],
) -> tuple[float, float, int, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    design = covariate_design(table, covariates)
    rank = int(np.linalg.matrix_rank(design))
    maker = residual_maker(design)
    xr = maker @ x
    yr = maker @ y
    denominator = math.sqrt(float(xr @ xr) * float(yr @ yr))
    if denominator < EPS:
        return np.nan, np.nan, len(table), rank
    r = float((xr @ yr) / denominator)
    # With an intercept and k covariates, rank = k + 1 and the partial
    # correlation test has n - k - 2 = n - rank - 1 degrees of freedom.
    dfree = len(table) - rank - 1
    if dfree <= 0:
        return r, np.nan, len(table), rank
    t_value = r * math.sqrt(dfree / max(1.0 - r * r, EPS))
    p_value = float(2.0 * stats.t.sf(abs(t_value), dfree))
    return r, p_value, len(table), rank


def partial_corr_batch(
    scores: np.ndarray,
    outcomes: np.ndarray,
    table: pd.DataFrame,
    covariates: Iterable[str],
) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    if scores.ndim == 1:
        scores = scores[None, :]
    if outcomes.ndim == 1:
        outcomes = outcomes[None, :]
    if scores.shape != outcomes.shape:
        raise ValueError(
            f"Batch score/outcome shape mismatch: {scores.shape} vs {outcomes.shape}"
        )
    maker = residual_maker(covariate_design(table, covariates))
    score_resid = scores @ maker
    outcome_resid = outcomes @ maker
    numerator = np.sum(score_resid * outcome_resid, axis=1)
    denominator = np.sqrt(
        np.sum(score_resid**2, axis=1) * np.sum(outcome_resid**2, axis=1)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(scores.shape[0], np.nan, dtype=float),
        where=denominator > EPS,
    )


def hc3_interaction(
    score: np.ndarray, outcome: np.ndarray, table: pd.DataFrame
) -> dict[str, float]:
    score_z = zscore_vector(score)
    outcome_z = zscore_vector(outcome)
    female = pd.to_numeric(table["female"], errors="coerce").to_numpy(dtype=float)
    age = zscore_vector(
        pd.to_numeric(table["age"], errors="coerce").to_numpy(dtype=float)
    )
    education = zscore_vector(
        pd.to_numeric(
            table["Education_years"], errors="coerce"
        ).to_numpy(dtype=float)
    )
    motion = zscore_vector(
        pd.to_numeric(table["mean_fd"], errors="coerce").to_numpy(dtype=float)
    )
    design = np.column_stack(
        [
            np.ones(len(table), dtype=float),
            score_z,
            female,
            score_z * female,
            age,
            education,
            motion,
        ]
    )
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ design.T @ outcome_z
    fitted = design @ beta
    residual = outcome_z - fitted
    leverage = np.sum((design @ xtx_inv) * design, axis=1)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
    meat = design.T @ ((adjusted**2)[:, None] * design)
    covariance = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    index = 3
    t_value = float(beta[index] / se[index]) if se[index] > EPS else np.nan
    dfree = len(table) - design.shape[1]
    p_value = (
        float(2.0 * stats.t.sf(abs(t_value), dfree))
        if np.isfinite(t_value) and dfree > 0
        else np.nan
    )
    return {
        "interaction_beta": float(beta[index]),
        "interaction_se_hc3": float(se[index]),
        "interaction_t_hc3": t_value,
        "interaction_p_hc3": p_value,
        "male_slope_standardized": float(beta[1]),
        "female_slope_standardized": float(beta[1] + beta[index]),
        "n": int(len(table)),
        "n_male": int(np.sum(female == 0)),
        "n_female": int(np.sum(female == 1)),
    }


def interaction_beta_batch(
    scores: np.ndarray, outcomes: np.ndarray, table: pd.DataFrame
) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    values = np.empty(scores.shape[0], dtype=float)
    for index in range(scores.shape[0]):
        values[index] = hc3_interaction(
            scores[index], outcomes[index], table
        )["interaction_beta"]
    return values


def eligible_indices(
    table: pd.DataFrame,
    analysis: str,
    sex_value: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    hc_ok = table[["age", "female", "mean_fd"]].notna().all(axis=1)
    patient_ok = table[
        ["age", "female", "Education_years", "mean_fd", *AFFECT_PHENOTYPES]
    ].notna().all(axis=1)
    if analysis == "low_motion":
        motion = pd.to_numeric(table["mean_fd"], errors="coerce")
        hc_ok &= motion.le(0.30)
        patient_ok &= motion.le(0.30)
    if sex_value is not None:
        female = pd.to_numeric(table["female"], errors="coerce")
        hc_ok &= female.eq(sex_value)
        patient_ok &= female.eq(sex_value)
    hc = table.index[table["group"].eq("HC") & hc_ok].to_numpy(dtype=int)
    patients = table.index[
        table["group"].eq("INSOMNIA") & patient_ok
    ].to_numpy(dtype=int)
    return np.sort(hc), np.sort(patients)


def cache_path(
    context: RunContext,
    atlas: str,
    strategy: str,
    analysis: str,
    sex_value: int | None = None,
) -> Path:
    suffix = "" if sex_value is None else f"__sex{sex_value}"
    return (
        context.cache_dir
        / f"fold_features__{config_id(atlas, strategy, analysis)}{suffix}.pkl"
    )


def cache_metadata(
    context: RunContext,
    atlas: str,
    strategy: str,
    analysis: str,
    sex_value: int | None,
    pls_covariates: Iterable[str],
) -> dict[str, Any]:
    return {
        "cache_version": CACHE_VERSION,
        "atlas": atlas,
        "strategy": strategy,
        "analysis": analysis,
        "sex_value": sex_value,
        "n_repeats": context.args.n_repeats,
        "n_splits": context.args.n_splits,
        "n_pooled_pcs": context.args.n_pooled_pcs,
        "random_state": context.args.random_state,
        "pls_covariates": list(pls_covariates),
    }


def load_cache_if_compatible(
    path: Path, expected_metadata: dict[str, Any]
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as error:
        warnings.warn(f"Ignoring unreadable cache {path}: {error}")
        return None
    if payload.get("metadata") != expected_metadata:
        return None
    return payload


def build_base_cache(
    context: RunContext,
    atlas: str,
    strategy: str,
    analysis: str,
    sex_value: int | None = None,
) -> dict[str, Any]:
    pls_covariates = (
        WITHIN_SEX_COVARIATES if sex_value is not None else BASE_COVARIATES
    )
    metadata = cache_metadata(
        context,
        atlas,
        strategy,
        analysis,
        sex_value,
        pls_covariates,
    )
    path = cache_path(context, atlas, strategy, analysis, sex_value)
    if not context.args.force_cache:
        existing = load_cache_if_compatible(path, metadata)
        if existing is not None:
            context.log(f"Loading compatible cache: {path.name}")
            return existing

    context.log(
        "Building fold cache: "
        f"{atlas}/{strategy}/{analysis}/sex={sex_value}"
    )
    table, edges = cv.load_dataset(context.root, atlas, strategy)
    hc_indices, patient_indices = eligible_indices(
        table, analysis, sex_value=sex_value
    )
    if len(patient_indices) < context.args.n_splits * 3:
        raise ValueError(
            f"Too few patients for {atlas}/{strategy}/{analysis}/sex={sex_value}: "
            f"{len(patient_indices)}"
        )
    patient_table = (
        table.loc[patient_indices]
        .copy()
        .sort_values("subject_id")
        .reset_index(drop=False)
        .rename(columns={"index": "source_index"})
    )
    patient_indices = patient_table["source_index"].to_numpy(dtype=int)
    patient_table = patient_table.drop(columns=["source_index"])

    folds: list[dict[str, Any]] = []
    for repeat in range(context.args.n_repeats):
        splitter = KFold(
            n_splits=context.args.n_splits,
            shuffle=True,
            random_state=context.args.random_state + repeat,
        )
        for fold_number, (train_pos, test_pos) in enumerate(
            splitter.split(patient_indices), start=1
        ):
            train_indices = patient_indices[train_pos]
            test_indices = patient_indices[test_pos]
            train_cpcs, test_cpcs = cv.fit_cpca_project(
                df=table,
                edges=edges,
                hc_idx=hc_indices,
                train_patient_idx=train_indices,
                test_patient_idx=test_indices,
                n_pooled_pcs=context.args.n_pooled_pcs,
                random_state=(
                    context.args.random_state + 1000 * repeat + fold_number
                ),
            )
            train_table = table.loc[train_indices].reset_index(drop=True)
            test_table = table.loc[test_indices].reset_index(drop=True)
            x_train_z, x_test_z = cv.residualize_train_apply(
                train_cpcs[:, : max(N_CPCS_VALUES)],
                test_cpcs[:, : max(N_CPCS_VALUES)],
                train_table,
                test_table,
                list(pls_covariates),
            )
            cov_train, _ = cv.covariate_matrix_apply(
                train_table, list(pls_covariates)
            )
            folds.append(
                {
                    "repeat": repeat + 1,
                    "fold": fold_number,
                    "train_pos": np.asarray(train_pos, dtype=np.int16),
                    "test_pos": np.asarray(test_pos, dtype=np.int16),
                    "x_train_z10": np.asarray(x_train_z, dtype=np.float32),
                    "x_test_z10": np.asarray(x_test_z, dtype=np.float32),
                    "cov_train": np.asarray(cov_train, dtype=np.float64),
                }
            )
        if repeat == 0 or (repeat + 1) % 5 == 0:
            context.log(
                f"  {atlas}/{strategy}/{analysis}/sex={sex_value}: "
                f"repeat {repeat + 1}/{context.args.n_repeats}"
            )

    payload = {
        "metadata": metadata,
        "patient_table": patient_table,
        "n_hc": int(len(hc_indices)),
        "n_patients": int(len(patient_indices)),
        "folds": folds,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    context.log(
        f"Saved cache: {path.name} "
        f"(HC={len(hc_indices)}, INSOMNIA={len(patient_indices)})"
    )
    return payload


def all_base_specs() -> list[tuple[str, str, str]]:
    return [
        (atlas, strategy, analysis)
        for atlas in ATLASES
        for strategy in STRATEGIES
        for analysis in ANALYSES
    ]


def load_or_build_selection_caches(
    context: RunContext,
) -> dict[str, dict[str, Any]]:
    caches: dict[str, dict[str, Any]] = {}
    for atlas, strategy, analysis in all_base_specs():
        key = config_id(atlas, strategy, analysis)
        caches[key] = build_base_cache(
            context, atlas, strategy, analysis, sex_value=None
        )
    verify_subject_sets(caches)
    return caches


def verify_subject_sets(caches: dict[str, dict[str, Any]]) -> None:
    expected: dict[str, list[str]] = {}
    for payload in caches.values():
        analysis = str(payload["metadata"]["analysis"])
        ids = payload["patient_table"]["subject_id"].astype(str).tolist()
        if analysis not in expected:
            expected[analysis] = ids
        elif ids != expected[analysis]:
            raise AssertionError(
                f"Subject order differs across {analysis} caches."
            )
    if not set(expected).issuperset({"main", "low_motion"}):
        raise AssertionError("Both main and low_motion subject sets are required.")
    if not set(expected["low_motion"]).issubset(expected["main"]):
        raise AssertionError("Low-motion sample is not nested in the main sample.")


def y_residual_setup(
    patient_table: pd.DataFrame,
    covariates: Iterable[str],
) -> dict[str, Any]:
    table = patient_table.reset_index(drop=True).copy()
    y = table[list(AFFECT_PHENOTYPES)].to_numpy(dtype=float)
    design = covariate_design(table, covariates)
    beta = np.linalg.pinv(design) @ y
    fitted = design @ beta
    residual = y - fitted
    return {
        "table": table,
        "raw": y,
        "fitted": fitted,
        "residual": residual,
        "id_to_pos": {
            str(subject): index
            for index, subject in enumerate(table["subject_id"].astype(str))
        },
    }


def donor_maps_for_chunk(
    main_ids: list[str],
    low_ids: list[str],
    permutation_indices: np.ndarray,
) -> list[dict[str, str]]:
    low_set = set(low_ids)
    high_ids = [subject for subject in main_ids if subject not in low_set]
    mappings: list[dict[str, str]] = []
    for permutation_index in permutation_indices:
        rng = np.random.default_rng(
            PERMUTATION_SEED + 1_000_003 * int(permutation_index)
        )
        low_donors = rng.permutation(low_ids)
        high_donors = rng.permutation(high_ids)
        mapping = {
            subject: str(donor)
            for subject, donor in zip(low_ids, low_donors)
        }
        mapping.update(
            {
                subject: str(donor)
                for subject, donor in zip(high_ids, high_donors)
            }
        )
        mappings.append(mapping)
    return mappings


def permuted_y_batch(
    setup: dict[str, Any], donor_maps: list[dict[str, str]]
) -> np.ndarray:
    table = setup["table"]
    ids = table["subject_id"].astype(str).tolist()
    id_to_pos = setup["id_to_pos"]
    result = np.empty(
        (len(donor_maps), len(table), len(AFFECT_PHENOTYPES)), dtype=float
    )
    for permutation_position, mapping in enumerate(donor_maps):
        donor_positions = np.asarray(
            [id_to_pos[mapping[subject]] for subject in ids], dtype=int
        )
        result[permutation_position] = (
            setup["fitted"] + setup["residual"][donor_positions]
        )
    return result


def residualize_y_train_batch(
    y_train_batch: np.ndarray, cov_train: np.ndarray
) -> np.ndarray:
    maker = residual_maker(cov_train)
    residual = np.einsum("ij,pjk->pik", maker, y_train_batch, optimize=True)
    mean = np.mean(residual, axis=1, keepdims=True)
    sd = np.std(residual, axis=1, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < EPS)] = 1.0
    return (residual - mean) / sd


def pls1_test_scores_batch(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train_z_batch: np.ndarray,
) -> np.ndarray:
    x_train = np.asarray(x_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    x_centered = x_train - x_mean
    y_centered = y_train_z_batch - np.mean(
        y_train_z_batch, axis=1, keepdims=True
    )
    cross_covariance = np.einsum(
        "ni,pnj->pij", x_centered, y_centered, optimize=True
    )
    u, _singular_values, vh = np.linalg.svd(
        cross_covariance, full_matrices=False
    )
    x_weight = u[:, :, 0]
    test_centered = x_test - x_mean
    scores = np.einsum(
        "nd,pd->pn", test_centered, x_weight, optimize=True
    )
    sds_index = AFFECT_PHENOTYPES.index("SDS")
    sign = np.sign(vh[:, 0, sds_index])
    sign[sign == 0] = 1.0
    return scores * sign[:, None]


def predict_scores_batch(
    payload: dict[str, Any],
    y_batch: np.ndarray,
    n_cpcs: int,
) -> np.ndarray:
    n_draws = y_batch.shape[0]
    n_subjects = len(payload["patient_table"])
    score_sum = np.zeros((n_draws, n_subjects), dtype=float)
    test_counts = np.zeros(n_subjects, dtype=int)
    for fold in payload["folds"]:
        train_pos = np.asarray(fold["train_pos"], dtype=int)
        test_pos = np.asarray(fold["test_pos"], dtype=int)
        y_train_z = residualize_y_train_batch(
            y_batch[:, train_pos, :], fold["cov_train"]
        )
        fold_scores = pls1_test_scores_batch(
            fold["x_train_z10"][:, :n_cpcs],
            fold["x_test_z10"][:, :n_cpcs],
            y_train_z,
        )
        score_sum[:, test_pos] += fold_scores
        test_counts[test_pos] += 1
    if np.any(test_counts != int(payload["metadata"]["n_repeats"])):
        raise AssertionError("Unexpected held-out test count in fold cache.")
    return score_sum / test_counts[None, :]


def source_cv_table(context: RunContext) -> pd.DataFrame:
    path = (
        context.root
        / "derivatives"
        / "contrastive_fc_pls_cv"
        / "all_cv_ensemble_partial_correlations.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    return table.loc[table["phenotype"].eq("SDS")].copy()


def compute_observed_selection(
    context: RunContext, caches: dict[str, dict[str, Any]]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    source = source_cv_table(context)
    rows: list[dict[str, Any]] = []
    scores_by_config: dict[str, np.ndarray] = {}
    for base_key, payload in caches.items():
        table = payload["patient_table"].reset_index(drop=True)
        y_actual = table[list(AFFECT_PHENOTYPES)].to_numpy(dtype=float)[None, :, :]
        for n_cpcs in N_CPCS_VALUES:
            full_id = f"{base_key}__cpc{n_cpcs:02d}"
            scores = predict_scores_batch(payload, y_actual, n_cpcs)[0]
            scores_by_config[full_id] = scores
            r, p, n, rank = partial_corr_arrays(
                scores,
                table["SDS"].to_numpy(dtype=float),
                table,
                BASE_COVARIATES,
            )
            interaction = hc3_interaction(
                scores, table["SDS"].to_numpy(dtype=float), table
            )
            female_mask = table["female"].eq(1).to_numpy()
            male_mask = table["female"].eq(0).to_numpy()
            female_r, female_p, female_n, _ = partial_corr_arrays(
                scores[female_mask],
                table.loc[female_mask, "SDS"].to_numpy(dtype=float),
                table.loc[female_mask].reset_index(drop=True),
                WITHIN_SEX_COVARIATES,
            )
            male_r, male_p, male_n, _ = partial_corr_arrays(
                scores[male_mask],
                table.loc[male_mask, "SDS"].to_numpy(dtype=float),
                table.loc[male_mask].reset_index(drop=True),
                WITHIN_SEX_COVARIATES,
            )
            atlas, strategy, analysis = base_key.split("__")
            source_row = source.loc[
                source["atlas"].eq(atlas)
                & source["strategy"].eq(strategy)
                & source["analysis"].eq(analysis)
                & pd.to_numeric(source["n_cpcs"], errors="coerce").eq(n_cpcs)
            ]
            source_r = (
                float(source_row.iloc[0]["ensemble_heldout_partial_r"])
                if len(source_row) == 1
                else np.nan
            )
            if (
                matches_original_cv_settings(context)
                and np.isfinite(source_r)
                and abs(r - source_r) > 0.005
            ):
                raise AssertionError(
                    f"Recomputed r mismatch for {full_id}: {r} vs {source_r}"
                )
            rows.append(
                {
                    "config_id": full_id,
                    "atlas": atlas,
                    "strategy": strategy,
                    "analysis": analysis,
                    "n_cpcs": n_cpcs,
                    "partial_r_sds": r,
                    "parametric_p_sds": p,
                    "n": n,
                    "covariate_rank": rank,
                    "source_partial_r_sds": source_r,
                    "absolute_source_r_difference": (
                        abs(r - source_r) if np.isfinite(source_r) else np.nan
                    ),
                    **interaction,
                    "male_partial_r": male_r,
                    "male_p": male_p,
                    "male_n": male_n,
                    "female_partial_r": female_r,
                    "female_p": female_p,
                    "female_n": female_n,
                }
            )
    observed = pd.DataFrame(rows).sort_values(
        ["analysis", "atlas", "strategy", "n_cpcs"]
    )
    observed.to_csv(
        context.output_dir / "selection_observed_24_models.csv", index=False
    )
    return observed, scores_by_config


def chunk_ranges(n_permutations: int, chunk_size: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + chunk_size - 1, n_permutations))
        for start in range(1, n_permutations + 1, chunk_size)
    ]


def selection_chunk_paths(
    context: RunContext, start: int, end: int
) -> tuple[Path, Path]:
    stem = f"{run_signature(context)}__{start:05d}_{end:05d}"
    return (
        context.chunk_dir / f"selection_models__{stem}.csv",
        context.chunk_dir / f"selection_global__{stem}.csv",
    )


def run_selection_permutations(
    context: RunContext,
    caches: dict[str, dict[str, Any]],
    observed: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    representative = {
        analysis: next(
            payload
            for payload in caches.values()
            if payload["metadata"]["analysis"] == analysis
        )
        for analysis in ANALYSES
    }
    setups = {
        analysis: y_residual_setup(
            representative[analysis]["patient_table"], BASE_COVARIATES
        )
        for analysis in ANALYSES
    }
    main_ids = (
        setups["main"]["table"]["subject_id"].astype(str).tolist()
    )
    low_ids = (
        setups["low_motion"]["table"]["subject_id"].astype(str).tolist()
    )
    observed_map = observed.set_index("config_id")["partial_r_sds"].to_dict()

    for start, end in chunk_ranges(
        context.args.n_permutations, context.args.chunk_size
    ):
        model_path, global_path = selection_chunk_paths(
            context, start, end
        )
        if model_path.exists() and global_path.exists():
            context.log(
                f"Skipping completed selection permutation chunk {start}-{end}"
            )
            continue
        indices = np.arange(start, end + 1, dtype=int)
        donor_maps = donor_maps_for_chunk(main_ids, low_ids, indices)
        y_batches = {
            analysis: permuted_y_batch(setups[analysis], donor_maps)
            for analysis in ANALYSES
        }
        model_rows: list[dict[str, Any]] = []
        per_config_r: dict[str, np.ndarray] = {}
        for base_key, payload in caches.items():
            analysis = str(payload["metadata"]["analysis"])
            table = payload["patient_table"].reset_index(drop=True)
            y_batch = y_batches[analysis]
            sds_batch = y_batch[:, :, AFFECT_PHENOTYPES.index("SDS")]
            for n_cpcs in N_CPCS_VALUES:
                full_id = f"{base_key}__cpc{n_cpcs:02d}"
                scores = predict_scores_batch(payload, y_batch, n_cpcs)
                r_values = partial_corr_batch(
                    scores, sds_batch, table, BASE_COVARIATES
                )
                interaction_values = interaction_beta_batch(
                    scores, sds_batch, table
                )
                per_config_r[full_id] = r_values
                for row_index, permutation_index in enumerate(indices):
                    model_rows.append(
                        {
                            "permutation": int(permutation_index),
                            "config_id": full_id,
                            "partial_r_sds": float(r_values[row_index]),
                            "interaction_beta": float(
                                interaction_values[row_index]
                            ),
                        }
                    )
        r_matrix = np.column_stack(
            [per_config_r[key] for key in sorted(per_config_r)]
        )
        sorted_ids = sorted(per_config_r)
        primary_column = sorted_ids.index(PRIMARY_CONFIG_ID)
        global_rows = []
        for row_index, permutation_index in enumerate(indices):
            row_values = r_matrix[row_index]
            global_rows.append(
                {
                    "permutation": int(permutation_index),
                    "mean_r_24": float(np.mean(row_values)),
                    "median_r_24": float(np.median(row_values)),
                    "max_r_24": float(np.max(row_values)),
                    "min_r_24": float(np.min(row_values)),
                    "n_positive_24": int(np.sum(row_values > 0)),
                    "primary_r": float(row_values[primary_column]),
                    "observed_primary_r_reference": float(
                        observed_map[PRIMARY_CONFIG_ID]
                    ),
                }
            )
        pd.DataFrame(model_rows).to_csv(model_path, index=False)
        pd.DataFrame(global_rows).to_csv(global_path, index=False)
        context.log(f"Completed selection permutation chunk {start}-{end}")

    signature = run_signature(context)
    model_files = sorted(
        context.chunk_dir.glob(f"selection_models__{signature}__*.csv")
    )
    global_files = sorted(
        context.chunk_dir.glob(f"selection_global__{signature}__*.csv")
    )
    model_null = pd.concat(
        [pd.read_csv(path) for path in model_files], ignore_index=True
    )
    global_null = pd.concat(
        [pd.read_csv(path) for path in global_files], ignore_index=True
    )
    model_null = model_null.loc[
        model_null["permutation"].le(context.args.n_permutations)
    ].copy()
    global_null = global_null.loc[
        global_null["permutation"].le(context.args.n_permutations)
    ].copy()
    expected_model_rows = context.args.n_permutations * 24
    if len(model_null) != expected_model_rows:
        raise AssertionError(
            f"Expected {expected_model_rows} model null rows, got {len(model_null)}"
        )
    if len(global_null) != context.args.n_permutations:
        raise AssertionError(
            f"Expected {context.args.n_permutations} global null rows, "
            f"got {len(global_null)}"
        )
    model_null.to_csv(
        context.output_dir / "selection_permutation_models_long.csv",
        index=False,
    )
    global_null.to_csv(
        context.output_dir / "selection_permutation_global.csv", index=False
    )
    return model_null, global_null


def empirical_p(
    null: np.ndarray, observed: float, alternative: str = "greater"
) -> float:
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if alternative == "greater":
        count = np.sum(null >= observed - 1e-15)
    elif alternative == "two-sided":
        count = np.sum(np.abs(null) >= abs(observed) - 1e-15)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")
    return float((count + 1) / (len(null) + 1))


def summarize_selection_inference(
    context: RunContext,
    observed: pd.DataFrame,
    model_null: pd.DataFrame,
    global_null: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_index = observed.set_index("config_id")
    primary_r = float(observed_index.loc[PRIMARY_CONFIG_ID, "partial_r_sds"])
    best_id = str(
        observed.sort_values("partial_r_sds", ascending=False)
        .iloc[0]["config_id"]
    )
    best_r = float(observed_index.loc[best_id, "partial_r_sds"])
    observed_values = observed["partial_r_sds"].to_numpy(dtype=float)
    rows = [
        {
            "test": "fixed_primary_full_workflow",
            "observed_statistic": primary_r,
            "null_statistic": "primary_r",
            "empirical_p_one_sided": empirical_p(
                global_null["primary_r"].to_numpy(dtype=float),
                primary_r,
                "greater",
            ),
            "empirical_p_two_sided": empirical_p(
                global_null["primary_r"].to_numpy(dtype=float),
                primary_r,
                "two-sided",
            ),
            "selected_config": PRIMARY_CONFIG_ID,
        },
        {
            "test": "search_adjusted_best_of_24",
            "observed_statistic": best_r,
            "null_statistic": "max_r_24",
            "empirical_p_one_sided": empirical_p(
                global_null["max_r_24"].to_numpy(dtype=float),
                best_r,
                "greater",
            ),
            "empirical_p_two_sided": np.nan,
            "selected_config": best_id,
        },
        {
            "test": "primary_compared_with_search_max_null",
            "observed_statistic": primary_r,
            "null_statistic": "max_r_24",
            "empirical_p_one_sided": empirical_p(
                global_null["max_r_24"].to_numpy(dtype=float),
                primary_r,
                "greater",
            ),
            "empirical_p_two_sided": np.nan,
            "selected_config": PRIMARY_CONFIG_ID,
        },
        {
            "test": "omnibus_mean_direction_24",
            "observed_statistic": float(np.mean(observed_values)),
            "null_statistic": "mean_r_24",
            "empirical_p_one_sided": empirical_p(
                global_null["mean_r_24"].to_numpy(dtype=float),
                float(np.mean(observed_values)),
                "greater",
            ),
            "empirical_p_two_sided": np.nan,
            "selected_config": "all_24",
        },
        {
            "test": "omnibus_median_direction_24",
            "observed_statistic": float(np.median(observed_values)),
            "null_statistic": "median_r_24",
            "empirical_p_one_sided": empirical_p(
                global_null["median_r_24"].to_numpy(dtype=float),
                float(np.median(observed_values)),
                "greater",
            ),
            "empirical_p_two_sided": np.nan,
            "selected_config": "all_24",
        },
        {
            "test": "all_24_positive",
            "observed_statistic": int(np.sum(observed_values > 0)),
            "null_statistic": "n_positive_24",
            "empirical_p_one_sided": empirical_p(
                global_null["n_positive_24"].to_numpy(dtype=float),
                float(np.sum(observed_values > 0)),
                "greater",
            ),
            "empirical_p_two_sided": np.nan,
            "selected_config": "all_24",
        },
    ]
    inference = pd.DataFrame(rows)
    inference.to_csv(
        context.output_dir / "selection_adjusted_inference.csv", index=False
    )

    sex_rows = []
    for row in observed.itertuples(index=False):
        null_values = model_null.loc[
            model_null["config_id"].eq(row.config_id), "interaction_beta"
        ].to_numpy(dtype=float)
        sex_rows.append(
            {
                "config_id": row.config_id,
                "atlas": row.atlas,
                "strategy": row.strategy,
                "analysis": row.analysis,
                "n_cpcs": row.n_cpcs,
                "interaction_beta": row.interaction_beta,
                "interaction_se_hc3": row.interaction_se_hc3,
                "interaction_p_hc3": row.interaction_p_hc3,
                "interaction_permutation_p_two_sided": empirical_p(
                    null_values, row.interaction_beta, "two-sided"
                ),
                "male_slope_standardized": row.male_slope_standardized,
                "female_slope_standardized": row.female_slope_standardized,
                "male_partial_r": row.male_partial_r,
                "male_p": row.male_p,
                "male_n": row.male_n,
                "female_partial_r": row.female_partial_r,
                "female_p": row.female_p,
                "female_n": row.female_n,
                "n": row.n,
            }
        )
    sex = pd.DataFrame(sex_rows)
    sex["interaction_q_24"] = bh_fdr(
        sex["interaction_permutation_p_two_sided"]
    )
    sex.to_csv(
        context.output_dir / "sex_interaction_full_workflow_24_models.csv",
        index=False,
    )
    return inference, sex


def equal_n_sex_subsampling(
    context: RunContext,
    primary_payload: dict[str, Any],
    primary_scores: np.ndarray,
) -> pd.DataFrame:
    table = primary_payload["patient_table"].reset_index(drop=True)
    female_mask = table["female"].eq(1).to_numpy()
    male_mask = table["female"].eq(0).to_numpy()
    male_table = table.loc[male_mask].reset_index(drop=True)
    female_table = table.loc[female_mask].reset_index(drop=True)
    male_scores = primary_scores[male_mask]
    female_scores = primary_scores[female_mask]
    male_outcome = male_table["SDS"].to_numpy(dtype=float)
    female_outcome = female_table["SDS"].to_numpy(dtype=float)
    male_r, male_p, male_n, _ = partial_corr_arrays(
        male_scores,
        male_outcome,
        male_table,
        WITHIN_SEX_COVARIATES,
    )
    if len(female_table) < male_n:
        raise ValueError("Female sample is smaller than male sample.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for iteration in range(1, context.args.n_bootstraps + 1):
        selected = rng.choice(len(female_table), size=male_n, replace=False)
        selected_table = female_table.iloc[selected].reset_index(drop=True)
        r_value, _p, _n, _rank = partial_corr_arrays(
            female_scores[selected],
            female_outcome[selected],
            selected_table,
            WITHIN_SEX_COVARIATES,
        )
        rows.append(
            {
                "iteration": iteration,
                "female_equal_n_partial_r": r_value,
                "male_partial_r_reference": male_r,
                "male_n": male_n,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        context.output_dir / "sex_equal_n_female_subsampling.csv", index=False
    )
    summary = pd.DataFrame(
        [
            {
                "male_partial_r": male_r,
                "male_parametric_p": male_p,
                "male_n": male_n,
                "female_full_n": len(female_table),
                "female_equal_n_mean_r": float(
                    result["female_equal_n_partial_r"].mean()
                ),
                "female_equal_n_ci025": float(
                    result["female_equal_n_partial_r"].quantile(0.025)
                ),
                "female_equal_n_ci975": float(
                    result["female_equal_n_partial_r"].quantile(0.975)
                ),
                "proportion_female_subsamples_ge_male_r": float(
                    np.mean(result["female_equal_n_partial_r"] >= male_r)
                ),
                "n_subsamples": int(len(result)),
            }
        ]
    )
    summary.to_csv(
        context.output_dir / "sex_equal_n_subsampling_summary.csv", index=False
    )
    return summary


def run_sex_specific_retrained_models(
    context: RunContext,
) -> pd.DataFrame:
    rows = []
    for sex_value, label in ((0, "male"), (1, "female")):
        payload = build_base_cache(
            context,
            PRIMARY_ATLAS,
            PRIMARY_STRATEGY,
            PRIMARY_ANALYSIS,
            sex_value=sex_value,
        )
        table = payload["patient_table"].reset_index(drop=True)
        setup = y_residual_setup(table, WITHIN_SEX_COVARIATES)
        observed_scores = predict_scores_batch(
            payload, setup["raw"][None, :, :], PRIMARY_N_CPCS
        )[0]
        observed_r, observed_p, n, _ = partial_corr_arrays(
            observed_scores,
            table["SDS"].to_numpy(dtype=float),
            table,
            WITHIN_SEX_COVARIATES,
        )
        null_values = []
        ids = table["subject_id"].astype(str).tolist()
        for start, end in chunk_ranges(
            context.args.n_permutations, context.args.chunk_size
        ):
            indices = np.arange(start, end + 1, dtype=int)
            donor_maps = []
            for permutation_index in indices:
                rng = np.random.default_rng(
                    PERMUTATION_SEED
                    + 7_000_001 * (sex_value + 1)
                    + 1_000_003 * int(permutation_index)
                )
                donors = rng.permutation(ids)
                donor_maps.append(
                    {
                        subject: str(donor)
                        for subject, donor in zip(ids, donors)
                    }
                )
            y_batch = permuted_y_batch(setup, donor_maps)
            scores = predict_scores_batch(
                payload, y_batch, PRIMARY_N_CPCS
            )
            null_values.extend(
                partial_corr_batch(
                    scores,
                    y_batch[:, :, AFFECT_PHENOTYPES.index("SDS")],
                    table,
                    WITHIN_SEX_COVARIATES,
                ).tolist()
            )
        rows.append(
            {
                "sex": label,
                "sex_value": sex_value,
                "n_hc": payload["n_hc"],
                "n_insomnia": n,
                "partial_r_sds": observed_r,
                "parametric_p_sds": observed_p,
                "permutation_p_one_sided": empirical_p(
                    np.asarray(null_values), observed_r, "greater"
                ),
                "permutation_p_two_sided": empirical_p(
                    np.asarray(null_values), observed_r, "two-sided"
                ),
                "n_permutations": len(null_values),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        context.output_dir / "sex_specific_retrained_models.csv", index=False
    )
    return result


def ablation_cache_path(context: RunContext) -> Path:
    return context.cache_dir / "ablation_primary_alpha_path.pkl"


def build_ablation_cache(context: RunContext) -> dict[str, Any]:
    metadata = {
        "cache_version": CACHE_VERSION,
        "analysis": "primary_alpha_path_ablation",
        "atlas": PRIMARY_ATLAS,
        "strategy": PRIMARY_STRATEGY,
        "sample": PRIMARY_ANALYSIS,
        "alphas": list(ABLATION_ALPHAS),
        "models": list(ABLATION_MODEL_ORDER),
        "n_repeats": context.args.n_repeats,
        "n_splits": context.args.n_splits,
        "n_pooled_pcs": context.args.n_pooled_pcs,
        "random_state": context.args.random_state,
    }
    path = ablation_cache_path(context)
    if not context.args.force_cache:
        existing = load_cache_if_compatible(path, metadata)
        if existing is not None:
            context.log(f"Loading compatible ablation cache: {path.name}")
            return existing

    context.log("Building primary alpha-path ablation cache")
    table, edges = cv.load_dataset(
        context.root, PRIMARY_ATLAS, PRIMARY_STRATEGY
    )
    hc_indices, patient_indices = eligible_indices(
        table, PRIMARY_ANALYSIS, sex_value=None
    )
    patient_table = (
        table.loc[patient_indices]
        .copy()
        .sort_values("subject_id")
        .reset_index(drop=False)
        .rename(columns={"index": "source_index"})
    )
    patient_indices = patient_table["source_index"].to_numpy(dtype=int)
    patient_table = patient_table.drop(columns=["source_index"])

    folds: list[dict[str, Any]] = []
    for repeat in range(context.args.n_repeats):
        splitter = KFold(
            n_splits=context.args.n_splits,
            shuffle=True,
            random_state=context.args.random_state + repeat,
        )
        for fold_number, (train_pos, test_pos) in enumerate(
            splitter.split(patient_indices), start=1
        ):
            train_patient_indices = patient_indices[train_pos]
            test_patient_indices = patient_indices[test_pos]
            combined_indices = np.concatenate(
                [hc_indices, train_patient_indices]
            )
            combined_table = table.loc[combined_indices].reset_index(drop=True)
            test_table = table.loc[test_patient_indices].reset_index(drop=True)
            x_combined = np.asarray(
                edges[
                    table.loc[combined_indices, "edge_row"].to_numpy(dtype=int)
                ],
                dtype=np.float64,
            )
            x_test = np.asarray(
                edges[
                    table.loc[
                        test_patient_indices, "edge_row"
                    ].to_numpy(dtype=int)
                ],
                dtype=np.float64,
            )
            cov_train, means = cv.covariate_matrix_apply(
                combined_table, cv.CPCA_COVARIATES
            )
            cov_test, _ = cv.covariate_matrix_apply(
                test_table, cv.CPCA_COVARIATES, means
            )
            beta = np.linalg.pinv(cov_train) @ x_combined
            train_residual = x_combined - cov_train @ beta
            test_residual = x_test - cov_test @ beta
            edge_mean = np.mean(train_residual, axis=0)
            edge_sd = np.std(train_residual, axis=0, ddof=1)
            edge_sd[~np.isfinite(edge_sd) | (edge_sd < EPS)] = 1.0
            train_z = (train_residual - edge_mean) / edge_sd
            test_z = (test_residual - edge_mean) / edge_sd
            n_components = min(
                context.args.n_pooled_pcs,
                train_z.shape[0] - 2,
                train_z.shape[1],
            )
            pca = PCA(
                n_components=n_components,
                svd_solver="randomized",
                random_state=(
                    context.args.random_state
                    + 1000 * repeat
                    + fold_number
                ),
            )
            pooled_train = pca.fit_transform(train_z)
            pooled_test = pca.transform(test_z)
            target = combined_table["group"].eq("INSOMNIA").to_numpy()
            background = combined_table["group"].eq("HC").to_numpy()
            target_scores = pooled_train[target]
            background_scores = pooled_train[background]
            target_centered = target_scores - np.mean(
                target_scores, axis=0, keepdims=True
            )
            background_centered = background_scores - np.mean(
                background_scores, axis=0, keepdims=True
            )
            ct = (
                target_centered.T
                @ target_centered
                / max(len(target_centered) - 1, 1)
            )
            cb = (
                background_centered.T
                @ background_centered
                / max(len(background_centered) - 1, 1)
            )
            train_patient_table = table.loc[
                train_patient_indices
            ].reset_index(drop=True)
            model_arrays: dict[str, dict[str, np.ndarray]] = {}

            pooled_train_patient = target_scores[:, :PRIMARY_N_CPCS]
            pooled_test_patient = pooled_test[:, :PRIMARY_N_CPCS]
            pooled_x_train, pooled_x_test = cv.residualize_train_apply(
                pooled_train_patient,
                pooled_test_patient,
                train_patient_table,
                test_table,
                list(BASE_COVARIATES),
            )
            model_arrays["pooled_pca"] = {
                "x_train": np.asarray(pooled_x_train, dtype=np.float32),
                "x_test": np.asarray(pooled_x_test, dtype=np.float32),
            }

            for alpha in ABLATION_ALPHAS:
                eigenvalues, eigenvectors = np.linalg.eigh(ct - alpha * cb)
                order = np.argsort(eigenvalues)[::-1]
                eigenvectors = eigenvectors[:, order]
                projected_train = target_scores @ eigenvectors
                projected_test = pooled_test @ eigenvectors
                projected_x_train, projected_x_test = (
                    cv.residualize_train_apply(
                        projected_train[:, :PRIMARY_N_CPCS],
                        projected_test[:, :PRIMARY_N_CPCS],
                        train_patient_table,
                        test_table,
                        list(BASE_COVARIATES),
                    )
                )
                model_arrays[alpha_model_id(alpha)] = {
                    "x_train": np.asarray(
                        projected_x_train, dtype=np.float32
                    ),
                    "x_test": np.asarray(
                        projected_x_test, dtype=np.float32
                    ),
                }

            y_cov_train, _ = cv.covariate_matrix_apply(
                train_patient_table, list(BASE_COVARIATES)
            )
            folds.append(
                {
                    "repeat": repeat + 1,
                    "fold": fold_number,
                    "train_pos": np.asarray(train_pos, dtype=np.int16),
                    "test_pos": np.asarray(test_pos, dtype=np.int16),
                    "cov_train": np.asarray(y_cov_train, dtype=np.float64),
                    "models": model_arrays,
                }
            )
        if repeat == 0 or (repeat + 1) % 5 == 0:
            context.log(
                f"  ablation cache repeat {repeat + 1}/{context.args.n_repeats}"
            )

    payload = {
        "metadata": metadata,
        "patient_table": patient_table,
        "n_hc": int(len(hc_indices)),
        "n_patients": int(len(patient_indices)),
        "folds": folds,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    context.log(f"Saved ablation cache: {path.name}")
    return payload


def predict_ablation_batch(
    payload: dict[str, Any], y_batch: np.ndarray, model_id: str
) -> np.ndarray:
    n_draws = y_batch.shape[0]
    n_subjects = len(payload["patient_table"])
    score_sum = np.zeros((n_draws, n_subjects), dtype=float)
    test_counts = np.zeros(n_subjects, dtype=int)
    for fold in payload["folds"]:
        train_pos = np.asarray(fold["train_pos"], dtype=int)
        test_pos = np.asarray(fold["test_pos"], dtype=int)
        y_train_z = residualize_y_train_batch(
            y_batch[:, train_pos, :], fold["cov_train"]
        )
        arrays = fold["models"][model_id]
        fold_scores = pls1_test_scores_batch(
            arrays["x_train"], arrays["x_test"], y_train_z
        )
        score_sum[:, test_pos] += fold_scores
        test_counts[test_pos] += 1
    return score_sum / test_counts[None, :]


def ablation_chunk_path(
    context: RunContext, start: int, end: int
) -> Path:
    return (
        context.chunk_dir
        / (
            f"ablation_models__{run_signature(context)}"
            f"__{start:05d}_{end:05d}.csv"
        )
    )


def bootstrap_ablation_deltas(
    context: RunContext,
    table: pd.DataFrame,
    scores: dict[str, np.ndarray],
    observed: pd.DataFrame,
) -> pd.DataFrame:
    design = covariate_design(table, BASE_COVARIATES)
    maker = residual_maker(design)
    y_resid = maker @ table["SDS"].to_numpy(dtype=float)
    score_residuals = {
        model_id: maker @ score for model_id, score in scores.items()
    }
    alpha1 = "cpca_alpha_1"
    rng = np.random.default_rng(BOOTSTRAP_SEED + 100)
    bootstrap_values = {
        model_id: [] for model_id in scores if model_id != alpha1
    }
    n = len(table)
    for _iteration in range(context.args.n_bootstraps):
        index = rng.integers(0, n, size=n)
        y = y_resid[index]
        alpha_score = score_residuals[alpha1][index]
        alpha_r = np.corrcoef(alpha_score, y)[0, 1]
        for model_id, model_score in score_residuals.items():
            if model_id == alpha1:
                continue
            comparator_r = np.corrcoef(model_score[index], y)[0, 1]
            bootstrap_values[model_id].append(alpha_r - comparator_r)

    observed_index = observed.set_index("model_id")
    rows = []
    for model_id, values_list in bootstrap_values.items():
        values = np.asarray(values_list, dtype=float)
        observed_delta = float(
            observed_index.loc[alpha1, "partial_r_sds"]
            - observed_index.loc[model_id, "partial_r_sds"]
        )
        probability_positive = float(np.mean(values > 0))
        p_two_sided = float(
            min(
                1.0,
                2.0
                * min(
                    np.mean(values >= 0),
                    np.mean(values <= 0),
                ),
            )
        )
        rows.append(
            {
                "reference_model": alpha1,
                "comparator_model": model_id,
                "observed_delta_r": observed_delta,
                "bootstrap_mean_delta_r": float(np.mean(values)),
                "bootstrap_ci025": float(np.quantile(values, 0.025)),
                "bootstrap_ci975": float(np.quantile(values, 0.975)),
                "bootstrap_probability_delta_gt_zero": probability_positive,
                "bootstrap_two_sided_p": p_two_sided,
                "n_bootstraps": len(values),
            }
        )
    result = pd.DataFrame(rows)
    result["bootstrap_q"] = bh_fdr(result["bootstrap_two_sided_p"])
    result.to_csv(
        context.output_dir / "contrastive_ablation_pairwise_bootstrap.csv",
        index=False,
    )
    return result


def run_ablation(
    context: RunContext,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    payload = build_ablation_cache(context)
    table = payload["patient_table"].reset_index(drop=True)
    setup = y_residual_setup(table, BASE_COVARIATES)
    observed_scores: dict[str, np.ndarray] = {}
    observed_rows = []
    for model_id in ABLATION_MODEL_ORDER:
        score = predict_ablation_batch(
            payload, setup["raw"][None, :, :], model_id
        )[0]
        observed_scores[model_id] = score
        r, p, n, _ = partial_corr_arrays(
            score,
            table["SDS"].to_numpy(dtype=float),
            table,
            BASE_COVARIATES,
        )
        observed_rows.append(
            {
                "model_id": model_id,
                "partial_r_sds": r,
                "parametric_p_sds": p,
                "n": n,
                "score_alignment_with_cpca_alpha_1": np.nan,
            }
        )
    observed = pd.DataFrame(observed_rows)
    reference_score = observed_scores["cpca_alpha_1"]
    for model_id in ABLATION_MODEL_ORDER:
        r_alignment, _p, _n, _rank = partial_corr_arrays(
            observed_scores[model_id],
            reference_score,
            table,
            BASE_COVARIATES,
        )
        observed.loc[
            observed["model_id"].eq(model_id),
            "score_alignment_with_cpca_alpha_1",
        ] = r_alignment
    observed.to_csv(
        context.output_dir / "contrastive_ablation_observed.csv", index=False
    )

    ids = table["subject_id"].astype(str).tolist()
    for start, end in chunk_ranges(
        context.args.n_permutations, context.args.chunk_size
    ):
        path = ablation_chunk_path(context, start, end)
        if path.exists():
            context.log(
                f"Skipping completed ablation permutation chunk {start}-{end}"
            )
            continue
        indices = np.arange(start, end + 1, dtype=int)
        donor_maps = []
        for permutation_index in indices:
            rng = np.random.default_rng(
                PERMUTATION_SEED + 9_000_001 + 1_000_003 * int(permutation_index)
            )
            donors = rng.permutation(ids)
            donor_maps.append(
                {
                    subject: str(donor)
                    for subject, donor in zip(ids, donors)
                }
            )
        y_batch = permuted_y_batch(setup, donor_maps)
        sds_batch = y_batch[:, :, AFFECT_PHENOTYPES.index("SDS")]
        rows = []
        for model_id in ABLATION_MODEL_ORDER:
            score_batch = predict_ablation_batch(
                payload, y_batch, model_id
            )
            r_values = partial_corr_batch(
                score_batch, sds_batch, table, BASE_COVARIATES
            )
            for row_index, permutation_index in enumerate(indices):
                rows.append(
                    {
                        "permutation": int(permutation_index),
                        "model_id": model_id,
                        "partial_r_sds": float(r_values[row_index]),
                    }
                )
        pd.DataFrame(rows).to_csv(path, index=False)
        context.log(f"Completed ablation permutation chunk {start}-{end}")

    signature = run_signature(context)
    null_files = sorted(
        context.chunk_dir.glob(f"ablation_models__{signature}__*.csv")
    )
    null = pd.concat(
        [pd.read_csv(path) for path in null_files], ignore_index=True
    )
    null = null.loc[
        null["permutation"].le(context.args.n_permutations)
    ].copy()
    expected_rows = (
        context.args.n_permutations * len(ABLATION_MODEL_ORDER)
    )
    if len(null) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} ablation null rows, got {len(null)}"
        )
    null.to_csv(
        context.output_dir / "contrastive_ablation_permutation_long.csv",
        index=False,
    )

    inference_rows = []
    for row in observed.itertuples(index=False):
        null_values = null.loc[
            null["model_id"].eq(row.model_id), "partial_r_sds"
        ].to_numpy(dtype=float)
        inference_rows.append(
            {
                "model_id": row.model_id,
                "partial_r_sds": row.partial_r_sds,
                "parametric_p_sds": row.parametric_p_sds,
                "permutation_p_one_sided": empirical_p(
                    null_values, row.partial_r_sds, "greater"
                ),
                "permutation_p_two_sided": empirical_p(
                    null_values, row.partial_r_sds, "two-sided"
                ),
                "n": row.n,
                "score_alignment_with_cpca_alpha_1": (
                    row.score_alignment_with_cpca_alpha_1
                ),
            }
        )
    inference = pd.DataFrame(inference_rows)
    inference["permutation_q_one_sided"] = bh_fdr(
        inference["permutation_p_one_sided"]
    )
    inference.to_csv(
        context.output_dir / "contrastive_ablation_inference.csv",
        index=False,
    )
    bootstrap = bootstrap_ablation_deltas(
        context, table, observed_scores, observed
    )
    return inference, bootstrap, observed


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def markdown_table(
    table: pd.DataFrame,
    columns: list[str],
    digits: int = 4,
) -> str:
    work = table[columns].copy()
    for column in work.columns:
        if pd.api.types.is_numeric_dtype(work[column]):
            work[column] = work[column].map(
                lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{float(value):.{digits}g}"
                )
            )
    return work.to_markdown(index=False)


def write_report_legacy(context: RunContext) -> None:
    selection = read_required_csv(
        context.output_dir / "selection_adjusted_inference.csv"
    )
    sex = read_required_csv(
        context.output_dir / "sex_interaction_full_workflow_24_models.csv"
    )
    equal_n = read_required_csv(
        context.output_dir / "sex_equal_n_subsampling_summary.csv"
    )
    sex_specific = read_required_csv(
        context.output_dir / "sex_specific_retrained_models.csv"
    )
    ablation = read_required_csv(
        context.output_dir / "contrastive_ablation_inference.csv"
    )
    ablation_bootstrap = read_required_csv(
        context.output_dir
        / "contrastive_ablation_pairwise_bootstrap.csv"
    )

    primary_selection = selection.loc[
        selection["test"].eq("fixed_primary_full_workflow")
    ].iloc[0]
    search_adjusted = selection.loc[
        selection["test"].eq("search_adjusted_best_of_24")
    ].iloc[0]
    omnibus_mean = selection.loc[
        selection["test"].eq("omnibus_mean_direction_24")
    ].iloc[0]
    omnibus_median = selection.loc[
        selection["test"].eq("omnibus_median_direction_24")
    ].iloc[0]
    all_positive = selection.loc[
        selection["test"].eq("all_24_positive")
    ].iloc[0]
    primary_sex = sex.loc[sex["config_id"].eq(PRIMARY_CONFIG_ID)].iloc[0]
    alpha1 = ablation.loc[
        ablation["model_id"].eq("cpca_alpha_1")
    ].iloc[0]
    pooled = ablation.loc[
        ablation["model_id"].eq("pooled_pca")
    ].iloc[0]
    alpha0 = ablation.loc[
        ablation["model_id"].eq("cpca_alpha_0")
    ].iloc[0]

    selection_interpretation = (
        "通过"
        if float(search_adjusted["empirical_p_one_sided"]) < 0.05
        else "未通过"
    )
    sex_interpretation = (
        "支持存在性别调节"
        if float(primary_sex["interaction_permutation_p_two_sided"]) < 0.05
        else "未在全流程置换中确认性别调节"
    )
    pooled_delta = ablation_bootstrap.loc[
        ablation_bootstrap["comparator_model"].eq("pooled_pca")
    ].iloc[0]
    alpha0_delta = ablation_bootstrap.loc[
        ablation_bootstrap["comparator_model"].eq("cpca_alpha_0")
    ].iloc[0]
    contrastive_interpretation = (
        "alpha=1 的cPCA在配对bootstrap中优于非对比参照"
        if (
            float(pooled_delta["bootstrap_ci025"]) > 0
            and float(alpha0_delta["bootstrap_ci025"]) > 0
        )
        else "没有证据表明alpha=1的cPCA稳定优于全部非对比参照"
    )

    lines = [
        "# Contrastive FC最终加固分析报告",
        "",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 分析目标",
        "",
        "本次不增加新的影像模态，只处理当前主结论最关键的三项证据风险：",
        "",
        "1. SDS相关脑分数是否受到性别构成驱动；",
        "2. 在已经考察24种模型设定后，结果是否仍能通过模型选择校正；",
        "3. contrastive步骤是否比匹配的非对比PCA表示提供额外价值。",
        "",
        "所有预测均沿用20次重复、5折交叉验证。测试患者不进入该折的cPCA或PLS拟合。置换使用Freedman-Lane思路，在保留协变量拟合部分的同时联合置换SAS、SDS和HAMA残差。low-motion样本的残差只在low-motion患者内部交换，以保持其与完整样本的嵌套关系。",
        "",
        "## 一、24模型选择校正",
        "",
        markdown_table(
            selection,
            [
                "test",
                "observed_statistic",
                "empirical_p_one_sided",
                "empirical_p_two_sided",
                "selected_config",
            ],
        ),
        "",
        f"固定主模型的全流程单侧置换P值为 {float(primary_selection['empirical_p_one_sided']):.4f}。"
        f"把24种设定中的最大效应纳入同一零分布后，best-of-24校正{selection_interpretation}"
        f"（P = {float(search_adjusted['empirical_p_one_sided']):.4f}）。"
        f"24种效应的均值和中位数全局检验P值分别为"
        f" {float(omnibus_mean['empirical_p_one_sided']):.4f} 和"
        f" {float(omnibus_median['empirical_p_one_sided']):.4f}；"
        f"24/24均为正向的置换P值为"
        f" {float(all_positive['empirical_p_one_sided']):.4f}。",
        "",
        "## 二、性别依赖性",
        "",
        markdown_table(
            sex.loc[
                sex["config_id"].isin(
                    [
                        PRIMARY_CONFIG_ID,
                        "schaefer400__default_gsr__low_motion__cpc10",
                        "schaefer200__default_gsr__main__cpc10",
                        "schaefer400__default_gsr__main__cpc10",
                    ]
                )
            ],
            [
                "config_id",
                "interaction_beta",
                "interaction_p_hc3",
                "interaction_permutation_p_two_sided",
                "interaction_q_24",
                "male_partial_r",
                "female_partial_r",
            ],
        ),
        "",
        markdown_table(
            sex_specific,
            [
                "sex",
                "n_hc",
                "n_insomnia",
                "partial_r_sds",
                "parametric_p_sds",
                "permutation_p_one_sided",
                "permutation_p_two_sided",
            ],
        ),
        "",
        markdown_table(
            equal_n,
            [
                "male_partial_r",
                "male_n",
                "female_equal_n_mean_r",
                "female_equal_n_ci025",
                "female_equal_n_ci975",
                "proportion_female_subsamples_ge_male_r",
            ],
        ),
        "",
        f"固定主模型的全流程交互置换结果{sex_interpretation}"
        f"（P = {float(primary_sex['interaction_permutation_p_two_sided']):.4f}, "
        f"24模型FDR q = {float(primary_sex['interaction_q_24']):.4f}）。"
        "性别限定重新训练和等样本量抽样结果用于判断该现象是稳定调节、样本量差异，还是少数男性被试驱动。",
        "",
        "## 三、Contrastive消融",
        "",
        markdown_table(
            ablation,
            [
                "model_id",
                "partial_r_sds",
                "parametric_p_sds",
                "permutation_p_one_sided",
                "permutation_q_one_sided",
                "score_alignment_with_cpca_alpha_1",
            ],
        ),
        "",
        markdown_table(
            ablation_bootstrap,
            [
                "reference_model",
                "comparator_model",
                "observed_delta_r",
                "bootstrap_ci025",
                "bootstrap_ci975",
                "bootstrap_two_sided_p",
                "bootstrap_q",
            ],
        ),
        "",
        f"主alpha=1模型的partial r为 {float(alpha1['partial_r_sds']):.3f}；"
        f"pooled PCA为 {float(pooled['partial_r_sds']):.3f}，"
        f"alpha=0的目标组PCA表示为 {float(alpha0['partial_r_sds']):.3f}。"
        f"综合配对bootstrap判断：{contrastive_interpretation}。",
        "",
        "## 对论文主张的影响",
        "",
        "- 如果best-of-24校正和均值/中位数全局检验均通过，可以把24种设定的一致正向性作为主稳健性证据；固定单一模型仍应报告其经验P值。",
        "- 如果性别交互通过全流程置换并跨atlas稳定，应把结论改为sex-moderated或male-enriched，而不能继续概括为所有失眠患者共同的SDS维度。",
        "- 如果alpha=1未优于alpha=0或pooled PCA，论文仍可报告contrastive FC框架，但不能声称对比去除HC方差带来了性能优势。",
        "- Autoencoder、manifold和丘脑分析仍属于同一数据集内的表示与机制解释，不应替代上述主推断。",
        "",
        "## 关键输出",
        "",
        "- selection_adjusted_inference.csv",
        "- selection_permutation_global.csv",
        "- sex_interaction_full_workflow_24_models.csv",
        "- sex_specific_retrained_models.csv",
        "- sex_equal_n_subsampling_summary.csv",
        "- contrastive_ablation_inference.csv",
        "- contrastive_ablation_pairwise_bootstrap.csv",
        "",
    ]
    report_path = (
        context.output_dir / "CONTRASTIVE_FC_FINAL_HARDENING_SUMMARY_CN.md"
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    context.log(f"Wrote report: {report_path}")


def write_report(context: RunContext) -> None:
    """Write a result-aware Chinese report from the finalized output tables."""
    selection = read_required_csv(
        context.output_dir / "selection_adjusted_inference.csv"
    )
    sex = read_required_csv(
        context.output_dir / "sex_interaction_full_workflow_24_models.csv"
    )
    equal_n = read_required_csv(
        context.output_dir / "sex_equal_n_subsampling_summary.csv"
    ).iloc[0]
    sex_specific = read_required_csv(
        context.output_dir / "sex_specific_retrained_models.csv"
    )
    ablation = read_required_csv(
        context.output_dir / "contrastive_ablation_inference.csv"
    )
    ablation_bootstrap = read_required_csv(
        context.output_dir
        / "contrastive_ablation_pairwise_bootstrap.csv"
    )

    selection_index = selection.set_index("test")
    primary = selection_index.loc["fixed_primary_full_workflow"]
    selected = selection_index.loc["search_adjusted_best_of_24"]
    primary_max = selection_index.loc[
        "primary_compared_with_search_max_null"
    ]
    omnibus_mean = selection_index.loc["omnibus_mean_direction_24"]
    omnibus_median = selection_index.loc["omnibus_median_direction_24"]
    all_positive = selection_index.loc["all_24_positive"]

    primary_sex = sex.loc[sex["config_id"].eq(PRIMARY_CONFIG_ID)].iloc[0]
    male_retrained = sex_specific.loc[sex_specific["sex"].eq("male")].iloc[0]
    female_retrained = sex_specific.loc[
        sex_specific["sex"].eq("female")
    ].iloc[0]

    ablation_index = ablation.set_index("model_id")
    pooled = ablation_index.loc["pooled_pca"]
    alpha0 = ablation_index.loc["cpca_alpha_0"]
    alpha1 = ablation_index.loc["cpca_alpha_1"]
    alpha2 = ablation_index.loc["cpca_alpha_2"]
    alpha5 = ablation_index.loc["cpca_alpha_5"]
    delta_pooled = ablation_bootstrap.loc[
        ablation_bootstrap["comparator_model"].eq("pooled_pca")
    ].iloc[0]
    delta_alpha0 = ablation_bootstrap.loc[
        ablation_bootstrap["comparator_model"].eq("cpca_alpha_0")
    ].iloc[0]

    lines = [
        "# Contrastive FC 最终加固分析报告",
        "",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 分析目的",
        "",
        "本次不增加新的影像模态，而是针对当前主结论的三个关键证据风险进行审计：",
        "",
        "1. 将既往考察的 24 种模型规格纳入同一个置换框架，校正模型选择。",
        "2. 检验主效应是否可能受到性别构成驱动。",
        "3. 在完全匹配的交叉验证框架中比较 contrastive 与 noncontrastive 表示。",
        "",
        (
            f"所有模型采用 {context.args.n_repeats} 次重复、"
            f"{context.args.n_splits} 折交叉验证。置换检验使用 "
            f"{context.args.n_permutations} 次 Freedman-Lane 型残差置换；"
            "每次置换均在训练折内重新拟合 PLS，cPCA/PCA 表示因不使用临床结局而缓存复用。"
        ),
        "",
        "## 一、24 种模型规格的选择校正",
        "",
        markdown_table(
            selection,
            [
                "test",
                "observed_statistic",
                "empirical_p_one_sided",
                "empirical_p_two_sided",
                "selected_config",
            ],
        ),
        "",
        (
            f"固定主模型的 partial r 为 {float(primary['observed_statistic']):.3f}，"
            f"一侧全流程置换 P = {float(primary['empirical_p_one_sided']):.4f}，"
            f"双侧 P = {float(primary['empirical_p_two_sided']):.4f}。"
        ),
        (
            f"但是，在 24 种规格中先选择最大效应再与相同搜索过程的空分布比较时，"
            f"最佳规格为 {selected['selected_config']}，"
            f"search-adjusted P = {float(selected['empirical_p_one_sided']):.4f}；"
            f"固定主模型对 max-stat 空分布的 P = "
            f"{float(primary_max['empirical_p_one_sided']):.4f}。"
        ),
        (
            f"另一方面，24 个效应的平均值和中位数均保持正向，"
            f"其 omnibus P 分别为 {float(omnibus_mean['empirical_p_one_sided']):.4f} "
            f"和 {float(omnibus_median['empirical_p_one_sided']):.4f}。"
            f"24/24 个效应均为正向，P = "
            f"{float(all_positive['empirical_p_one_sided']):.4f}。"
        ),
        "",
        (
            "结论：数据支持跨规格的一致正向趋势，但不支持把从 24 种规格中挑出的"
            "某一个最佳模型写成经过搜索校正的显著发现。主文应把固定主模型视为"
            "预先冻结后的代表性估计，同时明确报告 search-adjusted 结果。"
        ),
        "",
        "## 二、性别依赖性审计",
        "",
        markdown_table(
            sex.loc[
                sex["config_id"].isin(
                    [
                        PRIMARY_CONFIG_ID,
                        "schaefer400__default_gsr__low_motion__cpc10",
                        "schaefer200__default_gsr__main__cpc10",
                        "schaefer400__default_gsr__main__cpc10",
                    ]
                )
            ],
            [
                "config_id",
                "interaction_beta",
                "interaction_p_hc3",
                "interaction_permutation_p_two_sided",
                "interaction_q_24",
                "male_partial_r",
                "female_partial_r",
            ],
        ),
        "",
        (
            f"主模型的传统 HC3 交互检验为 P = "
            f"{float(primary_sex['interaction_p_hc3']):.4f}，"
            f"但全流程双侧置换 P = "
            f"{float(primary_sex['interaction_permutation_p_two_sided']):.4f}，"
            f"24 模型 FDR q = {float(primary_sex['interaction_q_24']):.4f}。"
        ),
        (
            f"在同一个 pooled OOF brain score 上，男性患者 partial r = "
            f"{float(primary_sex['male_partial_r']):.3f}，n = "
            f"{int(primary_sex['male_n'])}；女性患者 partial r = "
            f"{float(primary_sex['female_partial_r']):.3f}，n = "
            f"{int(primary_sex['female_n'])}。将女性反复下采样到男性样本量后，"
            f"平均 r = {float(equal_n['female_equal_n_mean_r']):.3f}，"
            f"95% 区间为 [{float(equal_n['female_equal_n_ci025']):.3f}, "
            f"{float(equal_n['female_equal_n_ci975']):.3f}]。"
        ),
        (
            f"然而，按性别分别重新训练整个模型后，男性模型 r = "
            f"{float(male_retrained['partial_r_sds']):.3f}，"
            f"一侧置换 P = {float(male_retrained['permutation_p_one_sided']):.4f}；"
            f"女性模型 r = {float(female_retrained['partial_r_sds']):.3f}，"
            f"一侧置换 P = {float(female_retrained['permutation_p_one_sided']):.4f}。"
        ),
        "",
        (
            "结论：pooled 模型中的男女斜率差异值得报告，但全流程交互仅为边界证据，"
            "且性别限定重训未复现可预测效应。因此目前不能把结果定性为 male specific；"
            "最稳妥的表述是存在需要外部样本检验的潜在性别依赖性。"
        ),
        "",
        "## 三、Contrastive 与 noncontrastive 匹配消融",
        "",
        markdown_table(
            ablation,
            [
                "model_id",
                "partial_r_sds",
                "parametric_p_sds",
                "permutation_p_one_sided",
                "permutation_q_one_sided",
                "score_alignment_with_cpca_alpha_1",
            ],
        ),
        "",
        (
            f"在同一 Schaefer200、default/GSR、low-motion、20x5 折框架中，"
            f"pooled PCA 的 r = {float(pooled['partial_r_sds']):.3f}，"
            f"target-only PCA，即 alpha=0，r = {float(alpha0['partial_r_sds']):.3f}，"
            f"预设 alpha=1 的 cPCA r = {float(alpha1['partial_r_sds']):.3f}。"
        ),
        (
            f"更强的 contrastive 权重得到 alpha=2: r = "
            f"{float(alpha2['partial_r_sds']):.3f}, Pperm = "
            f"{float(alpha2['permutation_p_one_sided']):.4f}；"
            f"alpha=5: r = {float(alpha5['partial_r_sds']):.3f}, Pperm = "
            f"{float(alpha5['permutation_p_one_sided']):.4f}。"
            "但在七个消融模型内做 FDR 后均未达到 q < 0.05。"
        ),
        (
            f"alpha=1 相对 pooled PCA 的配对 bootstrap 差值为 "
            f"{float(delta_pooled['observed_delta_r']):.3f}，"
            f"95% CI [{float(delta_pooled['bootstrap_ci025']):.3f}, "
            f"{float(delta_pooled['bootstrap_ci975']):.3f}]，"
            f"FDR q = {float(delta_pooled['bootstrap_q']):.4f}；"
            f"相对 alpha=0 的差值为 "
            f"{float(delta_alpha0['observed_delta_r']):.3f}，"
            f"95% CI [{float(delta_alpha0['bootstrap_ci025']):.3f}, "
            f"{float(delta_alpha0['bootstrap_ci975']):.3f}]，"
            f"FDR q = {float(delta_alpha0['bootstrap_q']):.4f}。"
        ),
        "",
        (
            "结论：contrastive 权重呈现比 noncontrastive 参照更强的趋势，且 alpha 路径"
            "支持并非只有单一 alpha 才出现正效应；但多重校正后尚不能声称 cPCA 明确优于"
            "所有非对比表示。论文可以保留 contrastive FC 框架，但不应把性能优势或"
            "疾病特异性去噪写成已经得到决定性证明。"
        ),
        "",
        "## 四、对论文主线的建议",
        "",
        (
            "1. 最强、最稳的新增证据是 24 种规格的平均和中位效应通过联合置换，"
            "说明方向一致性不是单一模型偶然造成。"
        ),
        (
            "2. 主模型的一侧全流程置换达到 P < 0.05，但双侧检验和 search-adjusted "
            "max-stat 检验未通过。摘要中建议使用 associated、directionally consistent "
            "或 candidate dimension，避免 robust biomarker、specific marker 等强表述。"
        ),
        (
            "3. 性别结果应作为限制或补充分析，而不是新的主结果。当前数据提示 pooled "
            "score 的效应可能偏男性，但男性样本只有 23 人，性别限定重训也未复现。"
        ),
        (
            "4. Autoencoder、manifold 和丘脑分析仍可作为同一数据集内的表示、几何和"
            "回路解释，但不能替代模型选择校正或外部验证。"
        ),
        "",
        "## 关键输出",
        "",
        "- selection_adjusted_inference.csv",
        "- selection_observed_24_models.csv",
        "- selection_permutation_global.csv",
        "- sex_interaction_full_workflow_24_models.csv",
        "- sex_specific_retrained_models.csv",
        "- sex_equal_n_subsampling_summary.csv",
        "- contrastive_ablation_inference.csv",
        "- contrastive_ablation_pairwise_bootstrap.csv",
        "- analysis_qc.json",
        "",
    ]
    report_path = (
        context.output_dir / "CONTRASTIVE_FC_FINAL_HARDENING_SUMMARY_CN.md"
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    context.log(f"Wrote report: {report_path}")


def write_qa_summary(context: RunContext) -> None:
    """Validate row counts, permutation coverage, and key sample contracts."""
    observed = read_required_csv(
        context.output_dir / "selection_observed_24_models.csv"
    )
    model_null = read_required_csv(
        context.output_dir / "selection_permutation_models_long.csv"
    )
    global_null = read_required_csv(
        context.output_dir / "selection_permutation_global.csv"
    )
    sex = read_required_csv(
        context.output_dir / "sex_interaction_full_workflow_24_models.csv"
    )
    sex_specific = read_required_csv(
        context.output_dir / "sex_specific_retrained_models.csv"
    )
    ablation = read_required_csv(
        context.output_dir / "contrastive_ablation_inference.csv"
    )
    ablation_null = read_required_csv(
        context.output_dir / "contrastive_ablation_permutation_long.csv"
    )
    expected_permutations = set(range(1, context.args.n_permutations + 1))
    source_difference = pd.to_numeric(
        observed["absolute_source_r_difference"], errors="coerce"
    )
    per_config_counts = model_null.groupby("config_id").size()
    per_ablation_counts = ablation_null.groupby("model_id").size()
    primary = observed.loc[observed["config_id"].eq(PRIMARY_CONFIG_ID)].iloc[0]

    checks = {
        "selection_observed_has_24_models": len(observed) == 24,
        "selection_null_has_expected_rows": (
            len(model_null) == 24 * context.args.n_permutations
        ),
        "selection_global_has_expected_rows": (
            len(global_null) == context.args.n_permutations
        ),
        "selection_permutation_ids_complete": (
            set(global_null["permutation"].astype(int)) == expected_permutations
        ),
        "each_selection_model_has_all_permutations": (
            len(per_config_counts) == 24
            and bool(
                (per_config_counts == context.args.n_permutations).all()
            )
        ),
        "observed_scores_match_prior_cv_table": (
            not matches_original_cv_settings(context)
            or (
                source_difference.notna().all()
                and float(source_difference.max()) <= 0.005
            )
        ),
        "all_24_observed_effects_are_positive": bool(
            (pd.to_numeric(observed["partial_r_sds"]) > 0).all()
        ),
        "primary_patient_n_is_90": int(primary["n"]) == 90,
        "sex_table_has_24_models": len(sex) == 24,
        "sex_specific_models_have_expected_samples": (
            set(
                zip(
                    sex_specific["sex"].astype(str),
                    sex_specific["n_insomnia"].astype(int),
                )
            )
            == {("male", 23), ("female", 67)}
        ),
        "ablation_has_7_models": len(ablation) == 7,
        "ablation_null_has_expected_rows": (
            len(ablation_null)
            == len(ABLATION_MODEL_ORDER) * context.args.n_permutations
        ),
        "each_ablation_model_has_all_permutations": (
            len(per_ablation_counts) == len(ABLATION_MODEL_ORDER)
            and bool(
                (per_ablation_counts == context.args.n_permutations).all()
            )
        ),
        "ablation_permutation_ids_complete": (
            set(ablation_null["permutation"].astype(int))
            == expected_permutations
        ),
    }
    metrics = {
        "run_signature": run_signature(context),
        "max_absolute_difference_from_prior_cv_r": (
            float(source_difference.max())
            if source_difference.notna().any()
            else None
        ),
        "selection_observed_rows": int(len(observed)),
        "selection_null_rows": int(len(model_null)),
        "selection_global_rows": int(len(global_null)),
        "sex_rows": int(len(sex)),
        "ablation_rows": int(len(ablation)),
        "ablation_null_rows": int(len(ablation_null)),
        "primary_partial_r": float(primary["partial_r_sds"]),
    }
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "metrics": metrics,
    }
    path = context.output_dir / "analysis_qc.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if payload["status"] != "PASS":
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Final QA failed: {failed}")
    context.log(f"Final QA passed: {path}")


def write_run_config(context: RunContext) -> None:
    payload = {
        "root": str(context.root),
        "output_dir": str(context.output_dir),
        "stage": context.args.stage,
        "n_permutations": context.args.n_permutations,
        "n_bootstraps": context.args.n_bootstraps,
        "chunk_size": context.args.chunk_size,
        "n_repeats": context.args.n_repeats,
        "n_splits": context.args.n_splits,
        "n_pooled_pcs": context.args.n_pooled_pcs,
        "random_state": context.args.random_state,
        "permutation_seed": PERMUTATION_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "primary_config": PRIMARY_CONFIG_ID,
        "selection_models": 24,
        "ablation_models": list(ABLATION_MODEL_ORDER),
        "ablation_alphas": list(ABLATION_ALPHAS),
        "cache_version": CACHE_VERSION,
        "run_signature": run_signature(context),
    }
    (context.output_dir / "run_config.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    context = RunContext(args)
    write_run_config(context)
    context.log(f"Root: {context.root}")
    context.log(f"Output: {context.output_dir}")
    context.log(f"Stage: {args.stage}")

    caches: dict[str, dict[str, Any]] | None = None
    observed: pd.DataFrame | None = None
    observed_scores: dict[str, np.ndarray] | None = None

    if args.stage in {"all", "cache", "selection", "sex"}:
        caches = load_or_build_selection_caches(context)
        if args.stage == "cache":
            build_ablation_cache(context)
            context.log("Cache stage complete")
            return 0
        observed, observed_scores = compute_observed_selection(
            context, caches
        )

    if args.stage in {"all", "selection", "sex"}:
        if caches is None or observed is None:
            raise AssertionError("Selection caches were not loaded.")
        model_null, global_null = run_selection_permutations(
            context, caches, observed
        )
        selection_inference, sex_inference = summarize_selection_inference(
            context, observed, model_null, global_null
        )
        del selection_inference, sex_inference

    if args.stage in {"all", "sex"}:
        if caches is None or observed_scores is None:
            raise AssertionError("Observed selection scores were not computed.")
        primary_payload = caches[
            config_id(
                PRIMARY_ATLAS, PRIMARY_STRATEGY, PRIMARY_ANALYSIS
            )
        ]
        equal_n_sex_subsampling(
            context,
            primary_payload,
            observed_scores[PRIMARY_CONFIG_ID],
        )
        run_sex_specific_retrained_models(context)

    if args.stage in {"all", "ablation"}:
        run_ablation(context)

    if args.stage in {"all", "report"}:
        write_report(context)
        write_qa_summary(context)

    (context.output_dir / "completed.marker").write_text(
        time.strftime("%Y-%m-%d %H:%M:%S"), encoding="ascii"
    )
    context.log("All requested hardening analyses are complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
