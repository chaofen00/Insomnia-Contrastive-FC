from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import numpy as np
import pandas as pd



from scipy import stats


ROOT = _private_root()
OUTCOME_OOF = (
    ROOT
    / "derivatives"
    / "contrastive_fc_final_extension"
    / "specificity"
    / "outcome_specific_oof_predictions.csv"
)
OUTCOME_METRICS = OUTCOME_OOF.with_name("outcome_specific_prediction_metrics.csv")
AUTOENCODER_OOF = (
    ROOT
    / "derivatives"
    / "deep_autoencoder_validation"
    / "tables"
    / "deep_autoencoder_oof_scores.csv"
)
GCC_SUBJECT = (
    ROOT
    / "derivatives"
    / "hierarchical_circuit_extension"
    / "subject_thalamic_gradient_coupling.csv"
)
GCC_RESULTS = GCC_SUBJECT.with_name("thalamic_gradient_coupling_brain_score_results.csv")
TEMPORAL_SUBJECT = (
    ROOT
    / "derivatives"
    / "temporal_disjoint_hierarchy_validation"
    / "temporal_disjoint_subject_metrics.csv"
)
TEMPORAL_RESULTS = TEMPORAL_SUBJECT.with_name("temporal_disjoint_g1_results.csv")

COVARIATES = ("age", "female", "Education_years", "mean_fd")
OUTCOMES = (
    "SDS",
    "SAS",
    "HAMA",
    "ISI",
    "PSQI",
    "sleep efficiency",
    "total sleep time",
)
FAMILIES = (
    "anterior",
    "mediodorsal",
    "intralaminar_midline",
    "ventral_motor",
    "ventral_sensory",
    "lateral_posterior",
    "pulvinar",
    "geniculate",
)
N_BOOTSTRAP = 5_000
SEED = 20260831


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def residualize(values: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    design = [np.ones(len(frame), dtype=float)]
    for name in COVARIATES:
        design.append(pd.to_numeric(frame[name], errors="raise").to_numpy(float))
    matrix = np.column_stack(design)
    vector = np.asarray(values, dtype=float)
    return vector - matrix @ (np.linalg.pinv(matrix) @ vector)


def partial_r_arrays(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    covariates = np.asarray(covariates, dtype=float)
    design = np.column_stack([np.ones(len(x), dtype=float), covariates])
    xr = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    yr = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    xr -= xr.mean()
    yr -= yr.mean()
    denominator = np.sqrt(np.dot(xr, xr) * np.dot(yr, yr))
    return float(np.dot(xr, yr) / max(denominator, 1e-15))


def partial_r(frame: pd.DataFrame, x_name: str, y_name: str) -> float:
    required = [x_name, y_name, *COVARIATES]
    work = frame.loc[:, required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(work) != len(frame):
        raise ValueError(f"Incomplete data for {x_name} and {y_name}: {len(work)}/{len(frame)}")
    return partial_r_arrays(
        work[x_name].to_numpy(float),
        work[y_name].to_numpy(float),
        work.loc[:, COVARIATES].to_numpy(float),
    )


def bootstrap_partial_r(
    frame: pd.DataFrame,
    x_name: str,
    y_name: str,
    seed: int,
    n_bootstrap: int = N_BOOTSTRAP,
) -> tuple[float, float, float]:
    work = frame.loc[:, [x_name, y_name, *COVARIATES]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    if len(work) != len(frame):
        raise ValueError(f"Incomplete data for {x_name} and {y_name}: {len(work)}/{len(frame)}")
    x = work[x_name].to_numpy(float)
    y = work[y_name].to_numpy(float)
    covariates = work.loc[:, COVARIATES].to_numpy(float)
    observed = partial_r_arrays(x, y, covariates)
    rng = np.random.default_rng(seed)
    values = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sample = rng.integers(0, len(work), len(work))
        values[index] = partial_r_arrays(x[sample], y[sample], covariates[sample])
    return observed, float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def fisher_mean_r(values: np.ndarray) -> float:
    clipped = np.clip(np.asarray(values, dtype=float), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(clipped))))


def make_forest_frame(
    labels: list[str],
    values: list[float],
    lows: list[float],
    highs: list[float],
    highlights: list[bool],
    notes: list[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label": labels,
            "value": values,
            "lo": lows,
            "hi": highs,
            "highlight": highlights,
            "note": notes,
        }
    )


def figure1_sources(audit_rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(require(OUTCOME_OOF))
    metrics = pd.read_csv(require(OUTCOME_METRICS)).set_index("endpoint")
    if len(predictions) != 90 or predictions["subject_id"].duplicated().any():
        raise AssertionError("Outcome-specific OOF table must contain 90 unique participants")

    c_rows = []
    for index, endpoint in enumerate(OUTCOMES):
        prediction = f"predicted_{endpoint}"
        endpoint_for_correlation = endpoint
        if endpoint in {"sleep efficiency", "total sleep time"}:
            endpoint_for_correlation = f"oriented_{endpoint}"
            predictions[endpoint_for_correlation] = -pd.to_numeric(
                predictions[endpoint], errors="raise"
            )
        observed, low, high = bootstrap_partial_r(
            predictions, prediction, endpoint_for_correlation, SEED + 100 + index
        )
        expected = float(metrics.loc[endpoint, "partial_r"])
        if not np.isclose(observed, expected, atol=1e-12):
            raise AssertionError((endpoint, observed, expected))
        label = endpoint.replace("sleep efficiency", "Sleep efficiency").replace(
            "total sleep time", "Total sleep time"
        )
        c_rows.append((label, observed, low, high, endpoint == "SDS", f"{observed:.2f}"))
        audit_rows.append(
            {
                "figure": "Figure 1c",
                "label": label,
                "estimate": observed,
                "ci_low": low,
                "ci_high": high,
                "n": 90,
                "interval_method": "5000 paired participant bootstraps; covariate adjustment refitted per resample; conditional on frozen OOF predictions",
                "source_file": str(OUTCOME_OOF),
            }
        )
    panel_c = make_forest_frame(*map(list, zip(*c_rows)))

    auto = pd.read_csv(require(AUTOENCODER_OOF))
    if len(auto) != 90 or auto["subject_id"].duplicated().any():
        raise AssertionError("Autoencoder OOF table must contain 90 unique participants")
    definitions = [
        ("Primary cPCA/PLS", "primary_cpca_pls_brain_score", "SDS", False),
        ("Autoencoder", "deep_ae_sds_score", "SDS", False),
        ("Linear PCA + ridge", "linear_pca_ridge_sds_score", "SDS", False),
        ("AE vs primary score", "deep_ae_sds_score", "primary_cpca_pls_brain_score", True),
    ]
    d_rows = []
    for index, (label, x_name, y_name, highlight) in enumerate(definitions):
        observed, low, high = bootstrap_partial_r(auto, x_name, y_name, SEED + 200 + index)
        d_rows.append((label, observed, low, high, highlight, ""))
        audit_rows.append(
            {
                "figure": "Figure 1d",
                "label": label,
                "estimate": observed,
                "ci_low": low,
                "ci_high": high,
                "n": 90,
                "interval_method": "5000 paired participant bootstraps; covariate adjustment refitted per resample; conditional on frozen OOF scores",
                "source_file": str(AUTOENCODER_OOF),
            }
        )
    panel_d = make_forest_frame(*map(list, zip(*d_rows)))
    return panel_c, panel_d


def figure4_source(audit_rows: list[dict[str, object]]) -> pd.DataFrame:
    subject = pd.read_csv(require(GCC_SUBJECT))
    result = pd.read_csv(require(GCC_RESULTS)).set_index("family")
    covariates = (
        pd.read_csv(require(AUTOENCODER_OOF))
        .loc[:, ["subject_id", *COVARIATES]]
        .drop_duplicates("subject_id")
    )
    rows = []
    for family_index, family in enumerate(FAMILIES):
        frame = (
            subject.loc[subject["family"].eq(family)]
            .merge(covariates, on="subject_id", how="inner", validate="one_to_one")
            .sort_values("subject_id")
            .reset_index(drop=True)
        )
        if len(frame) != 90:
            raise AssertionError((family, len(frame)))
        covariate_values = frame.loc[:, COVARIATES].to_numpy(float)
        score_values = frame["brain_score_schaefer200_default_gsr_low_motion_cpc10"].to_numpy(float)
        aal3_values = frame["gcc_aal3"].to_numpy(float)
        morel_values = frame["gcc_morel"].to_numpy(float)
        r_aal3 = partial_r_arrays(aal3_values, score_values, covariate_values)
        r_morel = partial_r_arrays(morel_values, score_values, covariate_values)
        observed = fisher_mean_r(np.array([r_aal3, r_morel]))
        expected_z = float(result.loc[family, "joint_fisher_effect"])
        expected_r = float(np.tanh(expected_z))
        if not np.isclose(observed, expected_r, atol=1e-12):
            raise AssertionError((family, observed, expected_r))

        rng = np.random.default_rng(SEED + 300 + family_index)
        bootstrap = np.empty(N_BOOTSTRAP, dtype=float)
        for index in range(N_BOOTSTRAP):
            sample = rng.integers(0, len(frame), len(frame))
            boot_aal3 = partial_r_arrays(
                aal3_values[sample], score_values[sample], covariate_values[sample]
            )
            boot_morel = partial_r_arrays(
                morel_values[sample], score_values[sample], covariate_values[sample]
            )
            bootstrap[index] = fisher_mean_r(np.array([boot_aal3, boot_morel]))
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        q_value = float(result.loc[family, "fdr_q"])
        rows.append(
            (
                family.replace("_", " "),
                observed,
                float(low),
                float(high),
                q_value < 0.05,
                f"q={q_value:.3f}",
            )
        )
        audit_rows.append(
            {
                "figure": "Figure 4c",
                "label": family.replace("_", " "),
                "estimate": observed,
                "ci_low": float(low),
                "ci_high": float(high),
                "n": 90,
                "interval_method": "5000 paired participant bootstraps; atlas effects combined in Fisher z and back transformed to partial r; covariate adjustment refitted per resample",
                "source_file": str(GCC_SUBJECT),
            }
        )
    return make_forest_frame(*map(list, zip(*rows)))


def figure5_source(audit_rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.read_csv(require(TEMPORAL_SUBJECT)).sort_values("subject_id").reset_index(drop=True)
    result = pd.read_csv(require(TEMPORAL_RESULTS)).iloc[0]
    if len(frame) != 90 or frame["subject_id"].duplicated().any():
        raise AssertionError("Temporal table must contain 90 unique participants")
    score_first = residualize(frame["brain_score_first120"].to_numpy(float), frame)
    score_last = residualize(frame["brain_score_last120"].to_numpy(float), frame)
    g1_first = residualize(frame["G1_deviation_first120"].to_numpy(float), frame)
    g1_last = residualize(frame["G1_deviation_last120"].to_numpy(float), frame)

    observed_first = float(stats.pearsonr(score_first, g1_last).statistic)
    observed_last = float(stats.pearsonr(score_last, g1_first).statistic)
    observed_joint = fisher_mean_r(np.array([observed_first, observed_last]))
    expected = (
        float(result["r_first_score_to_last_G1_deviation"]),
        float(result["r_last_score_to_first_G1_deviation"]),
        float(result["joint_bidirectional_r"]),
    )
    if not np.allclose([observed_first, observed_last, observed_joint], expected, atol=1e-12):
        raise AssertionError(([observed_first, observed_last, observed_joint], expected))

    # Match the original temporal workflow: residuals are fixed once, the RNG first
    # advances through 10,000 paired permutations, and then 5,000 participants are resampled.
    rng = np.random.default_rng(20260814 + 1)
    for _ in range(10_000):
        rng.permutation(len(frame))
    boot_first = np.empty(N_BOOTSTRAP, dtype=float)
    boot_last = np.empty(N_BOOTSTRAP, dtype=float)
    boot_joint = np.empty(N_BOOTSTRAP, dtype=float)
    for index in range(N_BOOTSTRAP):
        sample = rng.integers(0, len(frame), len(frame))
        boot_first[index] = stats.pearsonr(score_first[sample], g1_last[sample]).statistic
        boot_last[index] = stats.pearsonr(score_last[sample], g1_first[sample]).statistic
        boot_joint[index] = fisher_mean_r(np.array([boot_first[index], boot_last[index]]))

    intervals = [
        np.quantile(boot_first, [0.025, 0.975]),
        np.quantile(boot_last, [0.025, 0.975]),
        np.quantile(boot_joint, [0.025, 0.975]),
    ]
    stored_interval = np.array([result["bootstrap_ci025"], result["bootstrap_ci975"]], dtype=float)
    if not np.allclose(intervals[2], stored_interval, atol=2e-7):
        raise AssertionError((intervals[2], stored_interval))
    labels = ["First to last", "Last to first", "Joint"]
    estimates = [observed_first, observed_last, observed_joint]
    rows = []
    for label, estimate, interval in zip(labels, estimates, intervals):
        rows.append(
            (
                label,
                estimate,
                float(interval[0]),
                float(interval[1]),
                label == "Joint",
                "Pperm=0.0023" if label == "Joint" else "",
            )
        )
        audit_rows.append(
            {
                "figure": "Figure 5b",
                "label": label,
                "estimate": estimate,
                "ci_low": float(interval[0]),
                "ci_high": float(interval[1]),
                "n": 90,
                "interval_method": "5000 paired participant bootstraps of covariate-adjusted residuals; joint estimate combined in Fisher z",
                "source_file": str(TEMPORAL_SUBJECT),
            }
        )
    return make_forest_frame(*map(list, zip(*rows)))


def main():
    out = ROOT / "derivatives" / "fixed_prediction_intervals"
    out.mkdir(exist_ok=True)
    audit = []
    first, second = figure1_sources(audit)
    for name, table in (("F1c", first), ("F1d", second), ("F4c", figure4_source(audit)), ("F5b", figure5_source(audit))):
        table.to_csv(out / (name + ".csv"), index=False)

if __name__ == "__main__":
    main()
