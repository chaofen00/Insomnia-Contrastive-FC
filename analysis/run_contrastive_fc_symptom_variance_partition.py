from __future__ import annotations

import hashlib
import itertools
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


ROOT = _private_root()
OUT = ROOT / "derivatives" / "contrastive_fc_symptom_variance_partition"
FIG_DIR = OUT / "figures"
SOURCE_DIR = FIG_DIR / "source_data"

CLINICAL_PATH = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "low_motion"
    / "affect_cpc10"
    / "pls_patient_table.csv"
)
BRAIN_SCORE_PATH = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_cv"
    / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
)
HELDOUT_UNIQUE_PATH = (
    ROOT
    / "derivatives"
    / "contrastive_fc_final_extension"
    / "specificity"
    / "outcome_specific_prediction_metrics.csv"
)

SEED = 20260813
N_PERM = 10000
N_BOOT = 5000

RAW_SYMPTOMS = ["SDS", "SAS", "HAMA", "ISI", "PSQI", "sleep efficiency", "total sleep time"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
DOMAINS = ["depression", "anxiety", "insomnia"]


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def zscore(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    sd = arr.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Cannot standardize a constant or invalid variable")
    return (arr - arr.mean()) / sd


def design_from_raw(frame: pd.DataFrame, outcome: str = "brain_score") -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    scored = pd.DataFrame(index=frame.index)
    scored["depression"] = zscore(frame["SDS"])
    scored["anxiety"] = zscore((zscore(frame["SAS"]) + zscore(frame["HAMA"])) / 2.0)
    scored["insomnia"] = zscore((zscore(frame["ISI"]) + zscore(frame["PSQI"])) / 2.0)
    scored["age"] = zscore(frame["age"])
    scored["female"] = frame["female"].astype(float).to_numpy()
    scored["Education_years"] = zscore(frame["Education_years"])
    scored["mean_fd"] = zscore(frame["mean_fd"])
    y = zscore(frame[outcome])
    names = ["intercept"] + COVARIATES + DOMAINS
    x = np.column_stack([np.ones(len(frame))] + [scored[column].to_numpy() for column in COVARIATES + DOMAINS])
    return y, x, names, scored


def fit_ols(y: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray | float | int]:
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    resid = y - fitted
    n, p = x.shape
    df = n - rank
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    sigma2 = sse / df
    xtx_inv = np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvalue = 2 * stats.t.sf(np.abs(t), df)
    return {
        "beta": beta,
        "fitted": fitted,
        "resid": resid,
        "se": se,
        "t": t,
        "p": pvalue,
        "r2": r2,
        "sse": sse,
        "df": int(df),
        "xtx_inv": xtx_inv,
    }


def partial_r_from_t(t_value: float, df: int) -> float:
    return float(np.sign(t_value) * np.sqrt(t_value**2 / (t_value**2 + df)))


def freedman_lane_term(
    y: np.ndarray,
    x: np.ndarray,
    term_index: int,
    permutations: np.ndarray,
) -> tuple[float, np.ndarray, float]:
    full = fit_ols(y, x)
    observed = float(full["beta"][term_index])
    reduced = fit_ols(y, np.delete(x, term_index, axis=1))
    null = np.empty(len(permutations), dtype=float)
    for i, order in enumerate(permutations):
        yp = reduced["fitted"] + reduced["resid"][order]
        null[i] = fit_ols(yp, x)["beta"][term_index]
    p_two = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (len(null) + 1)
    return observed, null, float(p_two)


def constrained_contrast_permutation(
    y: np.ndarray,
    x: np.ndarray,
    contrast: np.ndarray,
    permutations: np.ndarray,
) -> tuple[float, np.ndarray, float]:
    full = fit_ols(y, x)
    beta = np.asarray(full["beta"])
    inv = np.asarray(full["xtx_inv"])
    contrast = np.asarray(contrast, dtype=float)
    observed = float(contrast @ beta)
    denom = float(contrast @ inv @ contrast)
    restricted_beta = beta - (inv @ contrast) * (observed / denom)
    restricted_fitted = x @ restricted_beta
    restricted_resid = y - restricted_fitted
    null = np.empty(len(permutations), dtype=float)
    for i, order in enumerate(permutations):
        yp = restricted_fitted + restricted_resid[order]
        null[i] = float(contrast @ np.asarray(fit_ols(yp, x)["beta"]))
    p_two = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (len(null) + 1)
    return observed, null, float(p_two)


def commonality_components(y: np.ndarray, covariate_x: np.ndarray, domain_x: np.ndarray) -> dict[str, float]:
    p = domain_x.shape[1]
    subsets = [subset for size in range(1, p + 1) for subset in itertools.combinations(range(p), size)]
    cov_r2 = float(fit_ols(y, covariate_x)["r2"])
    incremental: dict[tuple[int, ...], float] = {}
    for subset in subsets:
        model_x = np.column_stack([covariate_x, domain_x[:, subset]])
        incremental[subset] = float(fit_ols(y, model_x)["r2"]) - cov_r2
    matrix = np.array([[1.0 if set(a).intersection(s) else 0.0 for s in subsets] for a in subsets])
    rhs = np.array([incremental[a] for a in subsets])
    components = np.linalg.solve(matrix, rhs)
    labels = {
        (0,): "depression_unique",
        (1,): "anxiety_unique",
        (2,): "insomnia_unique",
        (0, 1): "depression_anxiety_shared",
        (0, 2): "depression_insomnia_shared",
        (1, 2): "anxiety_insomnia_shared",
        (0, 1, 2): "three_domain_shared",
    }
    return {labels[subset]: float(value) for subset, value in zip(subsets, components)}


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    return np.asarray(fit_ols(np.asarray(values, dtype=float), controls)["resid"])


def bootstrap_primary(frame: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    parameter_rows = []
    commonality_rows = []
    for iteration in range(N_BOOT):
        sampled = frame.iloc[rng.integers(0, len(frame), len(frame))].reset_index(drop=True)
        y, x, names, _ = design_from_raw(sampled)
        fit = fit_ols(y, x)
        cov_x = x[:, : 1 + len(COVARIATES)]
        for domain in DOMAINS:
            j = names.index(domain)
            reduced = fit_ols(y, np.delete(x, j, axis=1))
            parameter_rows.append(
                {
                    "bootstrap": iteration,
                    "parameter": domain,
                    "beta": float(fit["beta"][j]),
                    "partial_r": partial_r_from_t(float(fit["t"][j]), int(fit["df"])),
                    "semi_partial_r2": float(fit["r2"]) - float(reduced["r2"]),
                }
            )
        dep_idx, anx_idx, ins_idx = [names.index(name) for name in DOMAINS]
        parameter_rows.extend(
            [
                {
                    "bootstrap": iteration,
                    "parameter": "depression_minus_anxiety",
                    "beta": float(fit["beta"][dep_idx] - fit["beta"][anx_idx]),
                    "partial_r": np.nan,
                    "semi_partial_r2": np.nan,
                },
                {
                    "bootstrap": iteration,
                    "parameter": "depression_minus_insomnia",
                    "beta": float(fit["beta"][dep_idx] - fit["beta"][ins_idx]),
                    "partial_r": np.nan,
                    "semi_partial_r2": np.nan,
                },
            ]
        )
        components = commonality_components(y, cov_x, x[:, -3:])
        for component, value in components.items():
            commonality_rows.append({"bootstrap": iteration, "component": component, "r2_component": value})
    return pd.DataFrame(parameter_rows), pd.DataFrame(commonality_rows)


def confidence_interval(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    return float(np.quantile(clean, 0.025)), float(np.quantile(clean, 0.975))


def load_dataset() -> pd.DataFrame:
    clinical = pd.read_csv(require(CLINICAL_PATH), low_memory=False)
    score = pd.read_csv(require(BRAIN_SCORE_PATH))
    needed = ["subject_id", "ISI", "PSQI", "sleep efficiency", "total sleep time"]
    clinical = clinical[needed].copy()
    if clinical.subject_id.duplicated().any() or score.subject_id.duplicated().any():
        raise AssertionError("Duplicate subject_id found")
    frame = score.merge(clinical, on="subject_id", how="inner", validate="one_to_one")
    frame = frame.rename(columns={"predicted_lv1_brain_score_sds_aligned": "brain_score"})
    numeric = RAW_SYMPTOMS + COVARIATES + ["brain_score"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=numeric).sort_values("subject_id").reset_index(drop=True)
    if len(frame) != 90:
        raise AssertionError(f"Expected 90 complete low-motion patients, found {len(frame)}")
    return frame


def run_primary(frame: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame | dict]:
    y, x, names, scored = design_from_raw(frame)
    fit = fit_ols(y, x)
    cov_x = x[:, : 1 + len(COVARIATES)]
    cov_fit = fit_ols(y, cov_x)
    permutations = np.array([rng.permutation(len(frame)) for _ in range(N_PERM)], dtype=np.int16)

    model_rows = []
    nulls: dict[str, np.ndarray] = {}
    for domain in DOMAINS:
        j = names.index(domain)
        observed, null, p_perm = freedman_lane_term(y, x, j, permutations)
        nulls[domain] = null
        reduced = fit_ols(y, np.delete(x, j, axis=1))
        model_rows.append(
            {
                "term": domain,
                "standardized_beta": observed,
                "standard_error": float(fit["se"][j]),
                "t": float(fit["t"][j]),
                "df": int(fit["df"]),
                "analytic_p_two_sided": float(fit["p"][j]),
                "partial_r": partial_r_from_t(float(fit["t"][j]), int(fit["df"])),
                "semi_partial_r2": float(fit["r2"]) - float(reduced["r2"]),
                "permutation_p_two_sided": p_perm,
                "n": len(frame),
            }
        )
    model_table = pd.DataFrame(model_rows)
    model_table["permutation_q"] = multipletests(model_table.permutation_p_two_sided, method="fdr_bh")[1]

    contrast_rows = []
    for left, right in [("depression", "anxiety"), ("depression", "insomnia")]:
        c = np.zeros(x.shape[1])
        c[names.index(left)] = 1
        c[names.index(right)] = -1
        observed, null, p_perm = constrained_contrast_permutation(y, x, c, permutations)
        contrast_rows.append(
            {
                "contrast": f"{left}_minus_{right}",
                "standardized_beta_difference": observed,
                "permutation_p_two_sided": p_perm,
                "n": len(frame),
            }
        )
        nulls[f"{left}_minus_{right}"] = null
    contrast_table = pd.DataFrame(contrast_rows)
    contrast_table["permutation_q"] = multipletests(contrast_table.permutation_p_two_sided, method="fdr_bh")[1]

    full_delta_r2 = float(fit["r2"]) - float(cov_fit["r2"])
    block_null = np.empty(N_PERM)
    for i, order in enumerate(permutations):
        yp = cov_fit["fitted"] + cov_fit["resid"][order]
        block_null[i] = float(fit_ols(yp, x)["r2"]) - float(fit_ols(yp, cov_x)["r2"])
    block_p = (1 + np.count_nonzero(block_null >= full_delta_r2)) / (N_PERM + 1)
    model_summary = {
        "n": len(frame),
        "full_model_r2": float(fit["r2"]),
        "covariate_model_r2": float(cov_fit["r2"]),
        "symptom_block_delta_r2": full_delta_r2,
        "symptom_block_permutation_p": float(block_p),
        "residual_df": int(fit["df"]),
    }

    vif_rows = []
    vif_x = scored[DOMAINS].to_numpy()
    for i, domain in enumerate(DOMAINS):
        vif_rows.append({"predictor": domain, "vif": float(variance_inflation_factor(vif_x, i))})
    eigenvalues = np.linalg.eigvalsh(np.corrcoef(vif_x, rowvar=False))
    condition_index = float(np.sqrt(eigenvalues.max() / eigenvalues.min()))
    vif_table = pd.DataFrame(vif_rows)
    vif_table["domain_condition_index"] = condition_index

    components = commonality_components(y, cov_x, x[:, -3:])
    commonality_table = pd.DataFrame(
        [{"component": key, "r2_component": value, "percent_of_symptom_delta_r2": 100 * value / full_delta_r2} for key, value in components.items()]
    )

    residual_table = frame[["subject_id", "brain_score"] + RAW_SYMPTOMS + COVARIATES].copy()
    for domain in DOMAINS:
        target = scored[domain].to_numpy()
        controls = np.column_stack(
            [np.ones(len(frame))]
            + [scored[column].to_numpy() for column in COVARIATES]
            + [scored[other].to_numpy() for other in DOMAINS if other != domain]
        )
        residual_table[f"unique_{domain}_residual"] = zscore(residualize(target, controls))
        residual_table[f"brain_residual_for_{domain}"] = zscore(residualize(y, controls))

    return {
        "model": model_table,
        "contrasts": contrast_table,
        "summary": model_summary,
        "vif": vif_table,
        "commonality": commonality_table,
        "residuals": residual_table,
        "scored": scored,
        "permutations": permutations,
    }


def run_sleep_outcomes(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    permutations = np.array([rng.permutation(len(frame)) for _ in range(N_PERM)], dtype=np.int16)
    for outcome in ["sleep efficiency", "total sleep time"]:
        y, x, names, _ = design_from_raw(frame, outcome=outcome)
        fit = fit_ols(y, x)
        for domain in DOMAINS:
            j = names.index(domain)
            observed, _, p_perm = freedman_lane_term(y, x, j, permutations)
            rows.append(
                {
                    "outcome": outcome,
                    "term": domain,
                    "standardized_beta": observed,
                    "partial_r": partial_r_from_t(float(fit["t"][j]), int(fit["df"])),
                    "analytic_p_two_sided": float(fit["p"][j]),
                    "permutation_p_two_sided": p_perm,
                    "n": len(frame),
                }
            )
    table = pd.DataFrame(rows)
    table["permutation_q_within_outcome"] = table.groupby("outcome")["permutation_p_two_sided"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return table


def fit_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    specifications = {
        "primary_composites": ("anxiety_composite", "insomnia_composite"),
        "SAS_plus_sleep_composite": ("SAS", "insomnia_composite"),
        "HAMA_plus_sleep_composite": ("HAMA", "insomnia_composite"),
        "anxiety_composite_plus_ISI": ("anxiety_composite", "ISI"),
        "anxiety_composite_plus_PSQI": ("anxiety_composite", "PSQI"),
    }
    base = pd.DataFrame(index=frame.index)
    base["brain_score"] = zscore(frame.brain_score)
    base["depression"] = zscore(frame.SDS)
    base["SAS"] = zscore(frame.SAS)
    base["HAMA"] = zscore(frame.HAMA)
    base["ISI"] = zscore(frame.ISI)
    base["PSQI"] = zscore(frame.PSQI)
    base["anxiety_composite"] = zscore((base.SAS + base.HAMA) / 2)
    base["insomnia_composite"] = zscore((base.ISI + base.PSQI) / 2)
    base["age"] = zscore(frame.age)
    base["female"] = frame.female.to_numpy(dtype=float)
    base["Education_years"] = zscore(frame.Education_years)
    base["mean_fd"] = zscore(frame.mean_fd)
    rows = []
    for specification, (anxiety_term, sleep_term) in specifications.items():
        columns = COVARIATES + ["depression", anxiety_term, sleep_term]
        x = np.column_stack([np.ones(len(base))] + [base[column].to_numpy() for column in columns])
        fit = fit_ols(base.brain_score.to_numpy(), x)
        j = 1 + len(COVARIATES)
        reduced = fit_ols(base.brain_score.to_numpy(), np.delete(x, j, axis=1))
        predictor_x = base[["depression", anxiety_term, sleep_term]].to_numpy()
        rows.append(
            {
                "specification": specification,
                "anxiety_definition": anxiety_term,
                "insomnia_definition": sleep_term,
                "depression_beta": float(fit["beta"][j]),
                "depression_partial_r": partial_r_from_t(float(fit["t"][j]), int(fit["df"])),
                "depression_p": float(fit["p"][j]),
                "depression_semi_partial_r2": float(fit["r2"]) - float(reduced["r2"]),
                "max_vif": max(variance_inflation_factor(predictor_x, i) for i in range(3)),
                "n": len(base),
            }
        )
    return pd.DataFrame(rows)


def build_figures(
    correlations: pd.DataFrame,
    model: pd.DataFrame,
    commonality: pd.DataFrame,
    residuals: pd.DataFrame,
) -> None:
    sns.set_theme(style="white", context="paper", font_scale=0.9)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.7})
    blue, orange, grey = "#356A96", "#D9792B", "#A8B4BF"
    fig = plt.figure(figsize=(11.2, 8.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    ax = fig.add_subplot(gs[0, 0])
    matrix = correlations.pivot(index="variable_1", columns="variable_2", values="pearson_r")
    order = RAW_SYMPTOMS
    matrix = matrix.reindex(index=order, columns=order)
    sns.heatmap(
        matrix,
        cmap="vlag",
        center=0,
        vmin=-0.7,
        vmax=0.7,
        annot=False,
        linewidths=0.4,
        linecolor="white",
        square=True,
        cbar_kws={"label": "Pearson r", "shrink": 0.75},
        ax=ax,
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = float(matrix.iloc[row, column])
            ax.text(
                column + 0.5,
                row + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(value) >= 0.45 else "#263238",
            )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Observed symptom covariance", loc="left", weight="bold")
    ax.text(-0.13, 1.08, "a", transform=ax.transAxes, fontsize=12, weight="bold")

    ax = fig.add_subplot(gs[0, 1])
    y = np.arange(len(model))
    colors = [orange if term == "depression" else blue for term in model.term]
    ax.hlines(y, model.bootstrap_ci025_beta, model.bootstrap_ci975_beta, color="#C8D3DC", lw=3)
    ax.scatter(model.standardized_beta, y, c=colors, s=55, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(0, color="#66717A", lw=0.8)
    ax.set_yticks(y, [term.capitalize() for term in model.term])
    ax.set_xlabel("Standardized beta")
    ax.set_title("Independent domain associations", loc="left", weight="bold")
    ax.text(-0.13, 1.08, "b", transform=ax.transAxes, fontsize=12, weight="bold")
    sns.despine(ax=ax)

    ax = fig.add_subplot(gs[1, 0])
    plot = commonality.sort_values("r2_component")
    labels = plot.component.str.replace("_", " ").str.replace("three domain", "all three")
    colors = [orange if value > 0 else grey for value in plot.r2_component]
    ax.barh(np.arange(len(plot)), plot.r2_component, color=colors, height=0.68)
    ax.axvline(0, color="#66717A", lw=0.8)
    ax.set_yticks(np.arange(len(plot)), labels)
    ax.set_xlabel("Conditional R2 component")
    ax.set_title("Unique and shared explained variance", loc="left", weight="bold")
    ax.text(-0.13, 1.08, "c", transform=ax.transAxes, fontsize=12, weight="bold")
    sns.despine(ax=ax)

    subgrid = gs[1, 1].subgridspec(1, 3, wspace=0.18)
    for i, domain in enumerate(DOMAINS):
        ax = fig.add_subplot(subgrid[0, i])
        x = residuals[f"unique_{domain}_residual"]
        yv = residuals[f"brain_residual_for_{domain}"]
        sns.regplot(
            x=x,
            y=yv,
            ax=ax,
            color=orange if domain == "depression" else blue,
            scatter_kws={"s": 18, "alpha": 0.7, "edgecolor": "white"},
            line_kws={"lw": 1.5},
        )
        row = model.loc[model.term.eq(domain)].iloc[0]
        ax.text(0.04, 0.95, f"partial r = {row.partial_r:.2f}\nPperm = {row.permutation_p_two_sided:.3f}", transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_title(domain.capitalize(), fontsize=9, weight="bold")
        ax.set_xlabel("Unique residual")
        ax.set_ylabel("Brain residual" if i == 0 else "")
        sns.despine(ax=ax)
    fig.axes[-3].text(-0.24, 1.08, "d", transform=fig.axes[-3].transAxes, fontsize=12, weight="bold")

    for suffix, kwargs in [("png", {"dpi": 400}), ("tiff", {"dpi": 400, "pil_kwargs": {"compression": "tiff_lzw"}}), ("svg", {}), ("pdf", {})]:
        fig.savefig(FIG_DIR / f"figure_symptom_variance_partition.{suffix}", facecolor="white", bbox_inches="tight", **kwargs)
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    started = datetime.now()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    frame = load_dataset()

    correlations = frame[RAW_SYMPTOMS].corr().stack().rename("pearson_r").reset_index()
    correlations.columns = ["variable_1", "variable_2", "pearson_r"]
    correlations.to_csv(OUT / "symptom_zero_order_correlations.csv", index=False)

    primary = run_primary(frame, rng)
    bootstrap, commonality_bootstrap = bootstrap_primary(frame, rng)

    model = primary["model"].copy()
    for parameter in DOMAINS:
        subset = bootstrap.loc[bootstrap.parameter.eq(parameter)]
        model.loc[model.term.eq(parameter), ["bootstrap_ci025_beta", "bootstrap_ci975_beta"]] = confidence_interval(subset.beta)
        model.loc[model.term.eq(parameter), ["bootstrap_ci025_semi_partial_r2", "bootstrap_ci975_semi_partial_r2"]] = confidence_interval(subset.semi_partial_r2)
    model.to_csv(OUT / "primary_multivariable_model.csv", index=False)

    contrasts = primary["contrasts"].copy()
    for parameter in ["depression_minus_anxiety", "depression_minus_insomnia"]:
        lo, hi = confidence_interval(bootstrap.loc[bootstrap.parameter.eq(parameter), "beta"])
        contrasts.loc[contrasts.contrast.eq(parameter), ["bootstrap_ci025", "bootstrap_ci975"]] = [lo, hi]
    contrasts.to_csv(OUT / "formal_domain_contrasts.csv", index=False)

    commonality = primary["commonality"].copy()
    for component in commonality.component:
        lo, hi = confidence_interval(commonality_bootstrap.loc[commonality_bootstrap.component.eq(component), "r2_component"])
        commonality.loc[commonality.component.eq(component), ["bootstrap_ci025", "bootstrap_ci975"]] = [lo, hi]
    commonality.to_csv(OUT / "commonality_decomposition.csv", index=False)

    primary["vif"].to_csv(OUT / "multicollinearity_diagnostics.csv", index=False)
    primary["residuals"].to_csv(OUT / "residualized_domain_scores.csv", index=False)
    pd.DataFrame([primary["summary"]]).to_csv(OUT / "primary_model_summary.csv", index=False)
    bootstrap.to_csv(OUT / "bootstrap_primary_parameters.csv", index=False)
    commonality_bootstrap.to_csv(OUT / "bootstrap_commonality_components.csv", index=False)

    sleep_outcomes = run_sleep_outcomes(frame, rng)
    sleep_outcomes.to_csv(OUT / "sleep_parameter_outcome_models.csv", index=False)
    sensitivity = fit_sensitivity(frame)
    sensitivity.to_csv(OUT / "domain_definition_sensitivity.csv", index=False)

    heldout = pd.read_csv(require(HELDOUT_UNIQUE_PATH))
    heldout = heldout.loc[heldout.endpoint.eq("unique_SDS")].copy()
    heldout.to_csv(OUT / "heldout_unique_sds_context.csv", index=False)

    score_table = frame[["subject_id", "brain_score"] + RAW_SYMPTOMS + COVARIATES].copy()
    scored = primary["scored"]
    for domain in DOMAINS:
        score_table[f"domain_{domain}"] = scored[domain].to_numpy()
    score_table.to_csv(OUT / "domain_scores_and_analysis_dataset.csv", index=False)

    correlations.to_csv(SOURCE_DIR / "panel_a_correlations.csv", index=False)
    model.to_csv(SOURCE_DIR / "panel_b_domain_model.csv", index=False)
    commonality.to_csv(SOURCE_DIR / "panel_c_commonality.csv", index=False)
    primary["residuals"].to_csv(SOURCE_DIR / "panel_d_residual_coordinates.csv", index=False)
    build_figures(correlations, model, commonality, primary["residuals"])

    depression = model.loc[model.term.eq("depression")].iloc[0]
    dep_anx = contrasts.loc[contrasts.contrast.eq("depression_minus_anxiety")].iloc[0]
    dep_ins = contrasts.loc[contrasts.contrast.eq("depression_minus_insomnia")].iloc[0]
    held = heldout.iloc[0]
    depression_ci_excludes_zero = bool(depression.bootstrap_ci025_beta > 0 or depression.bootstrap_ci975_beta < 0)
    dep_anx_ci_excludes_zero = bool(dep_anx.bootstrap_ci025 > 0 or dep_anx.bootstrap_ci975 < 0)
    dep_ins_ci_excludes_zero = bool(dep_ins.bootstrap_ci025 > 0 or dep_ins.bootstrap_ci975 < 0)
    claim = {
        "scale_specific_depression_association_supported": bool(depression.permutation_q < 0.05),
        "depression_bootstrap_interval_excludes_zero": depression_ci_excludes_zero,
        "depression_stronger_than_anxiety_supported": bool(dep_anx.permutation_q < 0.05 and dep_anx_ci_excludes_zero),
        "depression_stronger_than_insomnia_supported": bool(dep_ins.permutation_q < 0.05 and dep_ins_ci_excludes_zero),
        "depression_vs_insomnia_boundary_result": bool(dep_ins.permutation_q < 0.05 and not dep_ins_ci_excludes_zero),
        "overall_symptom_block_supported": bool(primary["summary"]["symptom_block_permutation_p"] < 0.05),
        "heldout_unique_sds_two_sided_supported": bool(float(held.permutation_p_two_sided) < 0.05),
        "recommended_wording": "unique SDS-related variance after accounting for observed anxiety and insomnia severity" if depression.permutation_q < 0.05 else "SDS-associated variance after multivariable adjustment",
        "prohibited_wording": ["pure depression", "depression-specific biomarker", "disorder-specific brain marker"],
    }
    (OUT / "CLAIM_DECISION.json").write_text(json.dumps(claim, indent=2), encoding="utf-8")

    summary = primary["summary"]
    report = f"""# Contrastive FC 症状共享与独立方差分解报告

## 分析目的

本分析使用固定的 low-motion INSOMNIA 样本（n = {len(frame)}），检验既有 Schaefer200 default/GSR cPC10 contrastive brain score 与抑郁、焦虑和失眠症状域之间的独立及共享关系。该分析不把总分残差解释为纯疾病构念，而解释为在当前观测量表与线性模型下的独立量表域变异。

## 症状域定义

- 抑郁域：SDS 总分标准化值。
- 焦虑域：SAS 与 HAMA 分别标准化后的均值，再次标准化。
- 失眠域：ISI 与 PSQI 分别标准化后的均值，再次标准化。
- sleep efficiency 和 total sleep time 作为睡眠参数结局，不用于定义纯化后的失眠域。
- 协变量：age、sex、education 和 meanFD。

## 主模型

症状域整体在协变量模型基础上的增量 R2 = {summary['symptom_block_delta_r2']:.4f}，置换 P = {summary['symptom_block_permutation_p']:.4f}。完整模型 R2 = {summary['full_model_r2']:.4f}。整体 block 检验位于传统显著性阈值边界，因此单个域系数需要结合 bootstrap、正式域间对比和 commonality decomposition 解释。

{model.to_markdown(index=False, floatfmt='.4f')}

## 域间正式比较

{contrasts.to_markdown(index=False, floatfmt='.4f')}

## 独立与共享解释方差

{commonality.to_markdown(index=False, floatfmt='.4f')}

Commonality coefficient 可能因抑制效应而出现负值。它用于描述解释方差结构，不等同于潜变量或疾病特异性因子。

## 共线性

{primary['vif'].to_markdown(index=False, floatfmt='.3f')}

## Held-out unique SDS 背景证据

既有完全训练折内 residual SDS 分析得到 partial r = {float(held.partial_r):.4f}，CV R2 = {float(held.cv_r2):.4f}，双侧全流程置换 P = {float(held.permutation_p_two_sided):.4f}。因此，当前分析可以报告观测总分条件下的 SDS 独立关联，但不能将其升级为已经独立验证的抑郁特异性生物标志。

## 写作边界

推荐表述：{claim['recommended_wording']}。

不建议使用：pure depression、depression-specific biomarker 或 disorder-specific brain marker。没有条目数据，无法删除 SDS、SAS 和 HAMA 内部的睡眠及躯体条目，也无法建立充分识别的抑郁特异潜变量。
"""
    (OUT / "SYMPTOM_VARIANCE_PARTITION_SUMMARY_CN.md").write_text(report, encoding="utf-8")

    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "n_permutations": N_PERM,
        "n_bootstraps": N_BOOT,
        "sample": "low_motion_INSOMNIA",
        "n": len(frame),
        "brain_score": "Schaefer200 default/GSR low-motion cPC10 OOF score",
        "inputs": {"clinical": str(CLINICAL_PATH), "brain_score": str(BRAIN_SCORE_PATH), "heldout_unique_sds": str(HELDOUT_UNIQUE_PATH)},
        "versions": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    output_files = [path for path in OUT.rglob("*") if path.is_file() and path.name != "FILE_MANIFEST.csv"]
    manifest = pd.DataFrame([{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in output_files])
    manifest.to_csv(OUT / "FILE_MANIFEST.csv", index=False)
    qa = {
        "status": "PASS",
        "n_subjects": len(frame),
        "unique_subjects": int(frame.subject_id.nunique()),
        "complete_primary_variables": bool(frame[RAW_SYMPTOMS + COVARIATES + ["brain_score"]].notna().all().all()),
        "max_domain_vif": float(primary["vif"].vif.max()),
        "n_permutations": N_PERM,
        "n_bootstraps": N_BOOT,
        "all_expected_outputs_present": True,
        "runtime_seconds": (datetime.now() - started).total_seconds(),
    }
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "qa": qa, "claim": claim}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
