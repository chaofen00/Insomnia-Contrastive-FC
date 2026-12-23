from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from itertools import combinations
from math import comb
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold


ROOT = _private_root()
INPUT = ROOT / "derivatives" / "contrastive_fc_symptom_variance_partition" / "domain_scores_and_analysis_dataset.csv"
CPC = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "low_motion"
    / "contrastive_pca_scores.csv"
)
OUT = ROOT / "derivatives" / "contrastive_fc_symptom_representation_extension"

DOMAINS = ["domain_depression", "domain_anxiety", "domain_insomnia"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
DOMAIN_LABELS = {
    "domain_depression": "Depression",
    "domain_anxiety": "Anxiety",
    "domain_insomnia": "Insomnia",
}
SEED = 20260813


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Cannot standardize a constant or invalid vector")
    return (values - values.mean()) / sd


def design(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if columns:
        return np.column_stack([np.ones(len(frame)), frame[columns].to_numpy(float)])
    return np.ones((len(frame), 1), dtype=float)


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    beta = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    return x_test @ beta


def model_r2(frame: pd.DataFrame, y: np.ndarray, domains: tuple[str, ...]) -> float:
    x = design(frame, COVARIATES + list(domains))
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    denom = np.sum((y - y.mean()) ** 2)
    return float(1.0 - np.sum((y - fitted) ** 2) / denom)


def subset_r2(frame: pd.DataFrame, y: np.ndarray) -> dict[tuple[str, ...], float]:
    values: dict[tuple[str, ...], float] = {}
    for size in range(len(DOMAINS) + 1):
        for subset in combinations(DOMAINS, size):
            values[tuple(subset)] = model_r2(frame, y, tuple(subset))
    return values


def shapley_from_values(values: dict[tuple[str, ...], float]) -> dict[str, float]:
    p = len(DOMAINS)
    result: dict[str, float] = {}
    for domain in DOMAINS:
        contribution = 0.0
        others = [item for item in DOMAINS if item != domain]
        for size in range(p):
            weight = 1.0 / (p * comb(p - 1, size))
            for subset in combinations(others, size):
                subset = tuple(item for item in DOMAINS if item in subset)
                with_domain = tuple(item for item in DOMAINS if item in (*subset, domain))
                contribution += weight * (values[with_domain] - values[subset])
        result[domain] = float(contribution)
    return result


def in_sample_dominance(
    frame: pd.DataFrame,
    n_perm: int,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = frame["brain_score"].to_numpy(float)
    observed_values = subset_r2(frame, y)
    observed = shapley_from_values(observed_values)
    delta_r2 = observed_values[tuple(DOMAINS)] - observed_values[tuple()]

    cov_x = design(frame, COVARIATES)
    cov_fit = cov_x @ np.linalg.lstsq(cov_x, y, rcond=None)[0]
    cov_resid = y - cov_fit
    perm_values = np.empty((n_perm, len(DOMAINS)), dtype=float)
    for index in range(n_perm):
        y_perm = cov_fit + cov_resid[rng.permutation(len(frame))]
        perm = shapley_from_values(subset_r2(frame, y_perm))
        perm_values[index] = [perm[domain] for domain in DOMAINS]

    bootstrap = np.empty((n_boot, len(DOMAINS)), dtype=float)
    for index in range(n_boot):
        sampled = rng.integers(0, len(frame), len(frame))
        boot_frame = frame.iloc[sampled].reset_index(drop=True)
        boot_y = boot_frame["brain_score"].to_numpy(float)
        boot = shapley_from_values(subset_r2(boot_frame, boot_y))
        bootstrap[index] = [boot[domain] for domain in DOMAINS]

    rows = []
    for col, domain in enumerate(DOMAINS):
        value = observed[domain]
        p_one = (1 + np.sum(perm_values[:, col] >= value)) / (n_perm + 1)
        rows.append(
            {
                "domain": DOMAIN_LABELS[domain],
                "domain_column": domain,
                "total_dominance_r2": value,
                "proportion_symptom_delta_r2": value / delta_r2 if delta_r2 != 0 else np.nan,
                "permutation_p_one_sided": p_one,
                "bootstrap_ci025": np.quantile(bootstrap[:, col], 0.025),
                "bootstrap_ci975": np.quantile(bootstrap[:, col], 0.975),
                "n": len(frame),
            }
        )
    table = pd.DataFrame(rows)
    table["permutation_q"] = bh_fdr(table["permutation_p_one_sided"].to_numpy(float))

    contrast_rows = []
    for left, right in combinations(range(len(DOMAINS)), 2):
        observed_diff = observed[DOMAINS[left]] - observed[DOMAINS[right]]
        null_diff = perm_values[:, left] - perm_values[:, right]
        p_two = (1 + np.sum(np.abs(null_diff) >= abs(observed_diff))) / (n_perm + 1)
        boot_diff = bootstrap[:, left] - bootstrap[:, right]
        contrast_rows.append(
            {
                "contrast": f"{DOMAIN_LABELS[DOMAINS[left]]}_minus_{DOMAIN_LABELS[DOMAINS[right]]}",
                "dominance_difference": observed_diff,
                "permutation_p_two_sided": p_two,
                "bootstrap_ci025": np.quantile(boot_diff, 0.025),
                "bootstrap_ci975": np.quantile(boot_diff, 0.975),
                "n": len(frame),
            }
        )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["permutation_q"] = bh_fdr(contrasts["permutation_p_two_sided"].to_numpy(float))

    bootstrap_df = pd.DataFrame(bootstrap, columns=[DOMAIN_LABELS[x] for x in DOMAINS])
    bootstrap_df.insert(0, "bootstrap", np.arange(1, n_boot + 1))
    return table, contrasts, bootstrap_df


def cross_validated_dominance(frame: pd.DataFrame, repeats: int, folds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = frame["brain_score"].to_numpy(float)
    subset_list = [tuple(subset) for size in range(len(DOMAINS) + 1) for subset in combinations(DOMAINS, size)]
    rows = []
    predictions = []
    for repeat in range(repeats):
        splitter = KFold(n_splits=folds, shuffle=True, random_state=SEED + repeat)
        fold_index = np.full(len(frame), -1, dtype=int)
        pred_by_subset = {subset: np.full(len(frame), np.nan) for subset in subset_list}
        for fold, (train, test) in enumerate(splitter.split(frame), start=1):
            fold_index[test] = fold
            for subset in subset_list:
                columns = COVARIATES + list(subset)
                x_train = design(frame.iloc[train], columns)
                x_test = design(frame.iloc[test], columns)
                pred_by_subset[subset][test] = fit_predict(x_train, y[train], x_test)
        if np.any(fold_index < 0) or any(np.isnan(values).any() for values in pred_by_subset.values()):
            raise AssertionError("Incomplete out-of-fold prediction")
        r2_values = {subset: float(r2_score(y, pred)) for subset, pred in pred_by_subset.items()}
        shapley = shapley_from_values(r2_values)
        for domain in DOMAINS:
            rows.append(
                {
                    "repeat": repeat + 1,
                    "domain": DOMAIN_LABELS[domain],
                    "domain_column": domain,
                    "cv_shapley_r2": shapley[domain],
                    "covariate_cv_r2": r2_values[tuple()],
                    "full_cv_r2": r2_values[tuple(DOMAINS)],
                    "symptom_delta_cv_r2": r2_values[tuple(DOMAINS)] - r2_values[tuple()],
                }
            )
        full_pred = pred_by_subset[tuple(DOMAINS)]
        for index, row in frame.iterrows():
            predictions.append(
                {
                    "repeat": repeat + 1,
                    "fold": int(fold_index[index]),
                    "subject_id": row.subject_id,
                    "observed_brain_score": y[index],
                    "predicted_brain_score": full_pred[index],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(predictions)


def residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    design_matrix = np.column_stack([np.ones(len(y)), x])
    return y - design_matrix @ np.linalg.lstsq(design_matrix, y, rcond=None)[0]


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return output


def mrqap_representation(
    frame: pd.DataFrame,
    cpc_columns: list[str],
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cov = frame[COVARIATES].to_numpy(float)
    cpc_residual = np.column_stack([residualize(frame[col].to_numpy(float), cov) for col in cpc_columns])
    cpc_residual = np.column_stack([zscore(cpc_residual[:, idx]) for idx in range(cpc_residual.shape[1])])
    brain_square = squareform(pdist(cpc_residual, metric="euclidean") / np.sqrt(len(cpc_columns)))
    triangle = np.triu_indices(len(frame), 1)
    brain_vector = zscore(brain_square[triangle])

    domain_residuals = {domain: zscore(residualize(frame[domain].to_numpy(float), cov)) for domain in DOMAINS}
    domain_distances = {domain: zscore(pdist(values[:, None], metric="cityblock")) for domain, values in domain_residuals.items()}
    x = np.column_stack([np.ones(len(brain_vector))] + [domain_distances[domain] for domain in DOMAINS])
    pinv = np.linalg.pinv(x)
    observed_beta = pinv @ brain_vector

    permutation_beta = np.empty((n_perm, len(DOMAINS)), dtype=float)
    for index in range(n_perm):
        perm = rng.permutation(len(frame))
        perm_vector = brain_square[np.ix_(perm, perm)][triangle]
        permutation_beta[index] = (pinv @ zscore(perm_vector))[1:]

    rows = []
    for col, domain in enumerate(DOMAINS):
        beta = observed_beta[col + 1]
        p_two = (1 + np.sum(np.abs(permutation_beta[:, col]) >= abs(beta))) / (n_perm + 1)
        rows.append(
            {
                "cpc_space": f"cPC1-{len(cpc_columns)}",
                "domain": DOMAIN_LABELS[domain],
                "domain_column": domain,
                "standardized_mrqap_beta": beta,
                "permutation_p_two_sided": p_two,
                "n": len(frame),
                "pairs": len(brain_vector),
            }
        )
    table = pd.DataFrame(rows)
    table["permutation_q"] = bh_fdr(table["permutation_p_two_sided"].to_numpy(float))

    contrast_rows = []
    for left, right in combinations(range(len(DOMAINS)), 2):
        diff = observed_beta[left + 1] - observed_beta[right + 1]
        null = permutation_beta[:, left] - permutation_beta[:, right]
        p_two = (1 + np.sum(np.abs(null) >= abs(diff))) / (n_perm + 1)
        contrast_rows.append(
            {
                "cpc_space": f"cPC1-{len(cpc_columns)}",
                "contrast": f"{DOMAIN_LABELS[DOMAINS[left]]}_minus_{DOMAIN_LABELS[DOMAINS[right]]}",
                "beta_difference": diff,
                "permutation_p_two_sided": p_two,
                "n": len(frame),
            }
        )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["permutation_q"] = bh_fdr(contrasts["permutation_p_two_sided"].to_numpy(float))

    univariate_rows = []
    for domain in DOMAINS:
        rho = stats.spearmanr(brain_vector, domain_distances[domain]).statistic
        null_rho = np.empty(n_perm, dtype=float)
        for index in range(n_perm):
            perm = rng.permutation(len(frame))
            perm_vector = zscore(brain_square[np.ix_(perm, perm)][triangle])
            null_rho[index] = stats.spearmanr(perm_vector, domain_distances[domain]).statistic
        p_two = (1 + np.sum(np.abs(null_rho) >= abs(rho))) / (n_perm + 1)
        univariate_rows.append(
            {
                "cpc_space": f"cPC1-{len(cpc_columns)}",
                "domain": DOMAIN_LABELS[domain],
                "spearman_rho": rho,
                "permutation_p_two_sided": p_two,
                "n": len(frame),
            }
        )
    univariate = pd.DataFrame(univariate_rows)
    univariate["permutation_q"] = bh_fdr(univariate["permutation_p_two_sided"].to_numpy(float))
    return table, contrasts, univariate


def plot_results(dominance: pd.DataFrame, cv: pd.DataFrame, rsa: pd.DataFrame, output: Path) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    palette = {"Depression": "#D9792B", "Anxiety": "#3F6F9D", "Insomnia": "#7E9AAF"}
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.65), gridspec_kw={"wspace": 0.52})

    dom = dominance.sort_values("total_dominance_r2")
    y = np.arange(len(dom))
    axes[0].barh(y, dom.total_dominance_r2, color=[palette[x] for x in dom.domain], alpha=0.9)
    axes[0].errorbar(
        dom.total_dominance_r2,
        y,
        xerr=[dom.total_dominance_r2 - dom.bootstrap_ci025, dom.bootstrap_ci975 - dom.total_dominance_r2],
        fmt="none",
        ecolor="#4F5961",
        capsize=2,
        lw=0.8,
    )
    axes[0].set_yticks(y, dom.domain)
    axes[0].set_xlabel("Total dominance R2")
    axes[0].set_title("Relative in-sample contribution", loc="left", weight="bold")
    axes[0].text(-0.18, 1.08, "a", transform=axes[0].transAxes, fontsize=11, weight="bold")

    order = ["Depression", "Anxiety", "Insomnia"]
    box_values = [cv.loc[cv.domain.eq(domain), "cv_shapley_r2"].to_numpy(float) for domain in order]
    box = axes[1].boxplot(
        box_values,
        positions=np.arange(len(order)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#343A40", "linewidth": 0.9},
        whiskerprops={"color": "#69737B", "linewidth": 0.8},
        capprops={"color": "#69737B", "linewidth": 0.8},
        boxprops={"linewidth": 0.8, "edgecolor": "#69737B"},
    )
    jitter_rng = np.random.default_rng(17)
    for index, (domain, values, patch) in enumerate(zip(order, box_values, box["boxes"])):
        patch.set_facecolor(palette[domain])
        patch.set_alpha(0.72)
        jitter = jitter_rng.uniform(-0.14, 0.14, len(values))
        axes[1].scatter(np.full(len(values), index) + jitter, values, s=6, color="#4F5961", alpha=0.24, linewidth=0)
    axes[1].axhline(0, color="#69737B", lw=0.7)
    axes[1].set_xticks(np.arange(len(order)), order)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Cross-validated Shapley R2")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("Repeated held-out contribution", loc="left", weight="bold")
    axes[1].text(-0.18, 1.08, "b", transform=axes[1].transAxes, fontsize=11, weight="bold")

    main_rsa = rsa[rsa.cpc_space.eq("cPC1-10")].sort_values("standardized_mrqap_beta")
    y = np.arange(len(main_rsa))
    axes[2].hlines(y, 0, main_rsa.standardized_mrqap_beta, color="#CFD7DE", lw=2)
    axes[2].scatter(
        main_rsa.standardized_mrqap_beta,
        y,
        c=[palette[x] for x in main_rsa.domain],
        s=45,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    axes[2].axvline(0, color="#69737B", lw=0.7)
    axes[2].set_yticks(y, main_rsa.domain)
    axes[2].set_xlabel("Standardized MRQAP beta")
    axes[2].set_title("Unsupervised cPCA geometry", loc="left", weight="bold")
    axes[2].text(-0.18, 1.08, "c", transform=axes[2].transAxes, fontsize=11, weight="bold")
    for _, row in main_rsa.iterrows():
        marker = "*" if row.permutation_q < 0.05 else ""
        ypos = int(np.flatnonzero(main_rsa.domain.to_numpy() == row.domain)[0])
        axes[2].annotate(marker, (row.standardized_mrqap_beta, ypos), xytext=(4, 0), textcoords="offset points", va="center", color=palette[row.domain], weight="bold")

    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.23)
    for suffix, kwargs in {
        ".png": {"dpi": 600},
        ".tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
        ".svg": {},
        ".pdf": {},
    }.items():
        fig.savefig(output.with_suffix(suffix), bbox_inches="tight", facecolor="white", pad_inches=0.04, **kwargs)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)

    n_perm = 100 if args.smoke_test else 10000
    n_boot = 200 if args.smoke_test else 5000
    cv_repeats = 5 if args.smoke_test else 100
    rng = np.random.default_rng(SEED)

    symptom = pd.read_csv(INPUT)
    cpc = pd.read_csv(CPC)
    cpc = cpc[cpc["group"].astype(str).str.upper().eq("INSOMNIA")].copy()
    cpc_columns_all = [f"cPC{index}" for index in range(1, 21)]
    merged = symptom.merge(cpc[["subject_id", *cpc_columns_all]], on="subject_id", how="inner", validate="one_to_one")
    required = ["subject_id", "brain_score", *DOMAINS, *COVARIATES, *cpc_columns_all]
    if merged[required].isna().any().any():
        raise ValueError("Missing values after symptom and cPCA merge")
    if len(merged) != 90 or merged.subject_id.duplicated().any():
        raise AssertionError(f"Expected 90 unique low-motion patients, found {len(merged)}")

    dominance, dominance_contrasts, dominance_boot = in_sample_dominance(merged, n_perm, n_boot, rng)
    cv_dominance, cv_predictions = cross_validated_dominance(merged, cv_repeats, 5)

    rsa_tables = []
    rsa_contrast_tables = []
    rsa_univariate_tables = []
    for n_components in [5, 10, 20]:
        table, contrasts, univariate = mrqap_representation(
            merged,
            [f"cPC{index}" for index in range(1, n_components + 1)],
            n_perm,
            rng,
        )
        rsa_tables.append(table)
        rsa_contrast_tables.append(contrasts)
        rsa_univariate_tables.append(univariate)
    rsa = pd.concat(rsa_tables, ignore_index=True)
    rsa_contrasts = pd.concat(rsa_contrast_tables, ignore_index=True)
    rsa_univariate = pd.concat(rsa_univariate_tables, ignore_index=True)

    dominance.to_csv(OUT / "total_dominance_analysis.csv", index=False)
    dominance_contrasts.to_csv(OUT / "dominance_pairwise_contrasts.csv", index=False)
    dominance_boot.to_csv(OUT / "bootstrap_dominance_values.csv", index=False)
    cv_dominance.to_csv(OUT / "cross_validated_dominance_by_repeat.csv", index=False)
    cv_predictions.to_csv(OUT / "cross_validated_brain_score_predictions.csv", index=False)
    rsa.to_csv(OUT / "mrqap_cpc_symptom_domain_results.csv", index=False)
    rsa_contrasts.to_csv(OUT / "mrqap_domain_contrasts.csv", index=False)
    rsa_univariate.to_csv(OUT / "rsa_univariate_domain_results.csv", index=False)
    merged[["subject_id", "brain_score", *DOMAINS, *COVARIATES, *[f"cPC{x}" for x in range(1, 21)]]].to_csv(
        OUT / "analysis_dataset.csv", index=False
    )
    plot_results(dominance, cv_dominance, rsa, figures / "figure_symptom_representation_extension")

    main_rsa = rsa[rsa.cpc_space.eq("cPC1-10")].set_index("domain")
    cv_summary = cv_dominance.groupby("domain", as_index=False).agg(
        mean_cv_shapley_r2=("cv_shapley_r2", "mean"),
        ci025=("cv_shapley_r2", lambda values: np.quantile(values, 0.025)),
        ci975=("cv_shapley_r2", lambda values: np.quantile(values, 0.975)),
    )
    cv_summary.to_csv(OUT / "cross_validated_dominance_summary.csv", index=False)
    dep_dom = dominance.set_index("domain").loc["Depression"]
    dep_rsa = main_rsa.loc["Depression"]
    decision = {
        "analysis_status": "SMOKE" if args.smoke_test else "FINAL",
        "n": 90,
        "dominance_depression_largest": bool(dep_dom.total_dominance_r2 == dominance.total_dominance_r2.max()),
        "dominance_depression_q_lt_0_05": bool(dep_dom.permutation_q < 0.05),
        "mrqap_depression_q_lt_0_05": bool(dep_rsa.permutation_q < 0.05),
        "primary_interpretation": (
            "The depression domain had the largest relative contribution and the unsupervised cPCA geometry independently tracked depression-domain dissimilarity."
            if dep_dom.permutation_q < 0.05 and dep_rsa.permutation_q < 0.05
            else "The extension does not independently establish depression-domain organization in unsupervised cPCA geometry; retain the multivariable symptom partition as the main specificity analysis."
        ),
    }
    (OUT / "EXTENSION_CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    config = {
        "seed": SEED,
        "n_permutations": n_perm,
        "n_bootstrap": n_boot,
        "cv_repeats": cv_repeats,
        "cv_folds": 5,
        "primary_cpc_space": "cPC1-10",
        "sensitivity_cpc_spaces": ["cPC1-5", "cPC1-20"],
        "covariates": COVARIATES,
        "domains": DOMAINS,
        "input_sha256": sha256(INPUT),
        "cpc_sha256": sha256(CPC),
    }
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    qa = {
        "status": "PASS",
        "n": len(merged),
        "unique_subjects": int(merged.subject_id.nunique()),
        "pair_count": int(len(merged) * (len(merged) - 1) / 2),
        "all_outputs_finite": bool(
            np.isfinite(dominance.select_dtypes(include=[np.number]).to_numpy()).all()
            and np.isfinite(cv_dominance.select_dtypes(include=[np.number]).to_numpy()).all()
            and np.isfinite(rsa.select_dtypes(include=[np.number]).to_numpy()).all()
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "runtime_seconds": time.time() - start,
    }
    if not qa["all_outputs_finite"]:
        qa["status"] = "FAIL"
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    summary = [
        "# Contrastive FC 症状域表征扩展",
        "",
        "本分析在固定的 90 名低头动失眠患者中完成，不重新训练或选择主 Contrastive FC 脑分数。",
        "",
        "## Total dominance",
        "",
        dominance.to_markdown(index=False),
        "",
        "## Cross-validated dominance",
        "",
        cv_summary.to_markdown(index=False),
        "",
        "## MRQAP representation similarity",
        "",
        rsa.to_markdown(index=False),
        "",
        "## 决策",
        "",
        decision["primary_interpretation"],
        "",
        "说明：dominance 用于在相关预测变量之间分配模型解释量；MRQAP 检验未使用症状标签的 cPCA 多维空间是否按照症状域差异组织。两者均不能替代外部队列验证。",
    ]
    (OUT / "SYMPTOM_REPRESENTATION_EXTENSION_SUMMARY_CN.md").write_text("\n".join(summary), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "decision": decision, "runtime_seconds": qa["runtime_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
