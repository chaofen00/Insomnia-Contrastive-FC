from __future__ import annotations

import math
import time
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = _private_root()
OUT_DIR = ROOT / "derivatives" / "primary_model_supplement"
FIG_DIR = OUT_DIR / "figures"

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
PRIMARY_CONFIG = ("schaefer200", "default_gsr", "low_motion", 10)
NETWORK_CONFIGS = [
    ("schaefer200", "default_gsr", "low_motion", 10),
    ("schaefer200", "default_gsr", "main", 10),
    ("schaefer400", "default_gsr", "low_motion", 10),
    ("schaefer400", "default_gsr", "main", 10),
]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def md_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    headers = list(df.columns)
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(md_value(value) for value in row) + " |")
    return "\n".join(rows)


def covariate_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [np.ones(df.shape[0], dtype=float)]
    for cov in COVARIATES:
        values = pd.to_numeric(df[cov], errors="coerce").to_numpy(dtype=float)
        cols.append(values if cov == "female" else values - np.nanmean(values))
    return np.column_stack(cols)


def residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return y - x @ (np.linalg.pinv(x) @ y)


def partial_corr(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    method: str = "pearson",
) -> tuple[float, float, int]:
    cols = [x_col, y_col, *COVARIATES]
    work = df[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    n = work.shape[0]
    if n <= len(COVARIATES) + 4:
        return np.nan, np.nan, n
    x = work[x_col].to_numpy(dtype=float)
    y = work[y_col].to_numpy(dtype=float)
    if method == "spearman":
        x = stats.rankdata(x)
        y = stats.rankdata(y)
    cov = covariate_matrix(work)
    xr = residualize(x, cov)
    yr = residualize(y, cov)
    if np.nanstd(xr) < 1e-10 or np.nanstd(yr) < 1e-10:
        return np.nan, np.nan, n
    r = float(np.corrcoef(xr, yr)[0, 1])
    dfree = n - len(COVARIATES) - 2
    t = r * math.sqrt(dfree / max(1.0 - r * r, 1e-12))
    p = float(2 * stats.t.sf(abs(t), dfree))
    return r, p, n


def config_label(config: tuple[str, str, str, int]) -> str:
    atlas, strategy, analysis, n_cpcs = config
    return f"{atlas}_{strategy}_{analysis}_cpc{n_cpcs:02d}"


def cv_score_path(config: tuple[str, str, str, int]) -> Path:
    atlas, strategy, analysis, n_cpcs = config
    return ROOT / "derivatives" / "contrastive_fc_pls_cv" / f"ensemble_scores_{atlas}_{strategy}_{analysis}_cpc{n_cpcs:02d}.csv"


def load_cv_scores(config: tuple[str, str, str, int]) -> pd.DataFrame:
    path = cv_score_path(config)
    df = pd.read_csv(path)
    metric = f"brain_{config_label(config)}"
    df = df.rename(columns={"predicted_lv1_brain_score_sds_aligned": metric})
    table = pd.read_csv(ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "default_gsr" / "analysis_subject_table.csv")
    keep = ["subject_id", "PSQI", "ISI", "sleep efficiency", "total sleep time"]
    table = table.loc[table["group"].eq("INSOMNIA"), [col for col in keep if col in table.columns]].copy()
    for col in table.columns:
        if col != "subject_id":
            table[col] = pd.to_numeric(table[col], errors="coerce")
    return df.merge(table, on="subject_id", how="left")


def paths_for_network_config(config: tuple[str, str, str, int]) -> dict[str, Path]:
    atlas, strategy, analysis, n_cpcs = config
    if atlas == "schaefer200":
        base = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / atlas / strategy
        return {
            "cpc_loadings": base / analysis / "cpc_edge_loadings.npy",
            "edge_meta": base / "fc_edges" / "schaefer200_edge_metadata.csv",
            "block": base / analysis / f"affect_cpc{n_cpcs:02d}",
        }
    if atlas == "schaefer400":
        cbase = ROOT / "derivatives" / "contrastive_fc_pls" / strategy
        bbase = ROOT / "derivatives" / "contrastive_fc_pls_blocks" / strategy
        return {
            "cpc_loadings": cbase / analysis / "cpc_edge_loadings.npy",
            "edge_meta": cbase / "fc_edges" / "schaefer400_edge_metadata.csv",
            "block": bbase / analysis / f"affect_cpc{n_cpcs:02d}",
        }
    raise ValueError(atlas)


def signed_edge_weights(config: tuple[str, str, str, int]) -> tuple[pd.DataFrame, np.ndarray]:
    n_cpcs = config[3]
    paths = paths_for_network_config(config)
    edge_meta = pd.read_csv(paths["edge_meta"])
    cpc_load = np.load(paths["cpc_loadings"], mmap_mode="r")[:, :n_cpcs]
    x_weights = pd.read_csv(paths["block"] / "pls_brain_weights.csv", index_col=0).loc[
        [f"cPC{i}" for i in range(1, n_cpcs + 1)],
        "LV1",
    ].to_numpy(dtype=float)
    y_weights = pd.read_csv(paths["block"] / "pls_phenotype_weights.csv", index_col=0)
    sign = np.sign(float(y_weights.loc["SDS", "LV1"]))
    if sign == 0:
        sign = 1.0
    edge_weight = np.asarray(cpc_load @ x_weights, dtype=float) * sign
    edge_meta = edge_meta.copy()
    edge_meta["lv1_edge_weight_sds_aligned"] = edge_weight
    edge_meta["abs_lv1_edge_weight"] = np.abs(edge_weight)
    edge_meta["config"] = config_label(config)
    return edge_meta, edge_weight


def summarize_network_loadings() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_pairs = []
    all_edges_top = []
    pair_matrices = {}
    for config in NETWORK_CONFIGS:
        edge_meta, edge_weight = signed_edge_weights(config)
        cfg = config_label(config)
        grouped = (
            edge_meta.groupby("network_pair")
            .agg(
                n_edges=("lv1_edge_weight_sds_aligned", "size"),
                mean_signed_weight=("lv1_edge_weight_sds_aligned", "mean"),
                mean_abs_weight=("abs_lv1_edge_weight", "mean"),
                sum_abs_weight=("abs_lv1_edge_weight", "sum"),
                prop_positive=("lv1_edge_weight_sds_aligned", lambda x: float(np.mean(np.asarray(x) > 0))),
            )
            .reset_index()
        )
        grouped.insert(0, "config", cfg)
        grouped["rank_by_mean_abs"] = grouped["mean_abs_weight"].rank(ascending=False, method="min")
        all_pairs.append(grouped)
        all_edges_top.append(
            edge_meta.sort_values("abs_lv1_edge_weight", ascending=False)
            .head(250)
            [
                [
                    "config",
                    "edge_index",
                    "parcel_i",
                    "parcel_j",
                    "label_i",
                    "label_j",
                    "network_i",
                    "network_j",
                    "network_pair",
                    "lv1_edge_weight_sds_aligned",
                    "abs_lv1_edge_weight",
                ]
            ]
        )
        matrix = pd.Series(grouped["mean_signed_weight"].to_numpy(), index=grouped["network_pair"]).to_dict()
        pair_matrices[cfg] = matrix
    pair_summary = pd.concat(all_pairs, ignore_index=True)
    top_edges = pd.concat(all_edges_top, ignore_index=True)

    configs = list(pair_matrices)
    corr_rows = []
    for i in range(len(configs)):
        for j in range(i + 1, len(configs)):
            keys = sorted(set(pair_matrices[configs[i]]) & set(pair_matrices[configs[j]]))
            xi = np.array([pair_matrices[configs[i]][k] for k in keys], dtype=float)
            xj = np.array([pair_matrices[configs[j]][k] for k in keys], dtype=float)
            r, p = stats.pearsonr(xi, xj)
            corr_rows.append(
                {
                    "config_a": configs[i],
                    "config_b": configs[j],
                    "n_network_pairs": len(keys),
                    "network_pair_signed_r": r,
                    "p": p,
                }
            )
    return pair_summary, top_edges, pd.DataFrame(corr_rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log("Summarizing edge loadings into network pairs")
    network_pairs, top_edges, network_corr = summarize_network_loadings()
    network_pairs.to_csv(OUT_DIR / "network_pair_lv1_loading_summary.csv", index=False)
    top_edges.to_csv(OUT_DIR / "top_edge_lv1_loadings_by_config.csv", index=False)
    network_corr.to_csv(OUT_DIR / "network_loading_cross_model_correlations.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
