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
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, SpectralEmbedding
from sklearn.preprocessing import StandardScaler


ROOT = _private_root()
FC_DIR = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "default_gsr" / "fc_edges"
CV_DIR = ROOT / "derivatives" / "contrastive_fc_pls_cv"

PATIENT_TABLE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "main"
    / "affect_cpc10"
    / "pls_patient_table.csv"
)
OUT_DIR = ROOT / "derivatives" / "connectome_manifold_schaefer200"
FIG_DIR = OUT_DIR / "figures"

FC_EDGES = FC_DIR / "subject_fc_edges.npy"
FC_META = FC_DIR / "subject_fc_metadata.csv"
EDGE_META = FC_DIR / "schaefer200_edge_metadata.csv"
MAIN_BRAIN = CV_DIR / "ensemble_scores_schaefer200_default_gsr_main_cpc10.csv"
LOW_MOTION_BRAIN = CV_DIR / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"

PRIMARY_BRAIN_COL = "brain_score_schaefer200_default_gsr_main_cpc10"
LOW_MOTION_BRAIN_COL = "brain_score_schaefer200_default_gsr_low_motion_cpc10"
PRIMARY_PANEL_COL = "panel_strict_q10_5taxa_score"

COVARIATES = ["age", "female", "Education_years", "mean_fd"]
PHENOTYPES = [PRIMARY_BRAIN_COL, "SDS", "SAS", "HAMA", "ISI", "sleep efficiency"]
RANDOM_STATE = 20260603
N_COMPONENTS = 5
PRIMARY_N_NEIGHBORS = 10
SPECTRAL_NEIGHBORS = [5, 10, 15, 20]
N_PERM = 5000


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def zscore_array(x: np.ndarray, axis: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, ddof=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    return (x - mean) / sd


def zscore_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = x.std(ddof=1)
    if not np.isfinite(sd) or sd < 1e-12:
        sd = 1.0
    return (x - x.mean()) / sd


def bh_fdr(p_values: pd.Series | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    vals = p[ok]
    order = np.argsort(vals)
    ranks = np.arange(1, vals.size + 1, dtype=float)
    adj = vals[order] * vals.size / ranks
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(vals)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


def covariate_matrix(df: pd.DataFrame, impute: bool = False) -> tuple[np.ndarray, dict[str, float]]:
    cols = [np.ones(df.shape[0], dtype=float)]
    means: dict[str, float] = {}
    for cov in COVARIATES:
        x = pd.to_numeric(df[cov], errors="coerce").to_numpy(dtype=float)
        means[cov] = float(np.nanmean(x)) if np.isfinite(np.nanmean(x)) else 0.0
        if impute:
            x = np.where(np.isfinite(x), x, means[cov])
        if cov == "female":
            x = x - np.nanmean(x)
        else:
            sd = np.nanstd(x, ddof=1)
            if not np.isfinite(sd) or sd < 1e-12:
                sd = 1.0
            x = (x - np.nanmean(x)) / sd
        cols.append(x)
    return np.column_stack(cols), means


def residualize_matrix(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    beta = np.linalg.pinv(cov) @ y
    return y - cov @ beta


def residualize_vector(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    beta = np.linalg.pinv(cov) @ y
    return y - cov @ beta


def analytic_partial_corr(df: pd.DataFrame, x_col: str, y_col: str) -> tuple[float, float, int]:
    cols = [x_col, y_col, *COVARIATES]
    work = df[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    n = work.shape[0]
    if n <= len(COVARIATES) + 4:
        return np.nan, np.nan, n
    cov, _ = covariate_matrix(work, impute=False)
    xr = residualize_vector(zscore_series(work[x_col]).to_numpy(float), cov)
    yr = residualize_vector(zscore_series(work[y_col]).to_numpy(float), cov)
    r, p = stats.pearsonr(xr, yr)
    return float(r), float(p), n


def permutation_partial_corr(df: pd.DataFrame, x_col: str, y_col: str, rng: np.random.Generator) -> float:
    cols = [x_col, y_col, *COVARIATES]
    work = df[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    n = work.shape[0]
    if n <= len(COVARIATES) + 4:
        return np.nan
    cov, _ = covariate_matrix(work, impute=False)
    xr = residualize_vector(zscore_series(work[x_col]).to_numpy(float), cov)
    yr = residualize_vector(zscore_series(work[y_col]).to_numpy(float), cov)
    obs = float(np.corrcoef(xr, yr)[0, 1])
    count = 0
    for _ in range(N_PERM):
        rp = float(np.corrcoef(xr, rng.permutation(yr))[0, 1])
        if abs(rp) >= abs(obs):
            count += 1
    return float((count + 1) / (N_PERM + 1))


def regression_term(df: pd.DataFrame, y_col: str, x_col: str, covariates: list[str]) -> dict[str, float]:
    cols = [y_col, x_col, *covariates]
    work = df[cols].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().reset_index(drop=True)
    n = work.shape[0]
    if n <= len(covariates) + 3:
        return {"n": n, "beta": np.nan, "t": np.nan, "p": np.nan, "partial_r": np.nan}
    y = zscore_series(work[y_col]).to_numpy(float)
    x_main = zscore_series(work[x_col]).to_numpy(float)
    design = [np.ones(n), x_main]
    for cov in covariates:
        if cov == "female" or cov == "group_insomnia":
            design.append(work[cov].to_numpy(float) - work[cov].mean())
        else:
            design.append(zscore_series(work[cov]).to_numpy(float))
    x = np.column_stack(design)
    beta = np.linalg.pinv(x) @ y
    resid = y - x @ beta
    dfree = n - x.shape[1]
    s2 = float((resid @ resid) / max(dfree, 1))
    cov_beta = s2 * np.linalg.pinv(x.T @ x)
    se = math.sqrt(max(float(cov_beta[1, 1]), 0))
    tval = float(beta[1] / se) if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(tval), dfree)) if np.isfinite(tval) else np.nan
    pr = float(np.sign(tval) * math.sqrt((tval * tval) / (tval * tval + dfree))) if np.isfinite(tval) else np.nan
    return {"n": int(n), "beta": float(beta[1]), "t": tval, "p": p, "partial_r": pr}


def load_inputs() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    edges = np.load(FC_EDGES).astype(np.float64)
    meta = pd.read_csv(FC_META)
    edge_meta = pd.read_csv(EDGE_META)
    if edges.shape[0] != meta.shape[0]:
        raise ValueError(f"FC rows ({edges.shape[0]}) do not match metadata rows ({meta.shape[0]})")
    if edges.shape[1] != edge_meta.shape[0]:
        raise ValueError(f"FC columns ({edges.shape[1]}) do not match edge metadata rows ({edge_meta.shape[0]})")
    return edges, meta, edge_meta


def residualized_fc(edges: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    cov, _ = covariate_matrix(meta, impute=True)
    resid = residualize_matrix(edges, cov)
    resid = np.nan_to_num(resid, nan=0.0, posinf=0.0, neginf=0.0)
    return StandardScaler(with_mean=True, with_std=True).fit_transform(resid)


def orient_embedding(coords: np.ndarray) -> np.ndarray:
    out = np.asarray(coords, dtype=float).copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        if np.nanmedian(col) < 0:
            out[:, j] *= -1
    return out


def spectral_embedding(x: np.ndarray, n_neighbors: int) -> np.ndarray:
    model = SpectralEmbedding(
        n_components=N_COMPONENTS,
        n_neighbors=n_neighbors,
        affinity="nearest_neighbors",
        random_state=RANDOM_STATE,
    )
    return orient_embedding(model.fit_transform(x))


def pca_embedding(x: np.ndarray) -> np.ndarray:
    model = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    return orient_embedding(model.fit_transform(x))


def isomap_embedding(x: np.ndarray, n_neighbors: int = PRIMARY_N_NEIGHBORS) -> np.ndarray:
    model = Isomap(n_components=N_COMPONENTS, n_neighbors=n_neighbors, eigen_solver="arpack")
    return orient_embedding(model.fit_transform(x))


def add_coords(meta: pd.DataFrame, coords: np.ndarray, prefix: str = "M") -> pd.DataFrame:
    out = meta.copy()
    for i in range(coords.shape[1]):
        out[f"{prefix}{i + 1}"] = coords[:, i]
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    log("Loading FC inputs")
    edges, meta, edge_meta = load_inputs()


    log("Residualizing FC edges")
    x_resid = residualized_fc(edges, meta)

    log("Fitting primary spectral manifold")
    coords = spectral_embedding(x_resid, PRIMARY_N_NEIGHBORS)
    subject_coords = add_coords(meta, coords)
    subject_coords[["group","subject_id","M1","M3"]].to_csv(
        OUT_DIR / "subject_manifold_coordinates.csv", index=False)

if __name__ == "__main__":
    main()
