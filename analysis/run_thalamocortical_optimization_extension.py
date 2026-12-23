from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from nilearn.signal import clean
from scipy import ndimage, stats
from sklearn.model_selection import KFold


ROOT = _private_root()
BASE = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
OUT = ROOT / "derivatives" / "thalamocortical_optimization_extension"
TS_OUT = OUT / "timeseries"
FC_OUT = OUT / "connectivity"
CHECKPOINTS = OUT / "checkpoints"
FIGURES = OUT / "figures"

ANALYSIS_TABLE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "analysis_subject_table.csv"
)
LOW_PATIENT_TABLE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "low_motion"
    / "affect_cpc10"
    / "pls_patient_table.csv"
)
DEFAULT_BRAIN = ROOT / "derivatives" / "contrastive_fc_pls_cv" / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
NOGSR_BRAIN = ROOT / "derivatives" / "contrastive_fc_pls_cv" / "ensemble_scores_schaefer200_no_gsr_low_motion_cpc10.csv"
DEFAULT_CORTEX = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "default_gsr"
    / "timeseries_schaefer200_default_gsr"
)
NOGSR_CORTEX = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "no_gsr"
    / "timeseries_schaefer200_no_gsr"
)
SCHAEFER_LABELS = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_atlas_replication"
    / "schaefer200"
    / "atlas"
    / "schaefer200_7network_labels.csv"
)
ORIGINAL_CONVERGENCE = BASE / "cross_atlas_family_convergence.csv"

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
DEFAULT_SCORE = "brain_score_default_gsr"
NOGSR_SCORE = "brain_score_no_gsr"
SEED = 20260813
ALPHAS = np.asarray([0.01, 0.1, 1.0, 10.0, 100.0])

FAMILY_MAP = {
    "aal3": {
        "AV": "anterior", "MDm": "mediodorsal", "MDl": "mediodorsal",
        "IL": "intralaminar_midline", "Re": "intralaminar_midline",
        "VA": "ventral_motor", "VL": "ventral_motor", "VPL": "ventral_sensory",
        "LP": "lateral_posterior", "PuA": "pulvinar", "PuI": "pulvinar",
        "PuL": "pulvinar", "PuM": "pulvinar", "LGN": "geniculate", "MGN": "geniculate",
    },
    "morel": {
        "AD": "anterior", "AM": "anterior", "AV": "anterior",
        "MDmc": "mediodorsal", "MDpc": "mediodorsal", "CeM": "intralaminar_midline",
        "CL": "intralaminar_midline", "CM": "intralaminar_midline", "MV": "intralaminar_midline",
        "Pf": "intralaminar_midline", "Pv": "intralaminar_midline", "sPf": "intralaminar_midline",
        "VAmc": "ventral_motor", "VApc": "ventral_motor", "VLa": "ventral_motor",
        "VLpd": "ventral_motor", "VLpv": "ventral_motor", "VM": "ventral_motor",
        "VPI": "ventral_sensory", "VPLa": "ventral_sensory", "VPLp": "ventral_sensory",
        "VPM": "ventral_sensory", "LD": "lateral_posterior", "Li": "lateral_posterior",
        "LP": "lateral_posterior", "Po": "lateral_posterior", "PuA": "pulvinar",
        "PuI": "pulvinar", "PuL": "pulvinar", "PuM": "pulvinar",
        "LGNmc": "geniculate", "LGNpc": "geniculate", "MGN": "geniculate", "SG": "geniculate",
    },
}


@dataclass(frozen=True)
class Config:
    n_permutations: int
    cv_repeats: int
    cv_folds: int
    seed: int
    smoke_test: bool
    force_extraction: bool
    n_jobs: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize and validate bilateral thalamocortical results.")
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--cv-repeats", type=int, default=20)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force-extraction", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in [OUT, TS_OUT, FC_OUT, CHECKPOINTS, FIGURES]:
        path.mkdir(parents=True, exist_ok=True)


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    output = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return output
    values = p[valid]
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    output[valid] = restored
    return output


def residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    design = np.column_stack([np.ones(len(covariates)), np.asarray(covariates, dtype=float)])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def partial_r(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    xr = residualize(x, covariates)[:, 0]
    yr = residualize(y, covariates)[:, 0]
    return float(stats.pearsonr(xr, yr).statistic)


def load_score(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    source = "predicted_lv1_brain_score_sds_aligned"
    return frame[["subject_id", source]].drop_duplicates("subject_id").rename(columns={source: name})


def load_sample(smoke_test: bool) -> pd.DataFrame:
    paths = pd.read_csv(ANALYSIS_TABLE)
    paths = paths.loc[paths["group"].eq("INSOMNIA") & paths["status"].eq("ok")].copy()
    phen = pd.read_csv(LOW_PATIENT_TABLE)
    keep = ["subject_id", *COVARIATES]
    phen = phen[keep].drop_duplicates("subject_id")
    sample = phen.merge(paths[["subject_id", "bold_path", "confounds_tsv_path"]], on="subject_id", how="inner")
    sample = sample.merge(load_score(DEFAULT_BRAIN, DEFAULT_SCORE), on="subject_id", how="inner")
    sample = sample.merge(load_score(NOGSR_BRAIN, NOGSR_SCORE), on="subject_id", how="inner")
    sample = sample.dropna(subset=[*COVARIATES, DEFAULT_SCORE, NOGSR_SCORE]).sort_values("subject_id").reset_index(drop=True)
    if smoke_test:
        sample = sample.head(8).copy()
    expected = 8 if smoke_test else 90
    if len(sample) != expected:
        raise ValueError(f"Expected n={expected}, found n={len(sample)}")
    return sample


def load_roi_qc(atlas: str) -> pd.DataFrame:
    qc = pd.read_csv(BASE / "bilateral_nucleus_qc.csv")
    qc = qc.loc[qc["atlas"].eq(atlas) & qc["included"].astype(bool)].copy()
    return qc.sort_values("nucleus").reset_index(drop=True)


def load_mask(path: str) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj) > 0


def erode_roi_qc(atlas: str, qc: pd.DataFrame) -> tuple[pd.DataFrame, list[np.ndarray]]:
    structure = ndimage.generate_binary_structure(3, 1)
    rows = []
    masks = []
    eroded_dir = OUT / "eroded_masks" / atlas
    eroded_dir.mkdir(parents=True, exist_ok=True)
    for row in qc.itertuples():
        original_mask = load_mask(row.bilateral_mask_2mm)
        bilateral_path = Path(row.bilateral_mask_2mm)
        left_path = bilateral_path.with_name(bilateral_path.name.replace("_bilateral_", "_left_"))
        right_path = bilateral_path.with_name(bilateral_path.name.replace("_bilateral_", "_right_"))
        if not left_path.exists() or not right_path.exists():
            raise FileNotFoundError(f"Missing hemisphere masks for {atlas} {row.nucleus}: {left_path}, {right_path}")
        left = ndimage.binary_erosion(load_mask(str(left_path)), structure=structure, iterations=1)
        right = ndimage.binary_erosion(load_mask(str(right_path)), structure=structure, iterations=1)
        combined = left | right
        eligible = int(combined.sum()) >= 20 and int(left.sum()) >= 5 and int(right.sum()) >= 5
        output = eroded_dir / f"{atlas}_{row.nucleus}_bilateral_eroded1.nii.gz"
        reference = nib.load(row.bilateral_mask_2mm)
        nib.save(nib.Nifti1Image(combined.astype(np.uint8), reference.affine, reference.header), output)
        rows.append({
            "atlas": atlas, "nucleus": row.nucleus, "family": row.family,
            "original_voxels": int(original_mask.sum()),
            "eroded_total_voxels": int(combined.sum()), "eroded_left_voxels": int(left.sum()),
            "eroded_right_voxels": int(right.sum()), "eligible": eligible, "mask_path": str(output),
        })
        # Ineligible eroded masks are never analyzed; retain the original only
        # for numerical extraction so empty masks cannot create NaN time series.
        masks.append(combined if eligible else original_mask)
    return pd.DataFrame(rows), masks


def select_confounds(path: Path, include_global_signal: bool) -> tuple[np.ndarray, dict[str, float], list[str]]:
    frame = pd.read_csv(path, sep="\t")
    bases = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "csf", "white_matter"]
    if include_global_signal:
        bases.append("global_signal")
    suffixes = ["", "_derivative1", "_power2", "_derivative1_power2"]
    columns = [base + suffix for base in bases for suffix in suffixes if base + suffix in frame]
    columns += [column for column in frame if column.startswith("cosine") or column.startswith("non_steady_state_outlier")]
    columns = list(dict.fromkeys(columns))
    matrix = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(float)
    fd = pd.to_numeric(frame.get("framewise_displacement"), errors="coerce")
    return matrix, {"mean_fd_confounds": float(np.nanmean(fd))}, columns


def clean_ts(raw: np.ndarray, confounds: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return clean(
            raw, confounds=confounds, detrend=True, standardize="zscore_sample",
            standardize_confounds=True, t_r=2.0, low_pass=0.09, high_pass=0.008, ensure_finite=True,
        ).astype(np.float32)


def extract_signals(data: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    signals = np.empty((data.shape[3], len(masks)), dtype=np.float32)
    for index, mask in enumerate(masks):
        signals[:, index] = np.nanmean(data[mask, :], axis=0)
    return signals


def extract_new_timeseries(sample: pd.DataFrame, config: Config) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    atlas_qc = {atlas: load_roi_qc(atlas) for atlas in ["aal3", "morel"]}
    full_masks = {atlas: [load_mask(path) for path in qc["bilateral_mask_2mm"]] for atlas, qc in atlas_qc.items()}
    eroded_qc = {}
    eroded_masks = {}
    for atlas in ["aal3", "morel"]:
        eroded_qc[atlas], eroded_masks[atlas] = erode_roi_qc(atlas, atlas_qc[atlas])
    pd.concat(eroded_qc.values(), ignore_index=True).to_csv(OUT / "eroded_mask_qc.csv", index=False)

    qc_rows = []
    for subject_index, row in sample.iterrows():
        outputs = {
            (atlas, variant): TS_OUT / atlas / variant / f"{row.subject_id}.npy"
            for atlas in ["aal3", "morel"] for variant in ["no_gsr", "eroded_default_gsr"]
        }
        if not config.force_extraction and all(path.exists() for path in outputs.values()):
            qc_rows.append({"subject_id": row.subject_id, "status": "cached"})
            continue
        for path in outputs.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        try:
            image = nib.load(row.bold_path)
            data = np.asanyarray(image.dataobj)
            conf_default, conf_qc, default_columns = select_confounds(Path(row.confounds_tsv_path), True)
            conf_nogsr, _, nogsr_columns = select_confounds(Path(row.confounds_tsv_path), False)
            if data.shape[3] != 240 or conf_default.shape[0] != 240 or conf_nogsr.shape[0] != 240:
                raise ValueError(f"Unexpected volumes for {row.subject_id}: {data.shape}, {conf_default.shape}, {conf_nogsr.shape}")
            for atlas in ["aal3", "morel"]:
                full_raw = extract_signals(data, full_masks[atlas])
                eroded_raw = extract_signals(data, eroded_masks[atlas])
                np.save(outputs[(atlas, "no_gsr")], clean_ts(full_raw, conf_nogsr))
                np.save(outputs[(atlas, "eroded_default_gsr")], clean_ts(eroded_raw, conf_default))
            qc_rows.append({
                "subject_id": row.subject_id, "status": "ok", "elapsed_sec": time.time() - started,
                "n_default_confounds": len(default_columns), "n_no_gsr_confounds": len(nogsr_columns), **conf_qc,
            })
        except Exception as exc:
            qc_rows.append({"subject_id": row.subject_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        pd.DataFrame(qc_rows).to_csv(OUT / "timeseries_extraction_qc.csv", index=False)
        if (subject_index + 1) % 10 == 0 or subject_index + 1 == len(sample):
            print(f"Timeseries extraction {subject_index + 1}/{len(sample)}", flush=True)
    qc_frame = pd.DataFrame(qc_rows)
    if qc_frame["status"].eq("failed").any():
        raise RuntimeError(qc_frame.loc[qc_frame.status.eq("failed")].to_string(index=False))
    return atlas_qc, pd.concat(eroded_qc.values(), ignore_index=True)


def fisher_cross_fc(thalamus: np.ndarray, cortex: np.ndarray) -> np.ndarray:
    x = thalamus.astype(float) - thalamus.mean(axis=0, keepdims=True)
    y = cortex.astype(float) - cortex.mean(axis=0, keepdims=True)
    denominator = np.sqrt(np.sum(x * x, axis=0)[:, None] * np.sum(y * y, axis=0)[None, :])
    correlation = (x.T @ y) / np.maximum(denominator, 1e-12)
    return np.arctanh(np.clip(correlation, -0.999999, 0.999999))


def cortex_path(subject_id: str, strategy: str) -> Path:
    directory = DEFAULT_CORTEX if strategy == "default_gsr" else NOGSR_CORTEX
    return directory / f"INSOMNIA_{subject_id}_schaefer200_{strategy}_clean_timeseries.npy"


def thalamus_path(subject_id: str, atlas: str, strategy: str, variant: str) -> Path:
    if strategy == "default_gsr" and variant == "full":
        return BASE / "timeseries" / atlas / f"INSOMNIA_{subject_id}_{atlas}_bilateral_default_gsr_timeseries.npy"
    key = "no_gsr" if strategy == "no_gsr" else "eroded_default_gsr"
    return TS_OUT / atlas / key / f"{subject_id}.npy"


def compute_nucleus_network_tables(sample: pd.DataFrame, atlas_qc: dict[str, pd.DataFrame], eroded_qc: pd.DataFrame) -> dict[tuple[str, str, str], pd.DataFrame]:
    labels = pd.read_csv(SCHAEFER_LABELS).sort_values("parcel")
    network_masks = {network: labels["network"].eq(network).to_numpy() for network in NETWORK_ORDER}
    result = {}
    settings = [("default_gsr", "full"), ("no_gsr", "full"), ("default_gsr", "eroded")]
    for atlas in ["aal3", "morel"]:
        nuclei = atlas_qc[atlas]["nucleus"].tolist()
        eligible_eroded = eroded_qc.loc[eroded_qc.atlas.eq(atlas), "eligible"].to_numpy(bool)
        for strategy, variant in settings:
            rows = []
            for row in sample.itertuples():
                thalamus = np.load(thalamus_path(row.subject_id, atlas, strategy, variant))
                cortex = np.load(cortex_path(row.subject_id, strategy))
                zfc_full = fisher_cross_fc(thalamus, cortex)
                segments = {"full": zfc_full}
                if variant == "full":
                    segments["first120"] = fisher_cross_fc(thalamus[:120], cortex[:120])
                    segments["last120"] = fisher_cross_fc(thalamus[120:], cortex[120:])
                for segment, zfc in segments.items():
                    output = {"subject_id": row.subject_id, "segment": segment}
                    for nucleus_index, nucleus in enumerate(nuclei):
                        if variant == "eroded" and not eligible_eroded[nucleus_index]:
                            continue
                        for network, mask in network_masks.items():
                            output[f"TCFC_{nucleus}__{network}"] = float(np.mean(zfc[nucleus_index, mask]))
                    rows.append(output)
            frame = pd.DataFrame(rows)
            frame.to_csv(FC_OUT / f"{atlas}_{strategy}_{variant}_nucleus_network_fc.csv", index=False)
            result[(atlas, strategy, variant)] = frame
    return result


def family_features(frame: pd.DataFrame, atlas: str, qc: pd.DataFrame, weighting: str = "equal", leave_out: str | None = None) -> pd.DataFrame:
    output = frame[["subject_id", "segment"]].copy()
    for family in sorted(set(FAMILY_MAP[atlas].values())):
        family_qc = qc.loc[qc["family"].eq(family)].copy()
        nuclei = [nucleus for nucleus in family_qc["nucleus"] if nucleus != leave_out]
        for network in NETWORK_ORDER:
            columns = [f"TCFC_{nucleus}__{network}" for nucleus in nuclei if f"TCFC_{nucleus}__{network}" in frame]
            if not columns:
                continue
            values = frame[columns].to_numpy(float)
            if weighting == "voxel":
                weights = np.asarray([
                    float(qc.loc[qc.nucleus.eq(column.split("TCFC_")[1].split("__")[0]), "total_voxels_2mm"].iloc[0])
                    for column in columns
                ])
                output[f"FAMILY_{family}__{network}"] = np.average(values, axis=1, weights=weights)
            else:
                output[f"FAMILY_{family}__{network}"] = np.mean(values, axis=1)
    return output


def build_family_tables(nucleus_tables: dict, atlas_qc: dict[str, pd.DataFrame]) -> dict[tuple[str, str, str], pd.DataFrame]:
    output = {}
    for key, frame in nucleus_tables.items():
        atlas, strategy, variant = key
        output[key] = family_features(frame, atlas, atlas_qc[atlas])
        output[key].to_csv(FC_OUT / f"{atlas}_{strategy}_{variant}_family_network_fc.csv", index=False)
    return output


def association_table(frame: pd.DataFrame, sample: pd.DataFrame, score: str, n_perm: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    data = sample[["subject_id", score, *COVARIATES]].merge(frame.loc[frame.segment.eq("full")].drop(columns="segment"), on="subject_id")
    features = sorted(column for column in data if column.startswith("FAMILY_"))
    x = residualize(data[features].to_numpy(float), data[COVARIATES].to_numpy(float))
    y = residualize(data[score].to_numpy(float), data[COVARIATES].to_numpy(float))[:, 0]
    x /= np.maximum(np.sqrt(np.sum(x * x, axis=0)), 1e-12)
    y /= max(np.sqrt(np.sum(y * y)), 1e-12)
    observed = x.T @ y
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, len(features)), dtype=np.float32)
    for start in range(0, n_perm, 1000):
        size = min(1000, n_perm - start)
        permutations = np.column_stack([rng.permutation(len(y)) for _ in range(size)])
        null[start:start + size] = (x.T @ y[permutations]).T
    p = (1 + np.sum(np.abs(null) >= np.abs(observed), axis=0)) / (n_perm + 1)
    max_null = np.max(np.abs(null), axis=1)
    max_p = (1 + np.sum(max_null[:, None] >= np.abs(observed)[None, :], axis=0)) / (n_perm + 1)
    result = pd.DataFrame({"feature": features, "partial_r": observed, "permutation_p": p, "q_all56": bh_fdr(p), "maxT_p_all56": max_p, "n": len(data)})
    return result, null


def frozen_features() -> list[str]:
    convergence = pd.read_csv(BASE / "cross_atlas_family_convergence.csv")
    frozen = convergence.loc[convergence.same_direction.astype(bool) & convergence.combined_q.lt(0.05), "feature"].tolist()
    if len(frozen) != 9:
        raise ValueError(f"Expected 9 frozen cross-atlas features, found {len(frozen)}")
    return frozen


def frozen_inference(results: pd.DataFrame, null: np.ndarray, frozen: list[str]) -> pd.DataFrame:
    indexed = results.reset_index().set_index("feature")
    all_features = results["feature"].tolist()
    indices = np.asarray([all_features.index(feature) for feature in frozen])
    selected = indexed.loc[frozen].copy()
    selected_null = null[:, indices]
    selected["q_frozen9"] = bh_fdr(selected["permutation_p"].to_numpy())
    maximum = np.max(np.abs(selected_null), axis=1)
    selected["maxT_p_frozen9"] = [
        (1 + np.sum(maximum >= abs(value))) / (len(maximum) + 1) for value in selected["partial_r"]
    ]
    return selected.reset_index()


def shared_cross_atlas_inference(
    aal: pd.DataFrame, morel: pd.DataFrame, sample: pd.DataFrame, score: str, frozen: list[str], n_perm: int, seed: int
) -> pd.DataFrame:
    left = aal.loc[aal.segment.eq("full"), ["subject_id", *frozen]].copy()
    right = morel.loc[morel.segment.eq("full"), ["subject_id", *frozen]].copy()
    data = sample[["subject_id", score, *COVARIATES]].merge(left, on="subject_id").merge(right, on="subject_id", suffixes=("_aal3", "_morel"))
    cov = data[COVARIATES].to_numpy(float)
    y = residualize(data[score].to_numpy(float), cov)[:, 0]
    y /= np.sqrt(np.sum(y * y))
    xa = residualize(data[[feature + "_aal3" for feature in frozen]].to_numpy(float), cov)
    xm = residualize(data[[feature + "_morel" for feature in frozen]].to_numpy(float), cov)
    xa /= np.maximum(np.sqrt(np.sum(xa * xa, axis=0)), 1e-12)
    xm /= np.maximum(np.sqrt(np.sum(xm * xm, axis=0)), 1e-12)
    ra = xa.T @ y
    rm = xm.T @ y
    observed = 0.5 * (np.arctanh(np.clip(ra, -.999999, .999999)) + np.arctanh(np.clip(rm, -.999999, .999999)))
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, len(frozen)), dtype=np.float32)
    for start in range(0, n_perm, 1000):
        size = min(1000, n_perm - start)
        permutations = np.column_stack([rng.permutation(len(y)) for _ in range(size)])
        rap = xa.T @ y[permutations]
        rmp = xm.T @ y[permutations]
        null[start:start + size] = (0.5 * (np.arctanh(np.clip(rap, -.999999, .999999)) + np.arctanh(np.clip(rmp, -.999999, .999999)))).T
    p = (1 + np.sum(np.abs(null) >= np.abs(observed), axis=0)) / (n_perm + 1)
    maximum = np.max(np.abs(null), axis=1)
    max_p = (1 + np.sum(maximum[:, None] >= np.abs(observed)[None, :], axis=0)) / (n_perm + 1)
    return pd.DataFrame({"feature": frozen, "partial_r_aal3": ra, "partial_r_morel": rm, "same_direction": np.sign(ra) == np.sign(rm), "joint_fisher_effect": observed, "joint_permutation_p": p, "joint_q_frozen9": bh_fdr(p), "joint_maxT_p_frozen9": max_p, "n": len(data)})


def preprocessing_direction_comparison(nogsr_joint: pd.DataFrame) -> pd.DataFrame:
    """Compare frozen no-GSR effects with the original default/GSR directions."""
    original = pd.read_csv(ORIGINAL_CONVERGENCE)
    required = {"feature", "partial_r_aal3", "partial_r_morel"}
    if not required.issubset(original.columns):
        raise ValueError(f"Unexpected columns in {ORIGINAL_CONVERGENCE}")
    default = original[list(required)].rename(
        columns={
            "partial_r_aal3": "partial_r_aal3_default_gsr",
            "partial_r_morel": "partial_r_morel_default_gsr",
        }
    )
    comparison = nogsr_joint.merge(default, on="feature", validate="one_to_one")
    comparison = comparison.rename(
        columns={
            "partial_r_aal3": "partial_r_aal3_no_gsr",
            "partial_r_morel": "partial_r_morel_no_gsr",
        }
    )
    for atlas in ["aal3", "morel"]:
        comparison[f"{atlas}_same_direction_across_preprocessing"] = (
            np.sign(comparison[f"partial_r_{atlas}_no_gsr"])
            == np.sign(comparison[f"partial_r_{atlas}_default_gsr"])
        )
    comparison["both_atlases_same_direction_across_preprocessing"] = (
        comparison["aal3_same_direction_across_preprocessing"]
        & comparison["morel_same_direction_across_preprocessing"]
    )
    return comparison


def svd_ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    return vt.T @ ((singular / (singular * singular + alpha)) * (u.T @ y))


def fit_transform_features(train_a: np.ndarray, test_a: np.ndarray, c_train: np.ndarray, c_test: np.ndarray, train_m: np.ndarray | None = None, test_m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    def one(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d_train = np.column_stack([np.ones(len(c_train)), c_train])
        d_test = np.column_stack([np.ones(len(c_test)), c_test])
        beta = np.linalg.lstsq(d_train, train, rcond=None)[0]
        tr = train - d_train @ beta
        te = test - d_test @ beta
        mean = tr.mean(axis=0)
        sd = tr.std(axis=0, ddof=1)
        sd[sd < 1e-8] = 1.0
        return (tr - mean) / sd, (te - mean) / sd
    a_train, a_test = one(train_a, test_a)
    if train_m is None:
        return a_train, a_test
    m_train, m_test = one(train_m, test_m)
    return 0.5 * (a_train + m_train), 0.5 * (a_test + m_test)


def residualize_y_train_test(y_train: np.ndarray, y_test: np.ndarray, c_train: np.ndarray, c_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d_train = np.column_stack([np.ones(len(c_train)), c_train])
    d_test = np.column_stack([np.ones(len(c_test)), c_test])
    beta = np.linalg.lstsq(d_train, y_train, rcond=None)[0]
    return y_train - d_train @ beta, y_test - d_test @ beta


def choose_alpha(xa: np.ndarray, xm: np.ndarray, y: np.ndarray, cov: np.ndarray, model: str, seed: int) -> float:
    splitter = KFold(n_splits=min(5, len(xa)), shuffle=True, random_state=seed)
    errors = np.zeros(len(ALPHAS))
    for train, validation in splitter.split(xa):
        x_train, x_val = fit_transform_features(
            xa[train], xa[validation], cov[train], cov[validation],
            xm[train] if model == "consensus" else None, xm[validation] if model == "consensus" else None,
        ) if model != "morel" else fit_transform_features(xm[train], xm[validation], cov[train], cov[validation])
        y_train, y_val = residualize_y_train_test(y[train], y[validation], cov[train], cov[validation])
        for alpha_index, alpha in enumerate(ALPHAS):
            prediction = x_val @ svd_ridge_fit(x_train, y_train, float(alpha))
            errors[alpha_index] += np.sum((y_val - prediction) ** 2)
    return float(ALPHAS[np.argmin(errors)])


def repeated_nested_cv(
    aal_full: pd.DataFrame, morel_full: pd.DataFrame, aal_half1: pd.DataFrame, morel_half1: pd.DataFrame,
    aal_half2: pd.DataFrame, morel_half2: pd.DataFrame, sample: pd.DataFrame, config: Config,
    permuted_y: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = sorted(column for column in aal_full if column.startswith("FAMILY_"))
    data = sample[["subject_id", DEFAULT_SCORE, *COVARIATES]].merge(aal_full[["subject_id", *features]], on="subject_id")
    data = data.merge(morel_full[["subject_id", *features]], on="subject_id", suffixes=("_aal", "_morel"))
    half1 = aal_half1[["subject_id", *features]].merge(morel_half1[["subject_id", *features]], on="subject_id", suffixes=("_aal", "_morel"))
    half2 = aal_half2[["subject_id", *features]].merge(morel_half2[["subject_id", *features]], on="subject_id", suffixes=("_aal", "_morel"))
    half1 = data[["subject_id"]].merge(half1, on="subject_id")
    half2 = data[["subject_id"]].merge(half2, on="subject_id")
    xa = data[[feature + "_aal" for feature in features]].to_numpy(float)
    xm = data[[feature + "_morel" for feature in features]].to_numpy(float)
    xa_h1 = half1[[feature + "_aal" for feature in features]].to_numpy(float)
    xm_h1 = half1[[feature + "_morel" for feature in features]].to_numpy(float)
    xa_h2 = half2[[feature + "_aal" for feature in features]].to_numpy(float)
    xm_h2 = half2[[feature + "_morel" for feature in features]].to_numpy(float)
    cov = data[COVARIATES].to_numpy(float)
    y = data[DEFAULT_SCORE].to_numpy(float) if permuted_y is None else np.asarray(permuted_y, dtype=float)
    rows = []
    fold_rows = []
    for repeat in range(config.cv_repeats):
        outer = KFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed + repeat)
        for fold, (train, test) in enumerate(outer.split(xa), start=1):
            for model in ["aal3", "morel", "consensus"]:
                alpha = choose_alpha(xa[train], xm[train], y[train], cov[train], model, config.seed + 10000 + repeat * 10 + fold)
                if model == "aal3":
                    x_train, x_test = fit_transform_features(xa[train], xa[test], cov[train], cov[test])
                    _, x_h1 = fit_transform_features(xa[train], xa_h1[test], cov[train], cov[test])
                    _, x_h2 = fit_transform_features(xa[train], xa_h2[test], cov[train], cov[test])
                elif model == "morel":
                    x_train, x_test = fit_transform_features(xm[train], xm[test], cov[train], cov[test])
                    _, x_h1 = fit_transform_features(xm[train], xm_h1[test], cov[train], cov[test])
                    _, x_h2 = fit_transform_features(xm[train], xm_h2[test], cov[train], cov[test])
                else:
                    x_train, x_test = fit_transform_features(xa[train], xa[test], cov[train], cov[test], xm[train], xm[test])
                    _, x_h1 = fit_transform_features(xa[train], xa_h1[test], cov[train], cov[test], xm[train], xm_h1[test])
                    _, x_h2 = fit_transform_features(xa[train], xa_h2[test], cov[train], cov[test], xm[train], xm_h2[test])
                y_train, y_test = residualize_y_train_test(y[train], y[test], cov[train], cov[test])
                weights = svd_ridge_fit(x_train, y_train, alpha)
                predictions = x_test @ weights
                predictions_h1 = x_h1 @ weights
                predictions_h2 = x_h2 @ weights
                for local_index, subject_index in enumerate(test):
                    rows.append({
                        "repeat": repeat + 1, "fold": fold, "model": model,
                        "subject_id": data.iloc[subject_index].subject_id, "y_residual": y_test[local_index],
                        "prediction_full": predictions[local_index], "prediction_first120": predictions_h1[local_index],
                        "prediction_last120": predictions_h2[local_index], "alpha": alpha,
                    })
                fold_rows.append({"repeat": repeat + 1, "fold": fold, "model": model, "alpha": alpha, "n_train": len(train), "n_test": len(test)})
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def aggregate_cv(rows: pd.DataFrame, sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    subjects = rows.groupby(["model", "subject_id"])[["prediction_full", "prediction_first120", "prediction_last120"]].mean().reset_index()
    subjects = subjects.merge(sample[["subject_id", DEFAULT_SCORE, *COVARIATES]], on="subject_id")
    metrics = []
    for model, frame in subjects.groupby("model"):
        y_res = residualize(frame[DEFAULT_SCORE].to_numpy(float), frame[COVARIATES].to_numpy(float))[:, 0]
        prediction = frame.prediction_full.to_numpy(float)
        r = float(stats.pearsonr(prediction, y_res).statistic)
        r2 = 1 - np.sum((y_res - prediction) ** 2) / np.sum(y_res**2)
        mae_std = np.mean(np.abs(y_res - prediction)) / np.std(y_res, ddof=1)
        metrics.append({"model": model, "partial_r": r, "cv_r2": r2, "standardized_mae": mae_std, "n": len(frame)})
    return subjects, pd.DataFrame(metrics)


def cv_permutation_inference(aal_frames: dict, morel_frames: dict, sample: pd.DataFrame, config: Config, observed_metrics: pd.DataFrame) -> pd.DataFrame:
    cov = sample[COVARIATES].to_numpy(float)
    y = sample[DEFAULT_SCORE].to_numpy(float)
    design = np.column_stack([np.ones(len(cov)), cov])
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - fitted
    greater_r = {model: 0 for model in ["aal3", "morel", "consensus"]}
    greater_r2 = {model: 0 for model in ["aal3", "morel", "consensus"]}
    checkpoint_path = CHECKPOINTS / (
        f"cv_permutation_null_n{len(sample)}_r{config.cv_repeats}_k{config.cv_folds}_p{config.n_permutations}.csv"
    )
    null_rows: list[dict[str, object]] = []
    completed_indices: set[int] = set()
    if checkpoint_path.exists():
        saved = pd.read_csv(checkpoint_path)
        required = {"permutation", "model", "partial_r", "cv_r2"}
        if required.issubset(saved.columns) and not saved.empty:
            completed_indices = set(saved["permutation"].astype(int).tolist())
            null_rows = saved.to_dict("records")
            for model in greater_r:
                observed = observed_metrics.loc[observed_metrics.model.eq(model)].iloc[0]
                model_saved = saved.loc[saved.model.eq(model)]
                greater_r[model] = int(np.sum(np.abs(model_saved.partial_r) >= abs(observed.partial_r)))
                greater_r2[model] = int(np.sum(model_saved.cv_r2 >= observed.cv_r2))
            print(f"Resuming CV permutations from {len(completed_indices)}/{config.n_permutations}", flush=True)

    pending = [index for index in range(config.n_permutations) if index + 1 not in completed_indices]

    def record(rows_to_add: list[dict[str, object]]) -> None:
        for row in rows_to_add:
            model = str(row["model"])
            observed = observed_metrics.loc[observed_metrics.model.eq(model)].iloc[0]
            greater_r[model] += abs(float(row["partial_r"])) >= abs(observed.partial_r)
            greater_r2[model] += float(row["cv_r2"]) >= observed.cv_r2
            null_rows.append(row)

    if config.n_jobs <= 1:
        for position, permutation in enumerate(pending, start=1):
            record(evaluate_permutation_chunk(
                [permutation], aal_frames, morel_frames, sample, config, fitted, residual
            ))
            completed_now = len(completed_indices) + position
            if completed_now % 25 == 0 or completed_now == config.n_permutations:
                pd.DataFrame(null_rows).sort_values(["permutation", "model"]).to_csv(checkpoint_path, index=False)
                print(f"CV permutation {completed_now}/{config.n_permutations}", flush=True)
    else:
        chunks = [pending[index:index + 10] for index in range(0, len(pending), 10)]
        completed_now = len(completed_indices)
        with ProcessPoolExecutor(max_workers=config.n_jobs) as executor:
            futures = [
                executor.submit(
                    evaluate_permutation_chunk, chunk, aal_frames, morel_frames, sample, config, fitted, residual
                )
                for chunk in chunks
            ]
            for future in as_completed(futures):
                chunk_rows = future.result()
                record(chunk_rows)
                completed_now += len({int(row["permutation"]) for row in chunk_rows})
                pd.DataFrame(null_rows).sort_values(["permutation", "model"]).to_csv(checkpoint_path, index=False)
                print(f"CV permutation {completed_now}/{config.n_permutations}", flush=True)
    results = observed_metrics.copy()
    results["permutation_p_r_two_sided"] = [(greater_r[model] + 1) / (config.n_permutations + 1) for model in results.model]
    results["permutation_p_cv_r2_upper"] = [(greater_r2[model] + 1) / (config.n_permutations + 1) for model in results.model]
    return results


def evaluate_permutation_chunk(
    permutation_indices: list[int], aal_frames: dict, morel_frames: dict, sample: pd.DataFrame,
    config: Config, fitted: np.ndarray, residual: np.ndarray,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for permutation in permutation_indices:
        rng = np.random.default_rng(config.seed + 50000 + permutation)
        y_perm = fitted + residual[rng.permutation(len(residual))]
        rows, _ = repeated_nested_cv(
            aal_frames["full"], morel_frames["full"], aal_frames["first120"], morel_frames["first120"],
            aal_frames["last120"], morel_frames["last120"], sample, config, permuted_y=y_perm,
        )
        perm_sample = sample.copy()
        perm_sample[DEFAULT_SCORE] = y_perm
        _, metrics = aggregate_cv(rows, perm_sample)
        for metric in metrics.itertuples():
            output.append({
                "permutation": permutation + 1, "model": metric.model,
                "partial_r": metric.partial_r, "cv_r2": metric.cv_r2,
            })
    return output


def icc_2_1(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    n, k = values.shape
    grand = values.mean()
    subject_means = values.mean(axis=1)
    rater_means = values.mean(axis=0)
    ms_subject = k * np.sum((subject_means - grand) ** 2) / (n - 1)
    ms_rater = n * np.sum((rater_means - grand) ** 2) / (k - 1)
    residual = values - subject_means[:, None] - rater_means[None, :] + grand
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    return float((ms_subject - ms_error) / (ms_subject + (k - 1) * ms_error + k * (ms_rater - ms_error) / n))


def reliability_table(subject_predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, frame in subject_predictions.groupby("model"):
        first = frame.prediction_first120.to_numpy(float)
        last = frame.prediction_last120.to_numpy(float)
        pearson = float(stats.pearsonr(first, last).statistic)
        spearman = float(stats.spearmanr(first, last).statistic)
        rows.append({
            "model": model, "n": len(frame), "pearson_r": pearson, "spearman_r": spearman,
            "icc_2_1": icc_2_1(np.column_stack([first, last])),
            "spearman_brown": 2 * pearson / (1 + pearson) if pearson > -1 else np.nan,
            "full_first_r": float(stats.pearsonr(frame.prediction_full, first).statistic),
            "full_last_r": float(stats.pearsonr(frame.prediction_full, last).statistic),
        })
    return pd.DataFrame(rows)


def aggregation_sensitivity(nucleus_tables: dict, atlas_qc: dict, sample: pd.DataFrame, frozen: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    weighted_rows = []
    loo_rows = []
    for atlas in ["aal3", "morel"]:
        frame = nucleus_tables[(atlas, "default_gsr", "full")]
        equal = family_features(frame, atlas, atlas_qc[atlas], "equal")
        weighted = family_features(frame, atlas, atlas_qc[atlas], "voxel")
        for aggregation, family_frame in [("equal", equal), ("voxel_weighted", weighted)]:
            merged = sample[["subject_id", DEFAULT_SCORE, *COVARIATES]].merge(family_frame.loc[family_frame.segment.eq("full")], on="subject_id")
            for feature in frozen:
                weighted_rows.append({
                    "atlas": atlas, "aggregation": aggregation, "feature": feature,
                    "partial_r": partial_r(merged[feature], merged[DEFAULT_SCORE], merged[COVARIATES]), "n": len(merged),
                })
        for feature in frozen:
            family = feature.replace("FAMILY_", "").split("__")[0]
            network = feature.split("__")[-1]
            nuclei = atlas_qc[atlas].loc[atlas_qc[atlas].family.eq(family), "nucleus"].tolist()
            if len(nuclei) < 2:
                loo_rows.append({"atlas": atlas, "feature": feature, "left_out_nucleus": "not_estimable_single_nucleus_family", "partial_r": np.nan, "n_family_nuclei": len(nuclei)})
                continue
            for nucleus in nuclei:
                loo_frame = family_features(frame, atlas, atlas_qc[atlas], "equal", leave_out=nucleus)
                merged = sample[["subject_id", DEFAULT_SCORE, *COVARIATES]].merge(loo_frame.loc[loo_frame.segment.eq("full")], on="subject_id")
                column = f"FAMILY_{family}__{network}"
                loo_rows.append({
                    "atlas": atlas, "feature": feature, "left_out_nucleus": nucleus,
                    "partial_r": partial_r(merged[column], merged[DEFAULT_SCORE], merged[COVARIATES]), "n_family_nuclei": len(nuclei),
                })
    return pd.DataFrame(weighted_rows), pd.DataFrame(loo_rows)


def erosion_sensitivity(family_tables: dict, sample: pd.DataFrame, frozen: list[str]) -> pd.DataFrame:
    rows = []
    for atlas in ["aal3", "morel"]:
        frame = family_tables[(atlas, "default_gsr", "eroded")]
        merged = sample[["subject_id", DEFAULT_SCORE, *COVARIATES]].merge(frame.loc[frame.segment.eq("full")], on="subject_id")
        for feature in frozen:
            if feature not in merged:
                rows.append({"atlas": atlas, "feature": feature, "status": "not_estimable_after_erosion", "partial_r": np.nan})
            else:
                rows.append({"atlas": atlas, "feature": feature, "status": "estimated", "partial_r": partial_r(merged[feature], merged[DEFAULT_SCORE], merged[COVARIATES])})
    return pd.DataFrame(rows)


def make_figures(nogsr_joint: pd.DataFrame, cv_results: pd.DataFrame, predictions: pd.DataFrame, reliability: pd.DataFrame, weighted: pd.DataFrame, erosion: pd.DataFrame) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))

    plot = nogsr_joint.sort_values("joint_fisher_effect")
    y = np.arange(len(plot))
    axes[0, 0].axvline(0, color="#777777", lw=.8)
    axes[0, 0].scatter(plot.partial_r_aal3, y - .12, color="#3F6F9D", label="AAL3", s=28)
    axes[0, 0].scatter(plot.partial_r_morel, y + .12, color="#D9782D", label="Morel", s=28)
    axes[0, 0].set_yticks(y, [f.replace("FAMILY_", "").replace("__", " - ") for f in plot.feature], fontsize=7)
    axes[0, 0].set_xlabel("No-GSR partial r")
    axes[0, 0].set_title("Frozen cross-atlas features", loc="left", weight="bold")
    axes[0, 0].legend(frameon=False, fontsize=7)

    cv_plot = cv_results.sort_values("partial_r")
    axes[0, 1].axvline(0, color="#777777", lw=.8)
    colors = ["#D9782D" if model == "consensus" else "#4C78A8" for model in cv_plot.model]
    axes[0, 1].barh(cv_plot.model, cv_plot.partial_r, color=colors)
    for index, row in enumerate(cv_plot.itertuples()):
        axes[0, 1].text(row.partial_r + .01, index, f"r={row.partial_r:.2f}; R2={row.cv_r2:.2f}; P={row.permutation_p_r_two_sided:.3f}", va="center", fontsize=7)
    axes[0, 1].set_xlabel("OOF partial r")
    axes[0, 1].set_title("Nested cross-validated recovery", loc="left", weight="bold")

    consensus = predictions.loc[predictions.model.eq("consensus")]
    y_res = residualize(consensus[DEFAULT_SCORE], consensus[COVARIATES])[:, 0]
    sns.regplot(x=consensus.prediction_full, y=y_res, ax=axes[1, 0], scatter_kws={"s": 22, "alpha": .75, "color": "#3F6F9D"}, line_kws={"color": "#D9782D"})
    axes[1, 0].set_xlabel("Cross-atlas consensus score")
    axes[1, 0].set_ylabel("Covariate-adjusted brain score")
    axes[1, 0].set_title("Individual-level correspondence", loc="left", weight="bold")

    rel = reliability.set_index("model").loc[["aal3", "morel", "consensus"]]
    axes[1, 1].bar(np.arange(len(rel)), rel.icc_2_1, color=["#4C78A8", "#7E9AAF", "#D9782D"])
    axes[1, 1].axhline(.4, color="#777777", ls="--", lw=.8)
    axes[1, 1].set_xticks(np.arange(len(rel)), rel.index)
    axes[1, 1].set_ylabel("ICC(2,1)")
    axes[1, 1].set_title("Within-scan score reliability", loc="left", weight="bold")
    axes[1, 1].set_ylim(min(-.1, rel.icc_2_1.min() - .1), 1)

    for label, ax in zip("abcd", axes.flat):
        ax.text(-.12, 1.04, label, transform=ax.transAxes, weight="bold", fontsize=11)
        sns.despine(ax=ax)
    fig.tight_layout()
    for extension in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(FIGURES / f"figure_thalamocortical_optimization.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)

    weighted.to_csv(FIGURES / "source_weighted_aggregation.csv", index=False)
    erosion.to_csv(FIGURES / "source_erosion_sensitivity.csv", index=False)


def write_report(
    config: Config, nogsr_joint: pd.DataFrame, cv_results: pd.DataFrame, reliability: pd.DataFrame,
    weighted: pd.DataFrame, loo: pd.DataFrame, erosion: pd.DataFrame,
    preprocessing_comparison: pd.DataFrame,
) -> dict:
    consensus = cv_results.loc[cv_results.model.eq("consensus")].iloc[0]
    consensus_rel = reliability.loc[reliability.model.eq("consensus")].iloc[0]
    nogsr_direction = float(nogsr_joint.same_direction.mean())
    nogsr_corrected = int((nogsr_joint.same_direction & nogsr_joint.joint_q_frozen9.lt(.05)).sum())
    preprocessing_direction = float(
        preprocessing_comparison.both_atlases_same_direction_across_preprocessing.mean()
    )
    weighted_direction = []
    for atlas in ["aal3", "morel"]:
        pivot = weighted.loc[weighted.atlas.eq(atlas)].pivot(index="feature", columns="aggregation", values="partial_r")
        weighted_direction.extend((np.sign(pivot["equal"]) == np.sign(pivot["voxel_weighted"])).tolist())
    loo_estimable = loo.dropna(subset=["partial_r"]).copy()
    if not loo_estimable.empty:
        original = weighted.loc[weighted.aggregation.eq("equal"), ["atlas", "feature", "partial_r"]].rename(columns={"partial_r": "original_r"})
        loo_estimable = loo_estimable.merge(original, on=["atlas", "feature"])
        loo_direction = float((np.sign(loo_estimable.partial_r) == np.sign(loo_estimable.original_r)).mean())
    else:
        loo_direction = np.nan
    erosion_est = erosion.dropna(subset=["partial_r"])
    original = weighted.loc[weighted.aggregation.eq("equal"), ["atlas", "feature", "partial_r"]].rename(columns={"partial_r": "original_r"})
    erosion_est = erosion_est.merge(original, on=["atlas", "feature"])
    erosion_direction = float((np.sign(erosion_est.partial_r) == np.sign(erosion_est.original_r)).mean()) if len(erosion_est) else np.nan

    gates = {
        "no_gsr_all_frozen_features_cross_atlas_same_direction": nogsr_direction == 1.0,
        "no_gsr_at_least_one_joint_fdr_feature": nogsr_corrected >= 1,
        "consensus_permutation_p_below_0_05": bool(consensus.permutation_p_r_two_sided < .05),
        "consensus_cv_r2_positive": bool(consensus.cv_r2 > 0),
        "consensus_icc_at_least_0_40": bool(consensus_rel.icc_2_1 >= .40),
        "voxel_weighted_direction_stability_at_least_0_80": float(np.mean(weighted_direction)) >= .80,
        "leave_one_nucleus_out_direction_stability_at_least_0_80": bool(np.isnan(loo_direction) or loo_direction >= .80),
        "erosion_direction_stability_at_least_0_80": bool(np.isnan(erosion_direction) or erosion_direction >= .80),
    }
    decision = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "primary_n": 90 if not config.smoke_test else 8,
        "no_gsr_frozen9_same_direction_proportion": nogsr_direction,
        "no_gsr_joint_fdr_count": nogsr_corrected,
        "both_atlases_direction_stable_across_preprocessing_proportion": preprocessing_direction,
        "consensus_partial_r": float(consensus.partial_r),
        "consensus_cv_r2": float(consensus.cv_r2),
        "consensus_permutation_p": float(consensus.permutation_p_r_two_sided),
        "consensus_icc_2_1": float(consensus_rel.icc_2_1),
        "weighted_direction_proportion": float(np.mean(weighted_direction)),
        "leave_one_out_direction_proportion": loo_direction,
        "erosion_direction_proportion": erosion_direction,
        "gates": gates,
        "upgrade_claim": bool(all(gates.values()) and not config.smoke_test),
    }
    (OUT / "THALAMOCORTICAL_OPTIMIZATION_CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    lines = [
        "# 丘脑皮层优化扩展报告", "", "## 分析目标", "",
        "本扩展冻结原 AAL3/Morel 的 9 个跨模板 family-network 结果，不重新选择丘脑核团或网络。新增 no-GSR 复现、跨模板个体 consensus score、半扫描可靠性、体素加权、leave-one-nucleus-out 与 mask erosion 检查。", "",
        "## no-GSR 冻结特征复现", "",
        f"- 两个 atlas 在 9 个冻结特征上的同方向比例：{nogsr_direction:.1%}。",
        f"- 两个 atlas 均与原 default/GSR 方向一致的比例：{preprocessing_direction:.1%}。",
        f"- 共享被试联合置换后通过 frozen-family FDR 的结果数：{nogsr_corrected}/9。", "",
    ]
    for row in nogsr_joint.sort_values(["joint_q_frozen9", "joint_permutation_p"]).itertuples():
        lines.append(f"- {row.feature}: AAL3 r={row.partial_r_aal3:.3f}, Morel r={row.partial_r_morel:.3f}, Pjoint={row.joint_permutation_p:.4g}, q={row.joint_q_frozen9:.4g}, maxT P={row.joint_maxT_p_frozen9:.4g}.")
    lines += ["", "## 跨模板 consensus score", ""]
    for row in cv_results.itertuples():
        lines.append(f"- {row.model}: OOF partial r={row.partial_r:.3f}, CV R2={row.cv_r2:.3f}, standardized MAE={row.standardized_mae:.3f}, Pperm={row.permutation_p_r_two_sided:.4g}.")
    lines += ["", "## 半扫描可靠性", ""]
    for row in reliability.itertuples():
        lines.append(f"- {row.model}: first-last Pearson r={row.pearson_r:.3f}, ICC(2,1)={row.icc_2_1:.3f}, Spearman-Brown={row.spearman_brown:.3f}.")
    lines += ["", "## 解剖与聚合稳定性", "",
        f"- 等权与体素加权方向一致率：{np.mean(weighted_direction):.1%}。",
        f"- Leave-one-nucleus-out 方向一致率：{loo_direction:.1%}" if np.isfinite(loo_direction) else "- Leave-one-nucleus-out：无可估计多核家族。",
        f"- Erosion 后可估计结果方向一致率：{erosion_direction:.1%}" if np.isfinite(erosion_direction) else "- Erosion 后无可估计结果。",
        "", "## 决策", "",
        f"- Upgrade claim: {decision['upgrade_claim']}.",
        "- 只有 no-GSR、完整流程交叉验证、CV R2、ICC 及解剖敏感性门槛同时通过，才升级为 preprocessing robust and cross validated thalamocortical architecture。否则保留原来的 cross-atlas thalamocortical convergence 表述。",
    ]
    (OUT / "THALAMOCORTICAL_OPTIMIZATION_SUMMARY_CN.md").write_text("\n".join(lines), encoding="utf-8")
    return decision


def main() -> int:
    args = parse_args()
    config = Config(
        n_permutations=20 if args.smoke_test else args.n_permutations,
        cv_repeats=2 if args.smoke_test else args.cv_repeats,
        cv_folds=2 if args.smoke_test else args.cv_folds,
        seed=SEED,
        smoke_test=args.smoke_test,
        force_extraction=args.force_extraction,
        n_jobs=max(1, args.n_jobs),
    )
    ensure_dirs()
    started = time.time()
    sample = load_sample(config.smoke_test)
    atlas_qc, eroded_qc = extract_new_timeseries(sample, config)
    nucleus_tables = compute_nucleus_network_tables(sample, atlas_qc, eroded_qc)
    family_tables = build_family_tables(nucleus_tables, atlas_qc)
    frozen = frozen_features()

    no_gsr_results = {}
    no_gsr_null = {}
    for atlas, seed_offset in [("aal3", 100), ("morel", 200)]:
        no_gsr_results[atlas], no_gsr_null[atlas] = association_table(
            family_tables[(atlas, "no_gsr", "full")], sample, NOGSR_SCORE, config.n_permutations, config.seed + seed_offset
        )
        no_gsr_results[atlas].to_csv(OUT / f"{atlas}_no_gsr_family_associations.csv", index=False)
        frozen_inference(no_gsr_results[atlas], no_gsr_null[atlas], frozen).to_csv(OUT / f"{atlas}_no_gsr_frozen9_associations.csv", index=False)
    nogsr_joint = shared_cross_atlas_inference(
        family_tables[("aal3", "no_gsr", "full")], family_tables[("morel", "no_gsr", "full")],
        sample, NOGSR_SCORE, frozen, config.n_permutations, config.seed + 300,
    )
    nogsr_joint.to_csv(OUT / "no_gsr_cross_atlas_frozen9_convergence.csv", index=False)
    preprocessing_comparison = preprocessing_direction_comparison(nogsr_joint)
    preprocessing_comparison.to_csv(OUT / "frozen9_preprocessing_direction_comparison.csv", index=False)

    aal_segments = {
        segment: family_tables[("aal3", "default_gsr", "full")].loc[lambda x, s=segment: x.segment.eq(s)].copy()
        for segment in ["full", "first120", "last120"]
    }
    morel_segments = {
        segment: family_tables[("morel", "default_gsr", "full")].loc[lambda x, s=segment: x.segment.eq(s)].copy()
        for segment in ["full", "first120", "last120"]
    }
    cv_rows, fold_qc = repeated_nested_cv(
        aal_segments["full"], morel_segments["full"], aal_segments["first120"], morel_segments["first120"],
        aal_segments["last120"], morel_segments["last120"], sample, config,
    )
    predictions, cv_metrics = aggregate_cv(cv_rows, sample)
    cv_results = cv_permutation_inference(aal_segments, morel_segments, sample, config, cv_metrics)
    cv_rows.to_csv(OUT / "nested_cv_oof_rows.csv", index=False)
    fold_qc.to_csv(OUT / "nested_cv_fold_qc.csv", index=False)
    predictions.to_csv(OUT / "subject_thalamocortical_consensus_scores.csv", index=False)
    cv_results.to_csv(OUT / "thalamocortical_consensus_cv_results.csv", index=False)

    reliability = reliability_table(predictions)
    reliability.to_csv(OUT / "thalamocortical_consensus_split_half_reliability.csv", index=False)
    weighted, loo = aggregation_sensitivity(nucleus_tables, atlas_qc, sample, frozen)
    weighted.to_csv(OUT / "family_weighting_sensitivity.csv", index=False)
    loo.to_csv(OUT / "leave_one_nucleus_out_sensitivity.csv", index=False)
    erosion = erosion_sensitivity(family_tables, sample, frozen)
    erosion.to_csv(OUT / "mask_erosion_sensitivity.csv", index=False)
    make_figures(nogsr_joint, cv_results, predictions, reliability, weighted, erosion)
    decision = write_report(
        config, nogsr_joint, cv_results, reliability, weighted, loo, erosion,
        preprocessing_comparison,
    )

    config_payload = {**asdict(config), "alphas": ALPHAS.tolist(), "frozen_features": frozen}
    config_payload["config_sha256"] = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode()).hexdigest()
    (OUT / "run_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    runtime = {"elapsed_seconds": time.time() - started, "completed_at": pd.Timestamp.now().isoformat()}
    (OUT / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    qa = {
        "status": "PASS",
        "checks": {
            "sample_size_expected": len(sample) == (8 if config.smoke_test else 90),
            "frozen_feature_count_9": len(frozen) == 9,
            "all_timeseries_available": all((TS_OUT / atlas / variant / f"{sid}.npy").exists() for atlas in ["aal3", "morel"] for variant in ["no_gsr", "eroded_default_gsr"] for sid in sample.subject_id),
            "no_nan_cv_results": bool(np.isfinite(cv_results[["partial_r", "cv_r2", "standardized_mae", "permutation_p_r_two_sided"]]).all().all()),
            "each_subject_20_oof_predictions": bool(config.smoke_test or cv_rows.groupby(["model", "subject_id"]).size().eq(config.cv_repeats).all()),
            "figure_exists": (FIGURES / "figure_thalamocortical_optimization.png").exists(),
        },
        "decision": decision,
        "software": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    qa["status"] = "PASS" if all(qa["checks"].values()) else "FAIL"
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    if qa["status"] != "PASS":
        raise AssertionError(json.dumps(qa, indent=2))
    print(json.dumps({"output": str(OUT), "decision": decision, "runtime": runtime}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
