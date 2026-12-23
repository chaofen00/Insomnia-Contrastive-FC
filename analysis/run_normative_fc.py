from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img
from nilearn.signal import clean
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


NETWORK_ORDER = [
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "Limbic",
    "Cont",
    "Default",
]

PHENOTYPE_COLUMNS = [
    "PSQI",
    "ISI",
    "sleep efficiency",
    "SAS",
    "SDS",
    "HAMA",
    "Trail Making Test A",
    "Trail Making Test B",
    "RAVLT",
    "RAVLT.1",
    "Digit Symbol Test (DST)",
    "Digit Span Test",
    "Digit span test",
    "Moca_total_score",
]

CONFOUND_BASE_COLUMNS = [
    "trans_x",
    "trans_y",
    "trans_z",
    "rot_x",
    "rot_y",
    "rot_z",
    "csf",
    "white_matter",
    "global_signal",
]

CONFOUND_SUFFIXES = ["", "_derivative1", "_power2", "_derivative1_power2"]


@dataclass(frozen=True)
class SubjectFiles:
    group: str
    subject_id: str
    bold_path: Path
    bold_json_path: Path
    confounds_tsv_path: Path
    confounds_json_path: Path


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def normalize_subject_id(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    number_match = re.fullmatch(r"\d+(\.0)?", text)
    if number_match:
        return f"sub-{int(float(text)):03d}"
    sub_match = re.search(r"sub[-_ ]?(\d+)", text, flags=re.IGNORECASE)
    if sub_match:
        return f"sub-{int(sub_match.group(1)):03d}"
    any_number = re.search(r"(\d+)", text)
    if any_number:
        return f"sub-{int(any_number.group(1)):03d}"
    return text


def safe_sheet_name(sheet_names: list[str], target: str) -> str:
    target_lower = target.lower()
    for sheet_name in sheet_names:
        if target_lower in sheet_name.lower():
            return sheet_name
    raise ValueError(f"Could not find sheet containing {target!r}; sheets={sheet_names}")


def sex_to_female(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper()
    if text in {"F", "FEMALE", "WOMAN", "女", "2"}:
        return 1.0
    if text in {"M", "MALE", "MAN", "男", "1"}:
        return 0.0
    return np.nan


def find_subject_files(root: Path) -> list[SubjectFiles]:
    subjects: list[SubjectFiles] = []
    for group in ["HC", "INSOMNIA"]:
        group_dir = root / group
        if not group_dir.exists():
            raise FileNotFoundError(group_dir)
        for bold_path in sorted(group_dir.glob("*_task-rest_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz")):
            match = re.search(r"(sub-\d+)_task-rest_", bold_path.name)
            if not match:
                continue
            subject_id = match.group(1)
            bold_json_path = group_dir / f"{subject_id}_task-rest_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.json"
            conf_tsv_path = group_dir / f"{subject_id}_task-rest_desc-confounds_timeseries.tsv"
            conf_json_path = group_dir / f"{subject_id}_task-rest_desc-confounds_timeseries.json"
            subjects.append(
                SubjectFiles(
                    group=group,
                    subject_id=subject_id,
                    bold_path=bold_path,
                    bold_json_path=bold_json_path,
                    confounds_tsv_path=conf_tsv_path,
                    confounds_json_path=conf_json_path,
                )
            )
    return subjects


def read_metadata(root: Path, subjects: list[SubjectFiles]) -> pd.DataFrame:
    xlsx_candidates = [root / "Insomnia.xlsx"]
    if not xlsx_candidates[0].is_file():
        raise FileNotFoundError("No Insomnia*.xlsx workbook found")
    xlsx_path = xlsx_candidates[0]
    workbook = pd.ExcelFile(xlsx_path)
    group_to_sheet = {
        "HC": safe_sheet_name(workbook.sheet_names, "HC"),
        "INSOMNIA": safe_sheet_name(workbook.sheet_names, "Insomnia"),
    }

    rows = []
    for group, sheet_name in group_to_sheet.items():
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
        df.columns = [str(c).strip() for c in df.columns]
        if "ID" not in df.columns:
            raise ValueError(f"Sheet {sheet_name} has no ID column")
        df["subject_id"] = df["ID"].map(normalize_subject_id)
        df["group"] = group
        rows.append(df)
    metadata = pd.concat(rows, axis=0, ignore_index=True, sort=False)

    available = pd.DataFrame(
        {
            "group": [s.group for s in subjects],
            "subject_id": [s.subject_id for s in subjects],
            "bold_path": [str(s.bold_path) for s in subjects],
            "bold_json_path": [str(s.bold_json_path) for s in subjects],
            "confounds_tsv_path": [str(s.confounds_tsv_path) for s in subjects],
            "confounds_json_path": [str(s.confounds_json_path) for s in subjects],
        }
    )
    merged = available.merge(metadata, on=["group", "subject_id"], how="left", suffixes=("", "_xlsx"))
    merged["female"] = merged.get("Sex", pd.Series(index=merged.index, dtype=object)).map(sex_to_female)
    merged["age"] = pd.to_numeric(merged.get("Age"), errors="coerce")
    return merged


def read_schaefer_labels(label_txt: Path) -> pd.DataFrame:
    rows = []
    for line in label_txt.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        parcel = int(parts[0])
        label = parts[1]
        label_parts = label.split("_")
        if len(label_parts) < 3:
            raise ValueError(f"Unexpected Schaefer label format: {label}")
        network = label_parts[2]
        if network not in NETWORK_ORDER:
            raise ValueError(f"Unknown network {network!r} in {label}")
        rows.append(
            {
                "parcel": parcel,
                "label": label,
                "network": network,
                "network_id": NETWORK_ORDER.index(network) + 1,
            }
        )
    labels = pd.DataFrame(rows)
    if labels.shape[0] != 400:
        raise ValueError(f"Expected 400 Schaefer labels, got {labels.shape[0]}")
    return labels


def prepare_atlas(
    root: Path,
    out_dir: Path,
    first_bold: Path,
    atlas_path: Path,
    label_txt: Path,
) -> tuple[Path, Path, pd.DataFrame]:
    atlas_dir = out_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    labels = read_schaefer_labels(label_txt)
    labels.to_csv(atlas_dir / "schaefer400_7network_labels.csv", index=False)

    resampled_path = atlas_dir / "Schaefer2018_400Parcels_7Networks_order_MNI2009cAsym_res-2_resampled.nii.gz"
    if not resampled_path.exists():
        log("Resampling Schaefer atlas to the functional image grid")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resampled = resample_to_img(
                str(atlas_path),
                str(first_bold),
                interpolation="nearest",
                force_resample=True,
                copy_header=False,
            )
        nib.save(resampled, str(resampled_path))

    yeo7_path = atlas_dir / "Yeo7_from_Schaefer400_MNI2009cAsym_res-2.nii.gz"
    if not yeo7_path.exists():
        log("Creating Yeo-7 network label image from Schaefer labels")
        atlas_img = nib.load(str(resampled_path))
        atlas_data = np.asanyarray(atlas_img.dataobj).astype(np.int16)
        network_data = np.zeros_like(atlas_data, dtype=np.int16)
        parcel_to_network = dict(zip(labels["parcel"], labels["network_id"]))
        for parcel, network_id in parcel_to_network.items():
            network_data[atlas_data == parcel] = network_id
        nib.save(nib.Nifti1Image(network_data, atlas_img.affine, atlas_img.header), str(yeo7_path))

    return resampled_path, yeo7_path, labels


def select_confounds(confounds: pd.DataFrame) -> list[str]:
    selected: list[str] = []
    for base in CONFOUND_BASE_COLUMNS:
        for suffix in CONFOUND_SUFFIXES:
            col = base + suffix
            if col in confounds.columns:
                selected.append(col)
    selected.extend([c for c in confounds.columns if c.startswith("cosine")])
    selected.extend([c for c in confounds.columns if c.startswith("non_steady_state_outlier")])
    return list(dict.fromkeys(selected))


def load_confounds(path: Path) -> tuple[np.ndarray, dict[str, float], list[str]]:
    df = pd.read_csv(path, sep="\t")
    fd = pd.to_numeric(df.get("framewise_displacement"), errors="coerce")
    fd_no_nan = fd.fillna(0.0).to_numpy(dtype=float)
    qc = {
        "n_volumes_confounds": float(df.shape[0]),
        "mean_fd": float(np.nanmean(fd.to_numpy(dtype=float))),
        "median_fd": float(np.nanmedian(fd.to_numpy(dtype=float))),
        "max_fd": float(np.nanmax(fd.to_numpy(dtype=float))),
        "fd_gt_0_2": float(np.sum(fd_no_nan > 0.2)),
        "fd_gt_0_5": float(np.sum(fd_no_nan > 0.5)),
        "fd_prop_gt_0_2": float(np.mean(fd_no_nan > 0.2)),
        "fd_prop_gt_0_5": float(np.mean(fd_no_nan > 0.5)),
    }
    cols = select_confounds(df)
    if not cols:
        raise ValueError(f"No configured confound columns found in {path}")
    confounds = (
        df[cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    return confounds, qc, cols


def make_atlas_index(atlas_path: Path, n_labels: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atlas = np.asanyarray(nib.load(str(atlas_path)).dataobj).astype(np.int16).ravel()
    mask = (atlas > 0) & (atlas <= n_labels)
    label_ids = atlas[mask].astype(np.int16)
    counts = np.bincount(label_ids, minlength=n_labels + 1).astype(np.float64)
    if np.any(counts[1:] == 0):
        missing = np.where(counts[1:] == 0)[0] + 1
        raise ValueError(f"Atlas labels missing after resampling: {missing[:20]}")
    return mask, label_ids, counts


def extract_parcel_timeseries(
    bold_path: Path,
    mask: np.ndarray,
    label_ids: np.ndarray,
    counts: np.ndarray,
    n_labels: int,
) -> tuple[np.ndarray, dict[str, float]]:
    img = nib.load(str(bold_path))
    shape = img.shape
    if len(shape) != 4:
        raise ValueError(f"Expected 4D bold image, got {shape}: {bold_path}")
    data = np.asanyarray(img.dataobj)
    flat = data.reshape((-1, shape[3]), order="C")[mask, :]
    signals = np.empty((shape[3], n_labels), dtype=np.float32)
    for t in range(shape[3]):
        values = flat[:, t]
        sums = np.bincount(label_ids, weights=values, minlength=n_labels + 1)
        signals[t, :] = sums[1 : n_labels + 1] / counts[1 : n_labels + 1]
    qc = {
        "n_volumes_bold": float(shape[3]),
        "n_atlas_voxels": float(mask.sum()),
    }
    return signals, qc


def clean_timeseries(raw_ts: np.ndarray, confounds: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaned = clean(
            raw_ts,
            confounds=confounds,
            detrend=True,
            standardize="zscore_sample",
            standardize_confounds=True,
            t_r=2.0,
            low_pass=0.09,
            high_pass=0.008,
            ensure_finite=True,
        )
    return cleaned.astype(np.float32)


def network_fc_features(parcel_ts: np.ndarray, labels: pd.DataFrame) -> dict[str, float]:
    corr = np.corrcoef(parcel_ts, rowvar=False)
    corr = np.clip(corr, -0.999999, 0.999999)
    zcorr = np.arctanh(corr)
    network_by_parcel = labels.sort_values("parcel")["network"].to_numpy()

    features: dict[str, float] = {}
    for i, net_a in enumerate(NETWORK_ORDER):
        idx_a = np.where(network_by_parcel == net_a)[0]
        for net_b in NETWORK_ORDER[i:]:
            idx_b = np.where(network_by_parcel == net_b)[0]
            if net_a == net_b:
                sub = zcorr[np.ix_(idx_a, idx_a)]
                tri = sub[np.triu_indices_from(sub, k=1)]
                value = float(np.nanmean(tri))
            else:
                sub = zcorr[np.ix_(idx_a, idx_b)]
                value = float(np.nanmean(sub))
            features[f"FC_{net_a}__{net_b}"] = value
    return features


def extract_features(
    subjects: list[SubjectFiles],
    metadata: pd.DataFrame,
    out_dir: Path,
    atlas_path: Path,
    labels: pd.DataFrame,
    force: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts_dir = out_dir / "timeseries_schaefer400"
    ts_dir.mkdir(parents=True, exist_ok=True)
    features_path = out_dir / "features_schaefer400_yeo7_network_fc.csv"
    qc_path = out_dir / "subject_qc_motion.csv"

    if features_path.exists() and qc_path.exists() and not force:
        log("Loading existing feature and QC tables; use --force to recompute")
        return pd.read_csv(features_path), pd.read_csv(qc_path)

    mask, label_ids, counts = make_atlas_index(atlas_path, n_labels=400)
    feature_rows = []
    qc_rows = []
    n_subjects = len(subjects)

    for idx, subject in enumerate(subjects, start=1):
        start = time.time()
        ts_path = ts_dir / f"{subject.group}_{subject.subject_id}_schaefer400_clean_timeseries.npy"
        qc_row: dict[str, object] = {
            "group": subject.group,
            "subject_id": subject.subject_id,
            "bold_path": str(subject.bold_path),
            "confounds_tsv_path": str(subject.confounds_tsv_path),
        }
        try:
            confounds, conf_qc, confound_cols = load_confounds(subject.confounds_tsv_path)
            qc_row.update(conf_qc)
            qc_row["n_confounds_used"] = len(confound_cols)
            if ts_path.exists() and not force:
                cleaned_ts = np.load(ts_path)
            else:
                raw_ts, bold_qc = extract_parcel_timeseries(
                    subject.bold_path,
                    mask=mask,
                    label_ids=label_ids,
                    counts=counts,
                    n_labels=400,
                )
                qc_row.update(bold_qc)
                if raw_ts.shape[0] != confounds.shape[0]:
                    raise ValueError(
                        f"BOLD volumes ({raw_ts.shape[0]}) != confounds rows ({confounds.shape[0]})"
                    )
                cleaned_ts = clean_timeseries(raw_ts, confounds)
                np.save(ts_path, cleaned_ts)
            if cleaned_ts.shape[1] != 400:
                raise ValueError(f"Expected 400 parcels, got {cleaned_ts.shape}")
            features = network_fc_features(cleaned_ts, labels)
            feature_rows.append({"group": subject.group, "subject_id": subject.subject_id, **features})
            qc_row["status"] = "ok"
        except Exception as exc:  # keep the batch moving and document failures
            qc_row["status"] = "failed"
            qc_row["error"] = f"{type(exc).__name__}: {exc}"
            log(f"FAILED {subject.group} {subject.subject_id}: {qc_row['error']}")
        qc_row["elapsed_sec"] = round(time.time() - start, 3)
        qc_rows.append(qc_row)

        if idx == 1 or idx % 10 == 0 or idx == n_subjects:
            ok = sum(1 for r in qc_rows if r.get("status") == "ok")
            log(f"Feature extraction progress {idx}/{n_subjects}; ok={ok}; last={subject.group} {subject.subject_id}")

        pd.DataFrame(feature_rows).to_csv(features_path, index=False)
        pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    features_df = pd.DataFrame(feature_rows)
    qc_df = pd.DataFrame(qc_rows)
    features_df.to_csv(features_path, index=False)
    qc_df.to_csv(qc_path, index=False)
    return features_df, qc_df


def merge_analysis_table(metadata: pd.DataFrame, features: pd.DataFrame, qc: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    feature_cols = [c for c in features.columns if c.startswith("FC_")]
    qc_keep = [
        "group",
        "subject_id",
        "mean_fd",
        "median_fd",
        "max_fd",
        "fd_gt_0_2",
        "fd_gt_0_5",
        "fd_prop_gt_0_2",
        "fd_prop_gt_0_5",
        "n_confounds_used",
        "status",
    ]
    qc_keep = [c for c in qc_keep if c in qc.columns]
    table = metadata.merge(features, on=["group", "subject_id"], how="left")
    table = table.merge(qc[qc_keep], on=["group", "subject_id"], how="left")
    for col in ["age", "female", "mean_fd", *feature_cols]:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    table["complete_covariates"] = table[["age", "female", "mean_fd"]].notna().all(axis=1)
    table["complete_features"] = table[feature_cols].notna().all(axis=1)
    table["complete_main_input"] = table["complete_covariates"] & table["complete_features"]
    table.to_csv(out_dir / "analysis_subject_table.csv", index=False)
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Schaefer/Yeo network FC normative deviation analysis.")
    parser.add_argument("--root", type=Path, default=_private_root())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--atlas",
        type=Path,
        default=(_private_root() / "atlases" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=(_private_root() / "atlases" / "Schaefer2018_400Parcels_7Networks_order.txt"),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--random-state", type=int, default=20260503)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir or (root / "derivatives" / "normative_fc")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Root: {root}")
    log(f"Output: {out_dir}")

    if not args.atlas.exists():
        raise FileNotFoundError(args.atlas)
    if not args.labels.exists():
        raise FileNotFoundError(args.labels)

    subjects = find_subject_files(root)
    log(f"Found {len(subjects)} BOLD subjects")
    missing = [
        s
        for s in subjects
        if not s.bold_json_path.exists() or not s.confounds_tsv_path.exists() or not s.confounds_json_path.exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required sidecars for {len(missing)} subjects; first={missing[0]}")

    metadata = read_metadata(root, subjects)
    metadata.to_csv(out_dir / "metadata_matched_from_excel.csv", index=False)
    log("Matched Excel metadata")

    atlas_resampled, _yeo7_path, labels = prepare_atlas(root, out_dir, subjects[0].bold_path, args.atlas, args.labels)
    log(f"Using atlas: {atlas_resampled}")

    features, qc = extract_features(
        subjects=subjects,
        metadata=metadata,
        out_dir=out_dir,
        atlas_path=atlas_resampled,
        labels=labels,
        force=args.force,
    )
    log(f"Feature table rows: {features.shape[0]}; QC rows: {qc.shape[0]}")

    table = merge_analysis_table(metadata, features, qc, out_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
