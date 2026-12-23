from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import nibabel as nib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_normative_fc as nf


STRATEGIES = {
    "no_gsr": "24-motion + CSF/WM expansions + cosine + non-steady-state outliers; no global signal.",
    "acompcor50": "24-motion + retained combined-mask aCompCor components to 50% cumulative variance + cosine + non-steady-state outliers.",
}


def motion_24_columns(confounds: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for base in ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]:
        for suffix in nf.CONFOUND_SUFFIXES:
            col = base + suffix
            if col in confounds.columns:
                cols.append(col)
    return cols


def tissue_columns_without_gsr(confounds: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for base in ["csf", "white_matter"]:
        for suffix in nf.CONFOUND_SUFFIXES:
            col = base + suffix
            if col in confounds.columns:
                cols.append(col)
    return cols


def cosine_and_outlier_columns(confounds: pd.DataFrame) -> list[str]:
    cols = [c for c in confounds.columns if c.startswith("cosine")]
    cols.extend([c for c in confounds.columns if c.startswith("non_steady_state_outlier")])
    return cols


def acompcor50_columns(confounds: pd.DataFrame, confounds_json_path: Path) -> list[str]:
    if not confounds_json_path.exists():
        return []
    metadata = json.loads(confounds_json_path.read_text(encoding="utf-8"))
    rows = []
    for col, info in metadata.items():
        if not col.startswith("a_comp_cor") or col not in confounds.columns or not isinstance(info, dict):
            continue
        if info.get("Mask") != "combined":
            continue
        if info.get("Retained", True) is False:
            continue
        match = re.search(r"(\d+)$", col)
        order = int(match.group(1)) if match else 9999
        cumulative = float(info.get("CumulativeVarianceExplained", np.nan))
        rows.append((order, col, cumulative))
    rows = sorted(rows)
    selected: list[str] = []
    for _, col, cumulative in rows:
        selected.append(col)
        if np.isfinite(cumulative) and cumulative >= 0.50:
            break
    return selected


def strategy_confounds(
    strategy: str,
    confounds_tsv_path: Path,
    confounds_json_path: Path,
) -> tuple[np.ndarray, dict[str, float | str], list[str]]:
    df = pd.read_csv(confounds_tsv_path, sep="\t")
    fd = pd.to_numeric(df.get("framewise_displacement"), errors="coerce")
    fd_no_nan = fd.fillna(0.0).to_numpy(dtype=float)
    qc: dict[str, float | str] = {
        "n_volumes_confounds": float(df.shape[0]),
        "mean_fd": float(np.nanmean(fd.to_numpy(dtype=float))),
        "median_fd": float(np.nanmedian(fd.to_numpy(dtype=float))),
        "max_fd": float(np.nanmax(fd.to_numpy(dtype=float))),
        "fd_gt_0_2": float(np.sum(fd_no_nan > 0.2)),
        "fd_gt_0_5": float(np.sum(fd_no_nan > 0.5)),
        "fd_prop_gt_0_2": float(np.mean(fd_no_nan > 0.2)),
        "fd_prop_gt_0_5": float(np.mean(fd_no_nan > 0.5)),
        "strategy": strategy,
    }

    cols = motion_24_columns(df)
    n_acompcor = 0
    if strategy == "no_gsr":
        cols.extend(tissue_columns_without_gsr(df))
    elif strategy == "acompcor50":
        acompcor_cols = acompcor50_columns(df, confounds_json_path)
        n_acompcor = len(acompcor_cols)
        cols.extend(acompcor_cols)
    else:
        raise ValueError(f"Unknown nuisance strategy: {strategy}")
    cols.extend(cosine_and_outlier_columns(df))
    cols = list(dict.fromkeys(cols))
    if not cols:
        raise ValueError(f"No confound columns selected for {strategy}: {confounds_tsv_path}")

    qc["n_acompcor_used"] = float(n_acompcor)
    qc["n_confounds_used"] = float(len(cols))
    qc["confounds_used"] = ";".join(cols)
    confounds = (
        df[cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    return confounds, qc, cols


def raw_timeseries_path(raw_dir: Path, subject: nf.SubjectFiles) -> Path:
    return raw_dir / f"{subject.group}_{subject.subject_id}_schaefer400_raw_timeseries.npy"


def get_raw_timeseries(
    subject: nf.SubjectFiles,
    raw_dir: Path,
    mask: np.ndarray,
    label_ids: np.ndarray,
    counts: np.ndarray,
    force_raw: bool,
) -> tuple[np.ndarray, dict[str, float]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_timeseries_path(raw_dir, subject)
    if path.exists() and not force_raw:
        raw = np.load(path)
        return raw, {"n_volumes_bold": float(raw.shape[0]), "n_atlas_voxels": float(mask.sum())}
    raw, qc = nf.extract_parcel_timeseries(
        subject.bold_path,
        mask=mask,
        label_ids=label_ids,
        counts=counts,
        n_labels=400,
    )
    np.save(path, raw.astype(np.float32))
    return raw, qc


def extract_strategy_features(
    subjects: list[nf.SubjectFiles],
    out_dir: Path,
    atlas_path: Path,
    labels: pd.DataFrame,
    strategy: str,
    force: bool,
    force_raw: bool,
    limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir.parent / "timeseries_schaefer400_raw"
    cleaned_dir = out_dir / f"timeseries_schaefer400_{strategy}"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    features_path = out_dir / f"features_schaefer400_yeo7_network_fc_{strategy}.csv"
    qc_path = out_dir / f"subject_qc_motion_{strategy}.csv"

    if features_path.exists() and qc_path.exists() and not force and limit is None:
        nf.log(f"[{strategy}] Loading existing feature and QC tables; use --force to recompute")
        return pd.read_csv(features_path), pd.read_csv(qc_path)

    run_subjects = subjects[:limit] if limit is not None else subjects
    mask, label_ids, counts = nf.make_atlas_index(atlas_path, n_labels=400)
    feature_rows = []
    qc_rows = []
    for idx, subject in enumerate(run_subjects, start=1):
        started = time.time()
        qc_row: dict[str, object] = {
            "group": subject.group,
            "subject_id": subject.subject_id,
            "bold_path": str(subject.bold_path),
            "confounds_tsv_path": str(subject.confounds_tsv_path),
            "strategy": strategy,
        }
        cleaned_path = cleaned_dir / f"{subject.group}_{subject.subject_id}_schaefer400_{strategy}_clean_timeseries.npy"
        try:
            confounds, conf_qc, _cols = strategy_confounds(
                strategy,
                subject.confounds_tsv_path,
                subject.confounds_json_path,
            )
            qc_row.update(conf_qc)
            if cleaned_path.exists() and not force:
                cleaned_ts = np.load(cleaned_path)
                qc_row["n_volumes_bold"] = float(cleaned_ts.shape[0])
                qc_row["n_atlas_voxels"] = float(mask.sum())
            else:
                raw_ts, bold_qc = get_raw_timeseries(
                    subject,
                    raw_dir=raw_dir,
                    mask=mask,
                    label_ids=label_ids,
                    counts=counts,
                    force_raw=force_raw,
                )
                qc_row.update(bold_qc)
                if raw_ts.shape[0] != confounds.shape[0]:
                    raise ValueError(
                        f"BOLD volumes ({raw_ts.shape[0]}) != confounds rows ({confounds.shape[0]})"
                    )
                cleaned_ts = nf.clean_timeseries(raw_ts, confounds)
                np.save(cleaned_path, cleaned_ts.astype(np.float32))
            features = nf.network_fc_features(cleaned_ts, labels)
            feature_rows.append({"group": subject.group, "subject_id": subject.subject_id, **features})
            qc_row["status"] = "ok"
        except Exception as exc:
            qc_row["status"] = "failed"
            qc_row["error"] = f"{type(exc).__name__}: {exc}"
            nf.log(f"[{strategy}] FAILED {subject.group} {subject.subject_id}: {qc_row['error']}")
        qc_row["elapsed_sec"] = round(time.time() - started, 3)
        qc_rows.append(qc_row)

        if idx == 1 or idx % 10 == 0 or idx == len(run_subjects):
            ok = sum(1 for row in qc_rows if row.get("status") == "ok")
            nf.log(f"[{strategy}] Progress {idx}/{len(run_subjects)}; ok={ok}; last={subject.group} {subject.subject_id}")
        pd.DataFrame(feature_rows).to_csv(features_path, index=False)
        pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    features = pd.DataFrame(feature_rows)
    qc = pd.DataFrame(qc_rows)
    features.to_csv(features_path, index=False)
    qc.to_csv(qc_path, index=False)
    return features, qc


def run_strategy(
    root: Path,
    base_out_dir: Path,
    subjects: list[nf.SubjectFiles],
    metadata: pd.DataFrame,
    atlas_path: Path,
    labels: pd.DataFrame,
    strategy: str,
    force: bool,
    force_raw: bool,
    random_state: int,
    limit: int | None,
) -> None:
    strategy_out = base_out_dir / strategy
    nf.log(f"=== Running nuisance strategy: {strategy} ===")
    nf.log(STRATEGIES[strategy])
    features, qc = extract_strategy_features(
        subjects=subjects,
        out_dir=strategy_out,
        atlas_path=atlas_path,
        labels=labels,
        strategy=strategy,
        force=force,
        force_raw=force_raw,
        limit=limit,
    )
    if limit is not None:
        nf.log(f"[{strategy}] Limit mode complete; skipping normative models")
        return

    metadata.to_csv(strategy_out / "metadata_matched_from_excel.csv", index=False)
    table = nf.merge_analysis_table(metadata, features, qc, strategy_out)
    feature_cols = [c for c in table.columns if c.startswith("FC_")]
    nf.log(f"[{strategy}] Feature rows={features.shape[0]}, QC rows={qc.shape[0]}, FC features={len(feature_cols)}")

    strategy_record = {
        "strategy": strategy,
        "description": STRATEGIES[strategy],
        "feature_file": str(strategy_out / f"features_schaefer400_yeo7_network_fc_{strategy}.csv"),
        "qc_file": str(strategy_out / f"subject_qc_motion_{strategy}.csv"),
    }
    (strategy_out / "strategy_description.json").write_text(
        json.dumps(strategy_record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nuisance-strategy sensitivity analyses.")
    parser.add_argument("--root", type=Path, default=_private_root())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--strategies", nargs="+", choices=sorted(STRATEGIES), default=["no_gsr", "acompcor50"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-raw", action="store_true")
    parser.add_argument("--random-state", type=int, default=20260503)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N subjects and skip modeling.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    base_out_dir = args.out_dir or (root / "derivatives" / "normative_fc_sensitivity")
    base_out_dir.mkdir(parents=True, exist_ok=True)
    nf.log(f"Root: {root}")
    nf.log(f"Sensitivity output: {base_out_dir}")

    subjects = nf.find_subject_files(root)
    metadata = nf.read_metadata(root, subjects)
    atlas_path, _yeo7_path, labels = nf.prepare_atlas(
        root,
        root / "derivatives" / "normative_fc",
        subjects[0].bold_path,
        (_private_root() / "atlases" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
        (_private_root() / "atlases" / "Schaefer2018_400Parcels_7Networks_order.txt"),
    )

    for strategy in args.strategies:
        run_strategy(
            root=root,
            base_out_dir=base_out_dir,
            subjects=subjects,
            metadata=metadata,
            atlas_path=atlas_path,
            labels=labels,
            strategy=strategy,
            force=args.force,
            force_raw=args.force_raw,
            random_state=args.random_state,
            limit=args.limit,
        )
    nf.log("All nuisance sensitivity analyses complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
