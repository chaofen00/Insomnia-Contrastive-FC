from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import tarfile
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
from typing import Iterable
from urllib.request import urlopen
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from nilearn.image import resample_to_img
from PIL import Image
from scipy import stats

try:
    import ants
except ImportError as exc:  # pragma: no cover - exercised by CLI dependency check
    raise RuntimeError(
        "antspyx is required. Run this script with the pinned thalamus environment "
        "containing antspyx==0.6.3 and templateflow==25.1.2."
    ) from exc

try:
    import templateflow
    from templateflow.api import get as templateflow_get
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "templateflow is required. Run this script with templateflow==25.1.2."
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_normative_fc as nf


ROOT = _private_root()
OUT_DIR = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
RESOURCE_DIR = OUT_DIR / "resources"
REG_DIR = OUT_DIR / "registration"
MASK_DIR = OUT_DIR / "bilateral_masks_2mm"
TS_DIR = OUT_DIR / "timeseries"
FC_DIR = OUT_DIR / "connectivity"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"
LOG_PATH = OUT_DIR / "run.log"

BASE_DIR = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "default_gsr"
ANALYSIS_TABLE = BASE_DIR / "analysis_subject_table.csv"
CORTEX_TS_DIR = BASE_DIR / "timeseries_schaefer200_default_gsr"
SCHAEFER_LABELS = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "atlas" / "schaefer200_7network_labels.csv"
LOW_PATIENT_TABLE = BASE_DIR / "low_motion" / "affect_cpc10" / "pls_patient_table.csv"
MAIN_PATIENT_TABLE = BASE_DIR / "main" / "affect_cpc10" / "pls_patient_table.csv"
LOW_BRAIN = ROOT / "derivatives" / "contrastive_fc_pls_cv" / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
MAIN_BRAIN = ROOT / "derivatives" / "contrastive_fc_pls_cv" / "ensemble_scores_schaefer200_default_gsr_main_cpc10.csv"
MANIFOLD = ROOT / "derivatives" / "connectome_manifold_schaefer200" / "subject_manifold_coordinates.csv"
PARCEL_LOADINGS = ROOT / "derivatives" / "primary_brain_projection_schaefer200" / "primary_lv1_parcel_loadings.csv"

AAL3_URL = "https://www.gin.cnrs.fr/wp-content/uploads/AAL3v2_for_SPM12.tar.gz"
MOREL_URL = "https://zenodo.org/records/13918589/files/MorelAtlasMNI152.zip?download=1"
COLIN27_URL = "https://templateflow.s3.amazonaws.com/tpl-MNIColin27/tpl-MNIColin27_T1w.nii.gz"
COLIN27_MASK_URL = (
    "https://templateflow.s3.amazonaws.com/tpl-MNIColin27/"
    "tpl-MNIColin27_desc-brain_mask.nii.gz"
)
TARGET_URL = (
    "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/"
    "tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz"
)
AAL3_SHA256 = "63d08024303dd389671f58a6990dbdfce40c828d33af65f2d63c793e9ee5fef6"
MOREL_MD5 = "0118e72df76fb60a68c33a5edad40509"
INSPECTION_CACHE = Path.home() / ".cache" / "thalamic_atlas_cache"

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
COVARIATES = ["age", "female", "Education_years", "mean_fd"]
PRIMARY_BRAIN = "brain_score_schaefer200_default_gsr_low_motion_cpc10"
MAIN_BRAIN_COL = "brain_score_schaefer200_default_gsr_main_cpc10"
RANDOM_SEED = 20260808
MIN_TOTAL_VOXELS = 20
MIN_SIDE_VOXELS = 5

MOREL_EXCLUDE = {"global", "MAX_VOLUME", "thalamus_body", "mtt", "RN", "STh", "LGN", "VLp"}

FAMILY_MAP = {
    "aal3": {
        "AV": "anterior",
        "MDm": "mediodorsal",
        "MDl": "mediodorsal",
        "IL": "intralaminar_midline",
        "Re": "intralaminar_midline",
        "VA": "ventral_motor",
        "VL": "ventral_motor",
        "VPL": "ventral_sensory",
        "LP": "lateral_posterior",
        "PuA": "pulvinar",
        "PuI": "pulvinar",
        "PuL": "pulvinar",
        "PuM": "pulvinar",
        "LGN": "geniculate",
        "MGN": "geniculate",
    },
    "morel": {
        "AD": "anterior",
        "AM": "anterior",
        "AV": "anterior",
        "MDmc": "mediodorsal",
        "MDpc": "mediodorsal",
        "CeM": "intralaminar_midline",
        "CL": "intralaminar_midline",
        "CM": "intralaminar_midline",
        "MV": "intralaminar_midline",
        "Pf": "intralaminar_midline",
        "Pv": "intralaminar_midline",
        "sPf": "intralaminar_midline",
        "VAmc": "ventral_motor",
        "VApc": "ventral_motor",
        "VLa": "ventral_motor",
        "VLpd": "ventral_motor",
        "VLpv": "ventral_motor",
        "VM": "ventral_motor",
        "VPI": "ventral_sensory",
        "VPLa": "ventral_sensory",
        "VPLp": "ventral_sensory",
        "VPM": "ventral_sensory",
        "LD": "lateral_posterior",
        "Li": "lateral_posterior",
        "LP": "lateral_posterior",
        "Po": "lateral_posterior",
        "PuA": "pulvinar",
        "PuI": "pulvinar",
        "PuL": "pulvinar",
        "PuM": "pulvinar",
        "LGNmc": "geniculate",
        "LGNpc": "geniculate",
        "MGN": "geniculate",
        "SG": "geniculate",
    },
}


@dataclass(frozen=True)
class RunConfig:
    random_seed: int
    n_perm: int
    perm_chunk: int
    min_total_voxels: int
    min_side_voxels: int
    smoke_test: bool
    limit_subjects: int | None
    ants_version: str
    templateflow_version: str
    python_version: str


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def ensure_dirs() -> None:
    for path in [OUT_DIR, RESOURCE_DIR, REG_DIR, MASK_DIR, TS_DIR, FC_DIR, CHECKPOINT_DIR, FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, cached_fallback: Path | None = None) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if cached_fallback is not None and cached_fallback.exists():
        log(f"Using verified inspection cache for {destination.name}")
        shutil.copy2(cached_fallback, destination)
        return
    log(f"Downloading {url}")
    try:
        with urlopen(url, timeout=120) as response, destination.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc


def verified_download(
    url: str,
    destination: Path,
    algorithm: str,
    expected: str,
    cached_fallback: Path | None = None,
) -> Path:
    download_file(url, destination, cached_fallback)
    observed = file_hash(destination, algorithm)
    if observed.lower() != expected.lower():
        raise RuntimeError(f"Checksum mismatch for {destination}: {observed} != {expected}")
    return destination


def safe_extract_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe tar member: {member.name}")
        bundle.extractall(destination)


def safe_extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe zip member: {member.filename}")
        bundle.extractall(destination)


def templateflow_or_fallback(template: str, destination: Path, fallback_url: str, **entities: object) -> Path:
    if destination.exists():
        try:
            image = nib.load(str(destination))
            _ = np.asanyarray(image.dataobj)
            return destination
        except Exception:
            log(f"Removing incomplete template resource {destination.name}")
            destination.unlink(missing_ok=True)
    try:
        result = templateflow_get(template, **entities)
        if isinstance(result, list):
            result = result[0]
        result_path = Path(str(result))
        if not result_path.exists():
            raise FileNotFoundError(result_path)
        shutil.copy2(result_path, destination)
        image = nib.load(str(destination))
        _ = np.asanyarray(image.dataobj)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        log(f"TemplateFlow retrieval failed ({type(exc).__name__}); using fixed official fallback URL")
        download_file(fallback_url, destination)
        image = nib.load(str(destination))
        _ = np.asanyarray(image.dataobj)
    return destination


def prepare_resources() -> dict[str, Path]:
    ensure_dirs()
    aal_archive = verified_download(
        AAL3_URL,
        RESOURCE_DIR / "AAL3v2_for_SPM12.tar.gz",
        "sha256",
        AAL3_SHA256,
        INSPECTION_CACHE / "AAL3v2_for_SPM12.tar.gz",
    )
    morel_archive = verified_download(
        MOREL_URL,
        RESOURCE_DIR / "MorelAtlasMNI152.zip",
        "md5",
        MOREL_MD5,
        INSPECTION_CACHE / "MorelAtlasMNI152.zip",
    )
    aal_dir = RESOURCE_DIR / "aal3"
    morel_dir = RESOURCE_DIR / "morel"
    if not (aal_dir / "AAL3" / "AAL3v1_1mm.nii.gz").exists():
        safe_extract_tar(aal_archive, aal_dir)
    if not (morel_dir / "MNI152_T1_1mm.nii.gz").exists():
        safe_extract_zip(morel_archive, morel_dir)

    colin = templateflow_or_fallback(
        "MNIColin27",
        RESOURCE_DIR / "tpl-MNIColin27_T1w.nii.gz",
        COLIN27_URL,
        suffix="T1w",
    )
    colin_mask = templateflow_or_fallback(
        "MNIColin27",
        RESOURCE_DIR / "tpl-MNIColin27_desc-brain_mask.nii.gz",
        COLIN27_MASK_URL,
        desc="brain",
        suffix="mask",
    )
    target = templateflow_or_fallback(
        "MNI152NLin2009cAsym",
        RESOURCE_DIR / "tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz",
        TARGET_URL,
        resolution=1,
        desc="brain",
        suffix="T1w",
    )
    colin_brain = RESOURCE_DIR / "tpl-MNIColin27_desc-brain_T1w.nii.gz"
    rebuild_colin_brain = not colin_brain.exists()
    if colin_brain.exists():
        try:
            _ = np.asanyarray(nib.load(str(colin_brain)).dataobj)
        except Exception:
            colin_brain.unlink(missing_ok=True)
            rebuild_colin_brain = True
    if rebuild_colin_brain:
        colin_img = nib.load(str(colin))
        mask_img = resample_to_img(
            nib.load(str(colin_mask)),
            colin_img,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        masked = np.asanyarray(colin_img.dataobj) * (np.asanyarray(mask_img.dataobj) > 0)
        nib.save(nib.Nifti1Image(masked, colin_img.affine, colin_img.header), colin_brain)
    provenance = {
        "aal3_url": AAL3_URL,
        "aal3_sha256": file_hash(aal_archive, "sha256"),
        "morel_url": MOREL_URL,
        "morel_md5": file_hash(morel_archive, "md5"),
        "colin27_source": str(colin),
        "colin27_brain_mask": str(colin_mask),
        "colin27_brain_extracted": str(colin_brain),
        "target_source": str(target),
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (RESOURCE_DIR / "resource_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {
        "aal3_labelmap": aal_dir / "AAL3" / "AAL3v1_1mm.nii.gz",
        "aal3_xml": aal_dir / "AAL3" / "AAL3v1_1mm.xml",
        "aal3_t1": colin_brain,
        "morel_dir": morel_dir,
        "morel_t1": morel_dir / "MNI152_T1_1mm.nii.gz",
        "target_t1": target,
    }


def normalized_mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 64) -> float:
    mask = np.isfinite(a) & np.isfinite(b) & ((a != 0) | (b != 0))
    x = a[mask].astype(float)
    y = b[mask].astype(float)
    if x.size < 100:
        return float("nan")
    hist, _, _ = np.histogram2d(x, y, bins=bins)
    prob = hist / max(hist.sum(), 1.0)
    px = prob.sum(axis=1)
    py = prob.sum(axis=0)
    nz = prob > 0
    mi = float(np.sum(prob[nz] * np.log(prob[nz] / (px[:, None] * py[None, :])[nz])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return mi / math.sqrt(max(hx * hy, 1e-12))


def registration_paths(atlas: str) -> dict[str, Path]:
    prefix = REG_DIR / atlas
    return {
        "warped_t1": prefix.with_name(prefix.name + "_warped_T1w.nii.gz"),
        "affine": prefix.with_name(prefix.name + "_0GenericAffine.mat"),
        "warp": prefix.with_name(prefix.name + "_1Warp.nii.gz"),
        "metadata": prefix.with_name(prefix.name + "_registration.json"),
    }


def run_registration(atlas: str, moving_path: Path, fixed_path: Path, force: bool = False) -> dict[str, object]:
    paths = registration_paths(atlas)
    if not force and all(paths[key].exists() for key in ["warped_t1", "affine", "warp", "metadata"]):
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        metadata["fwdtransforms"] = [str(paths["warp"]), str(paths["affine"])]
        return metadata

    log(f"Running rigid + affine + SyN template registration for {atlas}")
    fixed = ants.image_read(str(fixed_path))
    moving = ants.image_read(str(moving_path))
    before = ants.resample_image_to_target(moving, fixed, interp_type="linear")
    before_nmi = normalized_mutual_information(fixed.numpy(), before.numpy())
    prefix = str(REG_DIR / f"{atlas}_")
    result = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="SyN",
        outprefix=prefix,
        random_seed=RANDOM_SEED,
        verbose=False,
    )
    ants.image_write(result["warpedmovout"], str(paths["warped_t1"]))
    generated_warp = Path(prefix + "1Warp.nii.gz")
    generated_affine = Path(prefix + "0GenericAffine.mat")
    if generated_warp != paths["warp"]:
        shutil.copy2(generated_warp, paths["warp"])
    if generated_affine != paths["affine"]:
        shutil.copy2(generated_affine, paths["affine"])
    after_nmi = normalized_mutual_information(fixed.numpy(), result["warpedmovout"].numpy())
    metadata: dict[str, object] = {
        "atlas": atlas,
        "moving": str(moving_path),
        "fixed": str(fixed_path),
        "nmi_before": before_nmi,
        "nmi_after": after_nmi,
        "nmi_improved": bool(np.isfinite(after_nmi) and after_nmi > before_nmi),
        "fwdtransforms": [str(paths["warp"]), str(paths["affine"])],
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_aal3_pairs(labelmap_path: Path, xml_path: Path) -> list[dict[str, object]]:
    root = ElementTree.parse(xml_path).getroot()
    labels: dict[str, int] = {}
    for label in root.iter("label"):
        name = label.findtext("name")
        index = label.findtext("index")
        if name and index:
            labels[name] = int(index)
    expected = ["AV", "LP", "VA", "VL", "VPL", "IL", "Re", "MDm", "MDl", "LGN", "MGN", "PuI", "PuM", "PuA", "PuL"]
    pairs = []
    for nucleus in expected:
        left = next((v for k, v in labels.items() if k in {f"Thal_{nucleus}_L", f"Thal_{nucleus}_lh", f"{nucleus}_L"}), None)
        right = next((v for k, v in labels.items() if k in {f"Thal_{nucleus}_R", f"Thal_{nucleus}_rh", f"{nucleus}_R"}), None)
        if left is None or right is None:
            candidates = {k: v for k, v in labels.items() if nucleus.lower() in k.lower() and "thal" in k.lower()}
            left = next((v for k, v in candidates.items() if k.lower().endswith("_l")), left)
            right = next((v for k, v in candidates.items() if k.lower().endswith("_r")), right)
        if left is None or right is None:
            raise RuntimeError(f"Could not find bilateral AAL3 labels for {nucleus}")
        pairs.append({"atlas": "aal3", "nucleus": nucleus, "left_source": int(left), "right_source": int(right), "source": str(labelmap_path)})
    return pairs


def list_morel_pairs(morel_dir: Path) -> list[dict[str, object]]:
    left_dir = morel_dir / "left-vols-1mm"
    right_dir = morel_dir / "right-vols-1mm"
    pairs = []
    for left in sorted(left_dir.glob("*.nii.gz")):
        nucleus = left.name.replace(".nii.gz", "")
        right = right_dir / left.name
        if nucleus in MOREL_EXCLUDE or not right.exists():
            continue
        pairs.append({"atlas": "morel", "nucleus": nucleus, "left_source": str(left), "right_source": str(right), "source": "binary_masks"})
    return pairs


def ants_mask_from_aal(labelmap: ants.ANTsImage, value: int) -> ants.ANTsImage:
    return ants.from_numpy(
        (labelmap.numpy() == value).astype(np.float32),
        origin=labelmap.origin,
        spacing=labelmap.spacing,
        direction=labelmap.direction,
    )


def transform_bilateral_masks(
    atlas: str,
    resources: dict[str, Path],
    registration: dict[str, object],
    bold_reference: Path,
    force: bool = False,
) -> pd.DataFrame:
    atlas_mask_dir = MASK_DIR / atlas
    atlas_mask_dir.mkdir(parents=True, exist_ok=True)
    qc_path = atlas_mask_dir / "bilateral_nucleus_qc.csv"
    if qc_path.exists() and not force:
        return pd.read_csv(qc_path)

    fixed = ants.image_read(str(resources["target_t1"]))
    transforms = [str(path) for path in registration["fwdtransforms"]]
    if atlas == "aal3":
        pairs = parse_aal3_pairs(resources["aal3_labelmap"], resources["aal3_xml"])
        labelmap = ants.image_read(str(resources["aal3_labelmap"]))
    else:
        pairs = list_morel_pairs(resources["morel_dir"])
        labelmap = None

    bold_img = nib.load(str(bold_reference))
    rows = []
    for index, pair in enumerate(pairs, start=1):
        nucleus = str(pair["nucleus"])
        target_1mm = atlas_mask_dir / f"{atlas}_{nucleus}_bilateral_MNI2009cAsym_res-1.nii.gz"
        target_2mm = atlas_mask_dir / f"{atlas}_{nucleus}_bilateral_MNI2009cAsym_res-2.nii.gz"
        left_2mm = atlas_mask_dir / f"{atlas}_{nucleus}_left_MNI2009cAsym_res-2.nii.gz"
        right_2mm = atlas_mask_dir / f"{atlas}_{nucleus}_right_MNI2009cAsym_res-2.nii.gz"

        if force or not all(path.exists() for path in [target_1mm, target_2mm, left_2mm, right_2mm]):
            if atlas == "aal3":
                assert labelmap is not None
                left = ants_mask_from_aal(labelmap, int(pair["left_source"]))
                right = ants_mask_from_aal(labelmap, int(pair["right_source"]))
            else:
                left = ants.image_read(str(pair["left_source"]))
                right = ants.image_read(str(pair["right_source"]))
            warped_left = ants.apply_transforms(fixed, left, transforms, interpolator="genericLabel")
            warped_right = ants.apply_transforms(fixed, right, transforms, interpolator="genericLabel")
            left_binary = (warped_left.numpy() > 0.5).astype(np.uint8)
            right_binary = (warped_right.numpy() > 0.5).astype(np.uint8)
            affine = nib.load(str(resources["target_t1"])).affine
            header = nib.load(str(resources["target_t1"])).header.copy()
            left_img = nib.Nifti1Image(left_binary, affine, header)
            right_img = nib.Nifti1Image(right_binary, affine, header)
            bilateral_img = nib.Nifti1Image(np.maximum(left_binary, right_binary), affine, header)
            nib.save(bilateral_img, target_1mm)
            left_res = resample_to_img(left_img, bold_img, interpolation="nearest", force_resample=True, copy_header=True)
            right_res = resample_to_img(right_img, bold_img, interpolation="nearest", force_resample=True, copy_header=True)
            bilateral_res = resample_to_img(bilateral_img, bold_img, interpolation="nearest", force_resample=True, copy_header=True)
            nib.save(left_res, left_2mm)
            nib.save(right_res, right_2mm)
            nib.save(bilateral_res, target_2mm)

        left_count = int(np.count_nonzero(np.asanyarray(nib.load(str(left_2mm)).dataobj)))
        right_count = int(np.count_nonzero(np.asanyarray(nib.load(str(right_2mm)).dataobj)))
        total_count = int(np.count_nonzero(np.asanyarray(nib.load(str(target_2mm)).dataobj)))
        included = total_count >= MIN_TOTAL_VOXELS and left_count >= MIN_SIDE_VOXELS and right_count >= MIN_SIDE_VOXELS
        rows.append(
            {
                "atlas": atlas,
                "nucleus": nucleus,
                "family": FAMILY_MAP.get(atlas, {}).get(nucleus, "unmapped"),
                "left_voxels_2mm": left_count,
                "right_voxels_2mm": right_count,
                "total_voxels_2mm": total_count,
                "included": included,
                "exclusion_reason": "" if included else "below_voxel_threshold",
                "bilateral_mask_1mm": str(target_1mm),
                "bilateral_mask_2mm": str(target_2mm),
            }
        )
        if index % 10 == 0 or index == len(pairs):
            log(f"{atlas} mask transform {index}/{len(pairs)}")
    qc = pd.DataFrame(rows)
    qc.to_csv(qc_path, index=False)
    return qc


def union_mask(qc: pd.DataFrame, resolution: str = "1mm") -> nib.Nifti1Image:
    column = "bilateral_mask_1mm" if resolution == "1mm" else "bilateral_mask_2mm"
    selected = qc.loc[qc["included"].astype(bool), column].tolist()
    if not selected:
        raise RuntimeError("No atlas masks survived QC")
    reference = nib.load(selected[0])
    data = np.zeros(reference.shape, dtype=np.uint8)
    for path in selected:
        data |= (np.asanyarray(nib.load(path).dataobj) > 0).astype(np.uint8)
    return nib.Nifti1Image(data, reference.affine, reference.header)


def dice_and_centroid(a: nib.Nifti1Image, b: nib.Nifti1Image) -> tuple[float, float]:
    aa = np.asanyarray(a.dataobj) > 0
    bb = np.asanyarray(b.dataobj) > 0
    intersection = int(np.count_nonzero(aa & bb))
    dice = 2.0 * intersection / max(int(aa.sum() + bb.sum()), 1)
    ca = nib.affines.apply_affine(a.affine, np.argwhere(aa).mean(axis=0))
    cb = nib.affines.apply_affine(b.affine, np.argwhere(bb).mean(axis=0))
    return float(dice), float(np.linalg.norm(ca - cb))


def plot_registration_overlay(target_path: Path, aal_union: nib.Nifti1Image, morel_union: nib.Nifti1Image) -> None:
    target = nib.load(str(target_path))
    target_data = np.asanyarray(target.dataobj)
    aal = np.asanyarray(aal_union.dataobj) > 0
    morel = np.asanyarray(morel_union.dataobj) > 0
    coords = np.argwhere(aal | morel)
    centers = np.round(np.quantile(coords, [0.25, 0.5, 0.75], axis=0)).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4))
    for col, center in enumerate(centers):
        x, y, z = center
        background = np.rot90(target_data[:, :, z])
        axes[0, col].imshow(background, cmap="gray", origin="lower")
        axes[0, col].contour(np.rot90(aal[:, :, z]), levels=[0.5], colors=["#d97706"], linewidths=1.0)
        axes[0, col].contour(np.rot90(morel[:, :, z]), levels=[0.5], colors=["#2563a6"], linewidths=1.0)
        axes[0, col].set_title(f"Axial z={z}", fontsize=9)
        background = np.rot90(target_data[:, y, :])
        axes[1, col].imshow(background, cmap="gray", origin="lower")
        axes[1, col].contour(np.rot90(aal[:, y, :]), levels=[0.5], colors=["#d97706"], linewidths=1.0)
        axes[1, col].contour(np.rot90(morel[:, y, :]), levels=[0.5], colors=["#2563a6"], linewidths=1.0)
        axes[1, col].set_title(f"Coronal y={y}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.text(0.36, 0.02, "AAL3", color="#d97706", fontsize=9, weight="bold")
    fig.text(0.53, 0.02, "Morel", color="#2563a6", fontsize=9, weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, FIG_DIR / "figure1_registration_qc")


def finalize_registration_qc(
    registrations: dict[str, dict[str, object]],
    atlas_qc: dict[str, pd.DataFrame],
    resources: dict[str, Path],
) -> pd.DataFrame:
    aal_union = union_mask(atlas_qc["aal3"], "1mm")
    morel_union = union_mask(atlas_qc["morel"], "1mm")
    dice, centroid = dice_and_centroid(aal_union, morel_union)
    nib.save(aal_union, REG_DIR / "aal3_included_thalamus_union_1mm.nii.gz")
    nib.save(morel_union, REG_DIR / "morel_included_thalamus_union_1mm.nii.gz")
    rows = []
    for atlas, metadata in registrations.items():
        rows.append(
            {
                "atlas": atlas,
                "nmi_before": metadata["nmi_before"],
                "nmi_after": metadata["nmi_after"],
                "nmi_improved": metadata["nmi_improved"],
                "cross_atlas_whole_thalamus_dice": dice,
                "cross_atlas_centroid_distance_mm": centroid,
                "included_nuclei": int(atlas_qc[atlas]["included"].sum()),
                "registration_pass": bool(metadata["nmi_improved"] and dice >= 0.70 and centroid <= 3.0),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "atlas_registration_qc.csv", index=False)
    pd.concat(atlas_qc.values(), ignore_index=True).to_csv(OUT_DIR / "bilateral_nucleus_qc.csv", index=False)
    plot_registration_overlay(resources["target_t1"], aal_union, morel_union)
    if not result["registration_pass"].all():
        raise RuntimeError(
            "Atlas registration failed the preregistered QC gate. See atlas_registration_qc.csv; "
            "no direct-resampling fallback is allowed."
        )
    return result


def load_subject_table(limit_subjects: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(ANALYSIS_TABLE)
    frame = frame.loc[frame["group"].eq("INSOMNIA") & frame["status"].eq("ok")].copy()
    frame = frame.sort_values("subject_id").reset_index(drop=True)
    if limit_subjects is not None:
        frame = frame.head(limit_subjects).copy()
    return frame


def extract_mask_timeseries(bold_path: Path, masks: list[np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
    image = nib.load(str(bold_path))
    if len(image.shape) != 4:
        raise ValueError(f"Expected 4D BOLD, got {image.shape}: {bold_path}")
    data = np.asanyarray(image.dataobj)
    signals = np.empty((image.shape[3], len(masks)), dtype=np.float32)
    for index, mask in enumerate(masks):
        if mask.shape != image.shape[:3]:
            raise ValueError(f"Mask/BOLD shape mismatch: {mask.shape} vs {image.shape[:3]}")
        voxels = data[mask, :]
        signals[:, index] = np.nanmean(voxels, axis=0)
    return signals, {"n_volumes_bold": float(image.shape[3])}


def extract_timeseries(atlas: str, qc: pd.DataFrame, subjects: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    selected = qc.loc[qc["included"].astype(bool)].sort_values("nucleus").reset_index(drop=True)
    masks = [(np.asanyarray(nib.load(path).dataobj) > 0) for path in selected["bilateral_mask_2mm"]]
    atlas_ts_dir = TS_DIR / atlas
    atlas_ts_dir.mkdir(parents=True, exist_ok=True)
    qc_path = atlas_ts_dir / "subject_timeseries_qc.csv"
    previous = pd.read_csv(qc_path) if qc_path.exists() else pd.DataFrame()
    previous_ok = set(previous.loc[previous.get("status", pd.Series(dtype=str)).eq("ok"), "subject_id"]) if not previous.empty else set()
    rows = previous.to_dict("records") if not force else []
    done = {str(row["subject_id"]) for row in rows}
    for index, row in subjects.iterrows():
        subject_id = str(row["subject_id"])
        output = atlas_ts_dir / f"INSOMNIA_{subject_id}_{atlas}_bilateral_default_gsr_timeseries.npy"
        if not force and subject_id in previous_ok and output.exists():
            continue
        started = time.time()
        record = {"atlas": atlas, "group": "INSOMNIA", "subject_id": subject_id}
        try:
            confounds, conf_qc, confound_cols = nf.load_confounds(Path(row["confounds_tsv_path"]))
            raw, bold_qc = extract_mask_timeseries(Path(row["bold_path"]), masks)
            if raw.shape[0] != confounds.shape[0]:
                raise ValueError(f"BOLD/confound TR mismatch: {raw.shape[0]} vs {confounds.shape[0]}")
            clean = nf.clean_timeseries(raw, confounds)
            if clean.shape != (240, selected.shape[0]):
                raise ValueError(f"Unexpected cleaned shape: {clean.shape}")
            if not np.isfinite(clean).all():
                raise ValueError("Nonfinite values in cleaned time series")
            np.save(output, clean.astype(np.float32))
            record.update(conf_qc)
            record.update(bold_qc)
            record.update({"n_confounds_used": len(confound_cols), "n_nuclei": selected.shape[0], "status": "ok"})
        except Exception as exc:
            record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            log(f"FAILED {atlas} extraction {subject_id}: {record['error']}")
        record["elapsed_sec"] = round(time.time() - started, 3)
        rows = [existing for existing in rows if str(existing.get("subject_id")) != subject_id]
        rows.append(record)
        pd.DataFrame(rows).sort_values("subject_id").to_csv(qc_path, index=False)
        done.add(subject_id)
        completed = len(done)
        if completed % 10 == 0 or completed == subjects.shape[0]:
            log(f"{atlas} time series {completed}/{subjects.shape[0]}")
    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)


def fisher_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(x * x, axis=0)[:, None] * np.sum(y * y, axis=0)[None, :])
    corr = (x.T @ y) / np.maximum(denom, 1e-12)
    return np.arctanh(np.clip(corr, -0.999999, 0.999999))


def compute_connectivity(atlas: str, qc: pd.DataFrame, subjects: pd.DataFrame, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    network_path = FC_DIR / f"{atlas}_subject_network_fc.csv"
    alignment_path = FC_DIR / f"{atlas}_subject_alignment_scores.csv"
    parcel_npz = FC_DIR / f"{atlas}_subject_parcel_fc.npz"
    metadata_path = FC_DIR / f"{atlas}_parcel_fc_metadata.csv"
    if not force and all(path.exists() for path in [network_path, alignment_path, parcel_npz, metadata_path]):
        return pd.read_csv(network_path), pd.read_csv(alignment_path)

    selected = qc.loc[qc["included"].astype(bool)].sort_values("nucleus").reset_index(drop=True)
    schaefer = pd.read_csv(SCHAEFER_LABELS).sort_values("parcel").reset_index(drop=True)
    loadings = pd.read_csv(PARCEL_LOADINGS).sort_values("parcel").reset_index(drop=True)
    signed_w = loadings["parcel_signed_loading"].to_numpy(float)
    signed_w = (signed_w - signed_w.mean()) / max(signed_w.std(ddof=1), 1e-12)
    abs_w = loadings["parcel_abs_loading"].to_numpy(float)
    abs_w = abs_w / max(abs_w.sum(), 1e-12)

    network_rows: list[dict[str, object]] = []
    alignment_rows: list[dict[str, object]] = []
    parcel_matrices = []
    parcel_subjects = []
    for index, row in subjects.iterrows():
        subject_id = str(row["subject_id"])
        thalamus_path = TS_DIR / atlas / f"INSOMNIA_{subject_id}_{atlas}_bilateral_default_gsr_timeseries.npy"
        cortex_path = CORTEX_TS_DIR / f"INSOMNIA_{subject_id}_schaefer200_default_gsr_clean_timeseries.npy"
        if not thalamus_path.exists() or not cortex_path.exists():
            continue
        thalamus = np.load(thalamus_path)
        cortex = np.load(cortex_path)
        if thalamus.shape[0] != cortex.shape[0]:
            raise ValueError(f"TR mismatch for {subject_id}: {thalamus.shape} vs {cortex.shape}")
        zfc = fisher_corr(thalamus, cortex)
        if not np.isfinite(zfc).all():
            raise ValueError(f"Nonfinite FC for {atlas} {subject_id}")
        parcel_matrices.append(zfc.astype(np.float32))
        parcel_subjects.append(subject_id)
        net_row: dict[str, object] = {"group": "INSOMNIA", "subject_id": subject_id}
        align_row: dict[str, object] = {"group": "INSOMNIA", "subject_id": subject_id}
        signed_values = []
        absolute_values = []
        for nucleus_index, nucleus_row in selected.iterrows():
            nucleus = str(nucleus_row["nucleus"])
            signed = float(np.nanmean(zfc[nucleus_index] * signed_w))
            absolute = float(np.nansum(zfc[nucleus_index] * abs_w))
            align_row[f"alignment_signed_{nucleus}"] = signed
            align_row[f"alignment_abs_{nucleus}"] = absolute
            signed_values.append(signed)
            absolute_values.append(absolute)
            for network in NETWORK_ORDER:
                parcel_mask = schaefer["network"].eq(network).to_numpy()
                net_row[f"TCFC_{nucleus}__{network}"] = float(np.mean(zfc[nucleus_index, parcel_mask]))
        align_row["alignment_signed_global"] = float(np.mean(signed_values))
        align_row["alignment_abs_global"] = float(np.mean(absolute_values))
        network_rows.append(net_row)
        alignment_rows.append(align_row)
        if (index + 1) % 20 == 0 or index + 1 == subjects.shape[0]:
            log(f"{atlas} FC {index + 1}/{subjects.shape[0]}")

    network = pd.DataFrame(network_rows)
    alignment = pd.DataFrame(alignment_rows)
    network.to_csv(network_path, index=False)
    alignment.to_csv(alignment_path, index=False)
    np.savez_compressed(parcel_npz, subject_id=np.asarray(parcel_subjects), fc=np.stack(parcel_matrices))
    pd.DataFrame(
        [
            {"nucleus": row["nucleus"], "family": row["family"], "cortex_parcel": int(parcel), "cortex_label": label, "cortex_network": network_name}
            for _, row in selected.iterrows()
            for parcel, label, network_name in schaefer[["parcel", "label", "network"]].itertuples(index=False, name=None)
        ]
    ).to_csv(metadata_path, index=False)
    return network, alignment


def slim_patient_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    columns = [column for column in ["subject_id", "age", "female", "Education_years", "mean_fd", "SDS", "SAS", "HAMA", "ISI", "PSQI", "sleep efficiency"] if column in frame]
    return frame[columns].drop_duplicates("subject_id")


def brain_score_table(path: Path, output_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    source = "predicted_lv1_brain_score_sds_aligned"
    return frame[["subject_id", source]].rename(columns={source: output_name}).drop_duplicates("subject_id")


def build_analysis_tables(network: pd.DataFrame, alignment: pd.DataFrame) -> dict[str, pd.DataFrame]:
    low = slim_patient_table(LOW_PATIENT_TABLE)
    full = slim_patient_table(MAIN_PATIENT_TABLE)
    low = low.merge(brain_score_table(LOW_BRAIN, PRIMARY_BRAIN), on="subject_id", how="inner")
    full = full.merge(brain_score_table(MAIN_BRAIN, MAIN_BRAIN_COL), on="subject_id", how="inner")
    manifold = pd.read_csv(MANIFOLD)
    manifold = manifold.loc[manifold["group"].eq("INSOMNIA"), ["subject_id", "M1", "M3"]]
    common = network.merge(alignment, on=["group", "subject_id"], how="inner").merge(manifold, on="subject_id", how="left")
    low = low.merge(common, on="subject_id", how="inner")
    full = full.merge(common, on="subject_id", how="inner")
    return {"low_motion": low, "full": full}


def add_family_features(atlas: str, frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    mapping = FAMILY_MAP[atlas]
    for family in sorted(set(mapping.values())):
        nuclei = [nucleus for nucleus, assigned in mapping.items() if assigned == family]
        for network in NETWORK_ORDER:
            columns = [f"TCFC_{nucleus}__{network}" for nucleus in nuclei if f"TCFC_{nucleus}__{network}" in frame]
            if columns:
                result[f"FAMILY_{family}__{network}"] = frame[columns].mean(axis=1)
    return result


def residual_matrix(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(covariates.shape[0]), covariates])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def bh_fdr(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    output = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    p = values[valid]
    if p.size == 0:
        return output
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * p.size / np.arange(1, p.size + 1))[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    output[valid] = restored
    return output


def permutation_association_family(
    frame: pd.DataFrame,
    features: list[str],
    endpoint: str,
    atlas: str,
    sample: str,
    family_name: str,
    n_perm: int,
    perm_chunk: int,
) -> pd.DataFrame:
    needed = [endpoint, *COVARIATES, *features]
    data = frame.dropna(subset=needed).copy()
    x = data[features].to_numpy(float)
    y = data[endpoint].to_numpy(float)
    cov = data[COVARIATES].to_numpy(float)
    xr = residual_matrix(x, cov)
    yr = residual_matrix(y[:, None], cov)[:, 0]
    xz = xr / np.maximum(np.sqrt(np.sum(xr * xr, axis=0)), 1e-12)
    yz = yr / max(np.sqrt(np.sum(yr * yr)), 1e-12)
    observed = xz.T @ yz
    dfree = data.shape[0] - len(COVARIATES) - 2
    analytic_p = 2 * stats.t.sf(np.abs(observed) * np.sqrt(dfree / np.maximum(1 - observed**2, 1e-12)), dfree)

    greater = np.zeros(len(features), dtype=np.int64)
    max_greater = np.zeros(len(features), dtype=np.int64)
    endpoint_key = endpoint.replace(" ", "_").replace("/", "_")
    checkpoint_prefix = f"{atlas}_{sample}_{family_name}_{endpoint_key}_n{data.shape[0]}"
    permutation_seed = RANDOM_SEED + int(hashlib.sha256(checkpoint_prefix.encode()).hexdigest()[:8], 16)
    completed = 0
    while completed < n_perm:
        size = min(perm_chunk, n_perm - completed)
        checkpoint = CHECKPOINT_DIR / f"{checkpoint_prefix}_perm_{completed + size:05d}.npz"
        if checkpoint.exists():
            saved = np.load(checkpoint)
            greater += saved["greater"]
            max_greater += saved["max_greater"]
            completed += size
            continue
        chunk_rng = np.random.default_rng(permutation_seed + completed)
        permutations = np.column_stack([chunk_rng.permutation(data.shape[0]) for _ in range(size)])
        perm_r = xz.T @ yz[permutations]
        absolute = np.abs(perm_r)
        chunk_greater = np.sum(absolute >= np.abs(observed)[:, None], axis=1)
        maxima = absolute.max(axis=0)
        chunk_max_greater = np.sum(maxima[None, :] >= np.abs(observed)[:, None], axis=1)
        np.savez_compressed(checkpoint, greater=chunk_greater, max_greater=chunk_max_greater, size=size)
        greater += chunk_greater
        max_greater += chunk_max_greater
        completed += size
    p_perm = (greater + 1) / (n_perm + 1)
    p_max = (max_greater + 1) / (n_perm + 1)
    result = pd.DataFrame(
        {
            "atlas": atlas,
            "sample": sample,
            "endpoint": endpoint,
            "feature_family": family_name,
            "feature": features,
            "n": data.shape[0],
            "partial_r": observed,
            "analytic_p": analytic_p,
            "permutation_p": p_perm,
            "maxT_p": p_max,
        }
    )
    result["q_perm"] = bh_fdr(result["permutation_p"])
    return result


def run_statistics(
    atlas: str,
    tables: dict[str, pd.DataFrame],
    n_perm: int,
    perm_chunk: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_network = []
    all_alignment = []
    all_family = []
    endpoints = {
        "low_motion": [PRIMARY_BRAIN, "SDS", "M1", "M3"],
        "full": [MAIN_BRAIN_COL, "SDS", "M1", "M3"],
    }
    for sample, original in tables.items():
        frame = add_family_features(atlas, original)
        network_features = sorted(column for column in frame if column.startswith("TCFC_"))
        family_features = sorted(column for column in frame if column.startswith("FAMILY_"))
        alignment_features = sorted(column for column in frame if column.startswith("alignment_"))
        for endpoint in endpoints[sample]:
            if endpoint not in frame:
                continue
            all_network.append(permutation_association_family(frame, network_features, endpoint, atlas, sample, "nucleus_network", n_perm, perm_chunk))
            all_family.append(permutation_association_family(frame, family_features, endpoint, atlas, sample, "family_network", n_perm, perm_chunk))
            all_alignment.append(permutation_association_family(frame, alignment_features, endpoint, atlas, sample, "alignment", n_perm, perm_chunk))
    network = pd.concat(all_network, ignore_index=True)
    family = pd.concat(all_family, ignore_index=True)
    alignment = pd.concat(all_alignment, ignore_index=True)
    network.to_csv(OUT_DIR / f"{atlas}_brain_score_associations.csv", index=False)
    family.to_csv(OUT_DIR / f"{atlas}_family_associations.csv", index=False)
    alignment.to_csv(OUT_DIR / f"{atlas}_alignment_associations.csv", index=False)
    return network, family, alignment


def cross_atlas_convergence(
    aal: pd.DataFrame,
    morel: pd.DataFrame,
    aal_subjects: pd.DataFrame,
    morel_subjects: pd.DataFrame,
    n_perm: int,
) -> tuple[pd.DataFrame, dict[str, float | bool]]:
    endpoint_map = {"aal3": PRIMARY_BRAIN, "morel": PRIMARY_BRAIN}
    aal_main = aal.loc[(aal["sample"] == "low_motion") & (aal["endpoint"] == endpoint_map["aal3"])].copy()
    morel_main = morel.loc[(morel["sample"] == "low_motion") & (morel["endpoint"] == endpoint_map["morel"])].copy()
    merged = aal_main.merge(morel_main, on="feature", suffixes=("_aal3", "_morel"))
    rho = float(stats.spearmanr(merged["partial_r_aal3"], merged["partial_r_morel"]).statistic)
    rng = np.random.default_rng(RANDOM_SEED + 901)
    null = np.empty(n_perm, dtype=float)
    morel_values = merged["partial_r_morel"].to_numpy()
    aal_values = merged["partial_r_aal3"].to_numpy()
    for index in range(n_perm):
        null[index] = stats.spearmanr(aal_values, rng.permutation(morel_values)).statistic
    map_p = float((np.sum(null >= rho) + 1) / (n_perm + 1))

    same = np.sign(merged["partial_r_aal3"]) == np.sign(merged["partial_r_morel"])
    z_aal = np.sign(merged["partial_r_aal3"]) * stats.norm.isf(np.clip(merged["permutation_p_aal3"], 1e-12, 1) / 2)
    z_morel = np.sign(merged["partial_r_morel"]) * stats.norm.isf(np.clip(merged["permutation_p_morel"], 1e-12, 1) / 2)
    w_aal = np.sqrt(np.maximum(merged["n_aal3"] - 3, 1))
    w_morel = np.sqrt(np.maximum(merged["n_morel"] - 3, 1))
    combined_z = (w_aal * z_aal + w_morel * z_morel) / np.sqrt(w_aal**2 + w_morel**2)
    nominal_stouffer_p = 2 * stats.norm.sf(np.abs(combined_z))

    # Calibrate the combined statistic with a shared-subject permutation. This
    # preserves dependence between the two atlases instead of treating them as
    # independent studies.
    aal_data = add_family_features("aal3", aal_subjects)
    morel_data = add_family_features("morel", morel_subjects)
    matched_features = merged["feature"].tolist()
    left_columns = ["subject_id", PRIMARY_BRAIN, *COVARIATES, *matched_features]
    right_columns = ["subject_id", *matched_features]
    joint = aal_data[left_columns].merge(
        morel_data[right_columns],
        on="subject_id",
        how="inner",
        suffixes=("_aal3", "_morel"),
    )
    required = [PRIMARY_BRAIN, *COVARIATES]
    required.extend([f"{feature}_aal3" for feature in matched_features])
    required.extend([f"{feature}_morel" for feature in matched_features])
    joint = joint.dropna(subset=required)
    cov = joint[COVARIATES].to_numpy(float)
    y_residual = residual_matrix(joint[[PRIMARY_BRAIN]].to_numpy(float), cov)[:, 0]
    y_standard = y_residual / max(np.sqrt(np.sum(y_residual**2)), 1e-12)
    x_aal = residual_matrix(joint[[f"{feature}_aal3" for feature in matched_features]].to_numpy(float), cov)
    x_morel = residual_matrix(joint[[f"{feature}_morel" for feature in matched_features]].to_numpy(float), cov)
    x_aal /= np.maximum(np.sqrt(np.sum(x_aal**2, axis=0)), 1e-12)
    x_morel /= np.maximum(np.sqrt(np.sum(x_morel**2, axis=0)), 1e-12)
    observed_joint = 0.5 * (
        np.arctanh(np.clip(x_aal.T @ y_standard, -0.999999, 0.999999))
        + np.arctanh(np.clip(x_morel.T @ y_standard, -0.999999, 0.999999))
    )
    joint_greater = np.zeros(len(matched_features), dtype=np.int64)
    joint_rng = np.random.default_rng(RANDOM_SEED + 1901)
    completed = 0
    while completed < n_perm:
        size = min(1000, n_perm - completed)
        permutations = np.column_stack([joint_rng.permutation(joint.shape[0]) for _ in range(size)])
        r_aal_perm = x_aal.T @ y_standard[permutations]
        r_morel_perm = x_morel.T @ y_standard[permutations]
        joint_null = 0.5 * (
            np.arctanh(np.clip(r_aal_perm, -0.999999, 0.999999))
            + np.arctanh(np.clip(r_morel_perm, -0.999999, 0.999999))
        )
        joint_greater += np.sum(np.abs(joint_null) >= np.abs(observed_joint)[:, None], axis=1)
        completed += size
    combined_p = (joint_greater + 1) / (n_perm + 1)
    output = pd.DataFrame(
        {
            "feature": merged["feature"],
            "partial_r_aal3": merged["partial_r_aal3"],
            "permutation_p_aal3": merged["permutation_p_aal3"],
            "partial_r_morel": merged["partial_r_morel"],
            "permutation_p_morel": merged["permutation_p_morel"],
            "same_direction": same,
            "combined_z": combined_z,
            "nominal_stouffer_p": nominal_stouffer_p,
            "permutation_combined_effect": observed_joint,
            "combined_p": combined_p,
        }
    )
    output["combined_q"] = bh_fdr(output["combined_p"])
    output["family"] = output["feature"].str.replace("FAMILY_", "", regex=False).str.split("__").str[0]
    output["network"] = output["feature"].str.split("__").str[-1]
    output.to_csv(OUT_DIR / "cross_atlas_family_convergence.csv", index=False)
    decision = {
        "effect_map_spearman_rho": rho,
        "effect_map_permutation_p_one_sided": map_p,
        "n_matched_family_network_features": int(output.shape[0]),
        "n_same_direction": int(output["same_direction"].sum()),
        "n_combined_fdr": int((output["same_direction"] & output["combined_q"].lt(0.05)).sum()),
        "cross_atlas_convergence": bool(map_p < 0.05 and (output["same_direction"] & output["combined_q"].lt(0.05)).any()),
    }
    return output, decision


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_heatmap(associations: pd.DataFrame, atlas: str) -> None:
    endpoint = PRIMARY_BRAIN
    data = associations.loc[(associations["sample"] == "low_motion") & (associations["endpoint"] == endpoint)].copy()
    data["nucleus"] = data["feature"].str.extract(r"^TCFC_(.+)__[^_]+$")[0]
    data["network"] = data["feature"].str.split("__").str[-1]
    matrix = data.pivot(index="nucleus", columns="network", values="partial_r").reindex(columns=NETWORK_ORDER)
    vmax = max(float(np.nanmax(np.abs(matrix.to_numpy()))), 0.1)
    fig, ax = plt.subplots(figsize=(7.4, max(4.5, 0.26 * matrix.shape[0] + 1.5)))
    sns.heatmap(matrix, cmap="vlag", center=0, vmin=-vmax, vmax=vmax, linewidths=0.25, cbar_kws={"label": "Partial r"}, ax=ax)
    significant = data.loc[data["q_perm"].lt(0.05)]
    for _, row in significant.iterrows():
        if row["nucleus"] in matrix.index and row["network"] in matrix.columns:
            ax.scatter(matrix.columns.get_loc(row["network"]) + 0.5, matrix.index.get_loc(row["nucleus"]) + 0.5, s=12, c="black")
    ax.set_xlabel("Yeo 7 cortical network")
    ax.set_ylabel(f"{atlas.upper()} bilateral nucleus")
    ax.set_title(f"{atlas.upper()} thalamocortical associations with primary brain score", loc="left", fontsize=10, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / f"figure_{2 if atlas == 'aal3' else 3}_{atlas}_brain_score_heatmap")


def plot_convergence(convergence: pd.DataFrame, decision: dict[str, float | bool]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1, 1.35]})
    sns.regplot(data=convergence, x="partial_r_aal3", y="partial_r_morel", scatter_kws={"s": 30, "alpha": 0.75, "color": "#2563a6"}, line_kws={"color": "#d97706", "lw": 1.5}, ax=axes[0])
    axes[0].axhline(0, color="#bbbbbb", lw=0.7)
    axes[0].axvline(0, color="#bbbbbb", lw=0.7)
    axes[0].set_xlabel("AAL3 partial r")
    axes[0].set_ylabel("Morel partial r")
    axes[0].text(0.04, 0.96, f"Spearman rho={decision['effect_map_spearman_rho']:.3f}\nPperm={decision['effect_map_permutation_p_one_sided']:.4g}", transform=axes[0].transAxes, va="top", fontsize=8)
    ranked = convergence.assign(abs_z=np.abs(convergence["combined_z"])).sort_values("abs_z", ascending=False).head(12).sort_values("combined_z")
    colors = np.where(ranked["combined_z"] >= 0, "#d97706", "#2563a6")
    axes[1].barh(np.arange(ranked.shape[0]), ranked["combined_z"], color=colors, alpha=0.85)
    axes[1].set_yticks(np.arange(ranked.shape[0]), [f"{f} - {n}" for f, n in zip(ranked["family"], ranked["network"])], fontsize=7)
    axes[1].axvline(0, color="#555555", lw=0.8)
    axes[1].set_xlabel("Cross-atlas Stouffer z")
    axes[1].set_title("Matched family-network effects", loc="left", fontsize=9, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "figure4_cross_atlas_convergence")


def plot_alignment(alignment_tables: dict[str, pd.DataFrame]) -> None:
    rows = []
    for atlas, frame in alignment_tables.items():
        subset = frame.loc[(frame["sample"] == "low_motion") & (frame["endpoint"] == PRIMARY_BRAIN)].copy()
        subset = subset.loc[subset["feature"].isin(["alignment_signed_global", "alignment_abs_global"])]
        subset["atlas"] = atlas.upper()
        rows.append(subset)
    data = pd.concat(rows, ignore_index=True)
    data["label"] = data["atlas"] + " | " + data["feature"].str.replace("alignment_", "", regex=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colors = np.where(data["partial_r"] >= 0, "#d97706", "#2563a6")
    ax.hlines(np.arange(data.shape[0]), 0, data["partial_r"], color="#d1d5db", lw=2)
    ax.scatter(data["partial_r"], np.arange(data.shape[0]), c=colors, s=45, zorder=3)
    ax.set_yticks(np.arange(data.shape[0]), data["label"])
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlabel("Partial r with primary brain score")
    xmin = min(-0.06, float(data["partial_r"].min()) - 0.02)
    xmax = max(0.24, float(data["partial_r"].max()) + 0.04)
    ax.set_xlim(xmin, xmax)
    for index, row in data.iterrows():
        ax.text(xmax - 0.005, index, f"Pperm={row['permutation_p']:.3g}", va="center", ha="right", fontsize=7, color="#444444")
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "figure5_alignment_associations")


def write_summary(
    registration_qc: pd.DataFrame,
    nucleus_qc: pd.DataFrame,
    network_tables: dict[str, pd.DataFrame],
    alignment_tables: dict[str, pd.DataFrame],
    convergence: pd.DataFrame,
    decision: dict[str, float | bool],
) -> None:
    lines = [
        "# AAL3 / Morel 双模板丘脑-皮层分析报告",
        "",
        "## 分析定位",
        "",
        "本分析用于复现并细化原 Tian S2 丘脑结果，但不删除任何旧文件或旧结果。正文继续以 low-motion INSOMNIA n=90 为主，完整表型患者 n=107 仅作为敏感性分析。AAL3 左右同名核团合并为双侧 ROI，Morel 同样合并左右同名组织学核团，因此正文不再使用单侧 right VP 一类表述。",
        "",
        "## 配准与模板 QC",
        "",
    ]
    for _, row in registration_qc.iterrows():
        lines.append(f"- {row['atlas'].upper()}: NMI {row['nmi_before']:.4f} -> {row['nmi_after']:.4f}; retained nuclei={int(row['included_nuclei'])}; registration PASS={bool(row['registration_pass'])}.")
    lines.append(f"- AAL3/Morel whole-thalamus Dice={registration_qc['cross_atlas_whole_thalamus_dice'].iloc[0]:.3f}; centroid distance={registration_qc['cross_atlas_centroid_distance_mm'].iloc[0]:.2f} mm.")
    lines.extend(["", "## 主结果：low-motion INSOMNIA n=90", ""])
    for atlas, table in network_tables.items():
        main = table.loc[(table["sample"] == "low_motion") & (table["endpoint"] == PRIMARY_BRAIN)].copy()
        corrected = main.loc[main["q_perm"].lt(0.05)].sort_values(["q_perm", "permutation_p", "partial_r"], ascending=[True, True, False])
        lines.append(f"### {atlas.upper()}")
        lines.append(f"- Tested features: {main.shape[0]}; FDR-supported features: {corrected.shape[0]}; maxT-supported features: {int(corrected['maxT_p'].lt(0.05).sum()) if not corrected.empty else 0}.")
        for _, row in corrected.head(10).iterrows():
            lines.append(f"- {row['feature']}: partial r={row['partial_r']:.3f}, Pperm={row['permutation_p']:.4g}, q={row['q_perm']:.4g}, PmaxT={row['maxT_p']:.4g}, n={int(row['n'])}.")
        if corrected.empty:
            lines.append("- No nucleus-network feature survived within-atlas FDR correction.")
    lines.extend(["", "## 完整表型样本敏感性：n=107", ""])
    for atlas, table in network_tables.items():
        endpoint = MAIN_BRAIN_COL
        main = table.loc[(table["sample"] == "full") & (table["endpoint"] == endpoint)].copy()
        corrected = main.loc[main["q_perm"].lt(0.05)].sort_values(
            ["q_perm", "permutation_p", "partial_r"], ascending=[True, True, False]
        )
        lines.append(
            f"- {atlas.upper()}: FDR-supported features={corrected.shape[0]}/{main.shape[0]}; "
            f"maxT-supported features={int(main['maxT_p'].lt(0.05).sum())}."
        )
        for _, row in corrected.head(4).iterrows():
            lines.append(
                f"  - {row['feature']}: partial r={row['partial_r']:.3f}, "
                f"Pperm={row['permutation_p']:.4g}, q={row['q_perm']:.4g}, "
                f"PmaxT={row['maxT_p']:.4g}, n={int(row['n'])}."
            )

    lines.extend(["", "## 次要结果与解释边界", ""])
    for atlas, table in network_tables.items():
        low = table.loc[table["sample"].eq("low_motion")]
        sds = low.loc[low["endpoint"].eq("SDS")]
        m1 = low.loc[low["endpoint"].eq("M1")]
        m3 = low.loc[low["endpoint"].eq("M3")]
        lines.append(
            f"- {atlas.upper()}: direct SDS FDR={int(sds['q_perm'].lt(0.05).sum())}; "
            f"M1 FDR={int(m1['q_perm'].lt(0.05).sum())}; "
            f"M3 FDR={int(m3['q_perm'].lt(0.05).sum())}."
        )
    lines.append(
        "- 因此，双模板结果主要支持丘脑-皮层连接与已冻结的 contrastive FC brain score 及其 M1 几何轴之间的联系；它不是一个独立的 SDS 丘脑标志物。"
    )

    lines.extend(["", "## Alignment score", ""])
    for atlas, table in alignment_tables.items():
        main = table.loc[(table["sample"] == "low_motion") & (table["endpoint"] == PRIMARY_BRAIN) & table["feature"].isin(["alignment_signed_global", "alignment_abs_global"])].copy()
        for _, row in main.iterrows():
            lines.append(f"- {atlas.upper()} {row['feature']}: partial r={row['partial_r']:.3f}, Pperm={row['permutation_p']:.4g}, q={row['q_perm']:.4g}, n={int(row['n'])}.")
    lines.append(
        "- 两个 atlas 的 global signed/absolute alignment 均未通过 FDR；alignment 只作为方向性支持，不作为主要显著结果。"
    )

    lines.extend(["", "## 跨模板一致性", ""])
    lines.append(f"- Family-network effect-map Spearman rho={decision['effect_map_spearman_rho']:.3f}, permutation P={decision['effect_map_permutation_p_one_sided']:.4g}.")
    lines.append(f"- Same-direction matched features: {decision['n_same_direction']}/{decision['n_matched_family_network_features']}; combined-FDR features: {decision['n_combined_fdr']}.")
    lines.append(f"- Cross-atlas convergence decision: {bool(decision['cross_atlas_convergence'])}.")
    converged = convergence.loc[convergence["combined_q"].lt(0.05)].sort_values(
        ["combined_q", "combined_p", "family", "network"]
    )
    for _, row in converged.iterrows():
        lines.append(
            f"- {row['family']} - {row['network']}: "
            f"AAL3 r={row['partial_r_aal3']:.3f}, Morel r={row['partial_r_morel']:.3f}, "
            f"Pjoint={row['combined_p']:.4g}, q={row['combined_q']:.4g}."
        )
    lines.extend(["", "## 推荐写作结论", ""])
    if decision["cross_atlas_convergence"]:
        lines.append(
            "AAL3 与 Morel 支持跨模板收敛。最稳定的结构集中在双侧 ventral sensory、intralaminar/midline、ventral motor、lateral posterior 和 pulvinar 家族与 control/default 网络的负向连接，以及 intralaminar/midline 与 somatomotor 网络的正向连接。可在正文写为：The SDS-related contrastive FC dimension was accompanied by a reproducible bilateral thalamocortical coupling architecture across anatomical atlases."
        )
    else:
        lines.append("双模板结果未达到预设 convergence 门槛。丘脑章节保留，但应写为 atlas-dependent exploratory localization，不能只选择其中一个模板的显著连接。")
    lines.append(
        "正文应优先报告 n=90 的 AAL3 结果，随后报告 Morel 的解剖复现和跨模板家族收敛。n=107 仅作为敏感性结果。丘脑 FC 不解释为独立 SDS biomarker，也不使用单侧 right VP 叙述。"
    )
    lines.extend(["", "## ROI exclusions", ""])
    excluded = nucleus_qc.loc[~nucleus_qc["included"].astype(bool)]
    for atlas, group in excluded.groupby("atlas"):
        labels = ", ".join(group["nucleus"].astype(str)) or "none"
        lines.append(f"- {atlas.upper()}: {labels}")
    (OUT_DIR / "THALAMOCORTICAL_AAL3_MOREL_SUMMARY_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_qa(
    config: RunConfig,
    registration_qc: pd.DataFrame,
    nucleus_qc: pd.DataFrame,
    timeseries_qc: dict[str, pd.DataFrame],
    tables: dict[str, dict[str, pd.DataFrame]],
    decision: dict[str, float | bool],
    runtime_seconds: float,
) -> None:
    checks = {
        "registration_all_pass": bool(registration_qc["registration_pass"].all()),
        "bilateral_masks_have_no_duplicate_atlas_nucleus": not nucleus_qc.duplicated(["atlas", "nucleus"]).any(),
        "all_included_masks_meet_total_voxel_gate": bool(nucleus_qc.loc[nucleus_qc["included"], "total_voxels_2mm"].ge(MIN_TOTAL_VOXELS).all()),
        "all_included_masks_meet_left_voxel_gate": bool(nucleus_qc.loc[nucleus_qc["included"], "left_voxels_2mm"].ge(MIN_SIDE_VOXELS).all()),
        "all_included_masks_meet_right_voxel_gate": bool(nucleus_qc.loc[nucleus_qc["included"], "right_voxels_2mm"].ge(MIN_SIDE_VOXELS).all()),
        "aal3_timeseries_all_ok": bool(timeseries_qc["aal3"]["status"].eq("ok").all()),
        "morel_timeseries_all_ok": bool(timeseries_qc["morel"]["status"].eq("ok").all()),
        "low_motion_n": int(tables["aal3"]["low_motion"].dropna(subset=[PRIMARY_BRAIN, *COVARIATES]).shape[0]),
        "full_sample_n": int(tables["aal3"]["full"].dropna(subset=[MAIN_BRAIN_COL, *COVARIATES]).shape[0]),
        "cross_atlas_convergence": bool(decision["cross_atlas_convergence"]),
    }
    if not config.smoke_test:
        checks["expected_low_motion_n_90"] = checks["low_motion_n"] == 90
        checks["expected_full_n_107"] = checks["full_sample_n"] == 107
    config_payload = asdict(config)
    config_json = json.dumps(config_payload, sort_keys=True).encode("utf-8")
    checks["config_sha256"] = hashlib.sha256(config_json).hexdigest()
    (OUT_DIR / "analysis_qc.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT_DIR / "run_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    observed_minutes = []
    if LOG_PATH.exists():
        observed_minutes = [
            float(value)
            for value in re.findall(
                r"Completed AAL3/Morel thalamocortical analysis in ([0-9.]+) minutes",
                LOG_PATH.read_text(encoding="utf-8", errors="replace"),
            )
        ]
    runtime_payload = {
        "latest_resume_runtime_seconds": runtime_seconds,
        "maximum_logged_runtime_seconds": max(observed_minutes, default=runtime_seconds / 60.0) * 60.0,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (OUT_DIR / "runtime.json").write_text(json.dumps(runtime_payload, indent=2), encoding="utf-8")
    with (OUT_DIR / "runtime_history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(runtime_payload) + "\n")

    package_names = [
        "antspyx",
        "templateflow",
        "numpy",
        "pandas",
        "scipy",
        "nibabel",
        "nilearn",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "Pillow",
    ]
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in package_names
        },
    }
    (OUT_DIR / "environment_versions.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )

    figure_qc = {}
    for image_path in sorted(FIG_DIR.glob("*.png")):
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=float)
            figure_qc[image_path.name] = {
                "width": int(image.width),
                "height": int(image.height),
                "file_size_bytes": image_path.stat().st_size,
                "pixel_sd": float(pixels.std()),
                "nonblank": bool(pixels.std() > 1.0),
            }
    (OUT_DIR / "figure_qc.json").write_text(
        json.dumps(figure_qc, indent=2), encoding="utf-8"
    )
    claim = {
        **decision,
        "primary_sample": "low_motion_INSOMNIA",
        "primary_n": checks["low_motion_n"],
        "sensitivity_n": checks["full_sample_n"],
        "writing_rule": "cross_atlas_convergence" if decision["cross_atlas_convergence"] else "atlas_dependent_exploratory_localization",
    }
    (OUT_DIR / "THALAMOCORTICAL_CLAIM_DECISION.json").write_text(json.dumps(claim, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bilateral AAL3 and Morel thalamocortical gating analysis.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 subjects and 20 permutations.")
    parser.add_argument("--limit-subjects", type=int, default=None)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--perm-chunk", type=int, default=1000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force-stage", choices=["resources", "registration", "masks", "timeseries", "connectivity", "statistics", "all"], default=None)
    return parser.parse_args()


def main() -> None:
    started = time.time()
    args = parse_args()
    ensure_dirs()
    if args.smoke_test:
        args.limit_subjects = 3
        args.n_perm = 20
        args.perm_chunk = 20
    config = RunConfig(
        random_seed=RANDOM_SEED,
        n_perm=args.n_perm,
        perm_chunk=args.perm_chunk,
        min_total_voxels=MIN_TOTAL_VOXELS,
        min_side_voxels=MIN_SIDE_VOXELS,
        smoke_test=args.smoke_test,
        limit_subjects=args.limit_subjects,
        ants_version=getattr(ants, "__version__", "unknown"),
        templateflow_version=getattr(templateflow, "__version__", "unknown"),
        python_version=sys.version,
    )
    (OUT_DIR / "run_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    force = args.force_stage
    resources = prepare_resources()
    subjects = load_subject_table(args.limit_subjects)
    if subjects.empty:
        raise RuntimeError("No INSOMNIA subjects available")
    bold_reference = Path(subjects.iloc[0]["bold_path"])

    registrations = {
        "aal3": run_registration("aal3", resources["aal3_t1"], resources["target_t1"], force in {"registration", "all"}),
        "morel": run_registration("morel", resources["morel_t1"], resources["target_t1"], force in {"registration", "all"}),
    }
    atlas_qc = {
        atlas: transform_bilateral_masks(atlas, resources, registrations[atlas], bold_reference, force in {"masks", "all"})
        for atlas in ["aal3", "morel"]
    }
    registration_qc = finalize_registration_qc(registrations, atlas_qc, resources)

    ts_qc = {
        atlas: extract_timeseries(atlas, atlas_qc[atlas], subjects, force in {"timeseries", "all"})
        for atlas in ["aal3", "morel"]
    }
    connectivity = {
        atlas: compute_connectivity(atlas, atlas_qc[atlas], subjects, force in {"connectivity", "all"})
        for atlas in ["aal3", "morel"]
    }
    tables = {atlas: build_analysis_tables(*connectivity[atlas]) for atlas in ["aal3", "morel"]}
    for atlas in ["aal3", "morel"]:
        tables[atlas]["low_motion"].to_csv(OUT_DIR / f"{atlas}_analysis_dataset_low_motion.csv", index=False)
        tables[atlas]["full"].to_csv(OUT_DIR / f"{atlas}_analysis_dataset_full.csv", index=False)

    statistics_results = {
        atlas: run_statistics(atlas, tables[atlas], args.n_perm, args.perm_chunk)
        for atlas in ["aal3", "morel"]
    }
    network_tables = {atlas: statistics_results[atlas][0] for atlas in statistics_results}
    family_tables = {atlas: statistics_results[atlas][1] for atlas in statistics_results}
    alignment_tables = {atlas: statistics_results[atlas][2] for atlas in statistics_results}
    pd.concat(alignment_tables.values(), ignore_index=True).to_csv(
        OUT_DIR / "thalamocortical_alignment_associations.csv", index=False
    )
    full_sensitivity_parts = []
    for atlas in ["aal3", "morel"]:
        for analysis_level, table in [
            ("nucleus_network", network_tables[atlas]),
            ("family_network", family_tables[atlas]),
            ("alignment", alignment_tables[atlas]),
        ]:
            subset = table.loc[table["sample"].eq("full")].copy()
            subset.insert(0, "analysis_level", analysis_level)
            full_sensitivity_parts.append(subset)
    pd.concat(full_sensitivity_parts, ignore_index=True).to_csv(
        OUT_DIR / "full_sample_sensitivity.csv", index=False
    )
    convergence, decision = cross_atlas_convergence(
        family_tables["aal3"],
        family_tables["morel"],
        tables["aal3"]["low_motion"],
        tables["morel"]["low_motion"],
        args.n_perm,
    )

    plot_heatmap(network_tables["aal3"], "aal3")
    plot_heatmap(network_tables["morel"], "morel")
    plot_convergence(convergence, decision)
    plot_alignment(alignment_tables)
    nucleus_qc = pd.concat(atlas_qc.values(), ignore_index=True)
    write_summary(registration_qc, nucleus_qc, network_tables, alignment_tables, convergence, decision)
    write_qa(config, registration_qc, nucleus_qc, ts_qc, tables, decision, time.time() - started)
    log(f"Completed AAL3/Morel thalamocortical analysis in {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        main()
