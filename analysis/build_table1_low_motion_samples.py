from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import numpy as np
import pandas as pd
import scipy
from scipy import stats








ROOT = _private_root()
WORKBOOK = ROOT / "clinical" / "table1.xlsx"
PATIENT_ID_SOURCE = (
    ROOT
    / "derivatives"
    / "contrastive_fc_pls_cv"
    / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
)
ANALYSIS_TABLE = ROOT / "derivatives" / "normative_fc" / "analysis_subject_table.csv"
OUTPUT_DIR = (
    ROOT
    / "derivatives"
    / "Table_1_low_motion_90INSOMNIA_95_57HC_2026_09_23"
)

OUTPUT_DOCX = OUTPUT_DIR / "TABLE1_LOW_MOTION_90INSOMNIA_95_57HC_WITH_DF.docx"
SOURCE_CSV = OUTPUT_DIR / "Table1_source_data.csv"
STATS_CSV = OUTPUT_DIR / "Table1_statistical_results.csv"
RESULTS_MD = OUTPUT_DIR / "TABLE1_RESULTS_PARAGRAPH.md"
AUDIT_MD = OUTPUT_DIR / "TABLE1_DATA_AND_STATISTICAL_AUDIT.md"
QA_JSON = OUTPUT_DIR / "Table1_QA.json"


@dataclass(frozen=True)
class VariableSpec:
    label: str
    variable: str
    clinical_column: str | None
    unit: str
    hc_expected_n: int
    patient_only: bool = False
    digits: int = 2
    categorical: bool = False


VARIABLES = [
    VariableSpec("Age, years", "age", "Age", "years", 95),
    VariableSpec(
        "Female sex, n (%)", "female", "Sex", "binary", 95, categorical=True
    ),
    VariableSpec("Education, years", "education", "Education_years", "years", 57),
    VariableSpec(
        "Mean framewise displacement, mm",
        "mean_fd",
        None,
        "mm",
        95,
        digits=3,
    ),
    VariableSpec(
        "Insomnia duration, months",
        "insomnia_duration",
        "Insominia_Duration",
        "months",
        0,
        patient_only=True,
    ),
    VariableSpec(
        "Total sleep time, h", "total_sleep_time", "total sleep time", "hours", 57
    ),
    VariableSpec(
        "Sleep onset latency, min",
        "sleep_onset_latency",
        "sleep-onset latency",
        "minutes",
        57,
    ),
    VariableSpec(
        "Sleep efficiency",
        "sleep_efficiency",
        "sleep efficiency",
        "proportion",
        57,
        digits=3,
    ),
    VariableSpec("PSQI score", "psqi", "PSQI", "score", 57),
    VariableSpec("ISI score", "isi", "ISI", "score", 57),
    VariableSpec("SDS score", "sds", "SDS", "score", 57),
    VariableSpec("SAS score", "sas", "SAS", "score", 57),
    VariableSpec("HAMA score", "hama", "HAMA", "score", 57),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_id(value: object) -> str:
    text = re.sub(r"[\s_-]+", "", str(value).strip().lower())
    match = re.search(r"(\d+)$", text)
    if not match:
        return ""
    return f"sub{int(match.group(1)):03d}"


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def female_from_sex(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .map({"F": 1.0, "M": 0.0})
    )


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def load_samples() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    for path in (WORKBOOK, PATIENT_ID_SOURCE, ANALYSIS_TABLE):
        require_file(path)

    hc_workbook = pd.read_excel(WORKBOOK, sheet_name=0)
    insomnia_workbook = pd.read_excel(WORKBOOK, sheet_name=1)
    for frame in (hc_workbook, insomnia_workbook):
        frame["subject_id"] = frame["ID"].map(normalize_id)
        frame.drop(frame.loc[frame["subject_id"].eq("")].index, inplace=True)
        if frame["subject_id"].duplicated().any():
            duplicated = frame.loc[frame["subject_id"].duplicated(), "subject_id"].tolist()
            raise AssertionError(f"Duplicate workbook subject IDs: {duplicated}")

    patient_ids_frame = pd.read_csv(PATIENT_ID_SOURCE)
    patient_ids = set(patient_ids_frame["subject_id"].map(normalize_id))
    if len(patient_ids) != 90:
        raise AssertionError(f"Expected 90 frozen patient IDs, found {len(patient_ids)}.")

    analysis = pd.read_csv(ANALYSIS_TABLE)
    analysis["subject_id_norm"] = analysis["subject_id"].map(normalize_id)
    analysis["mean_fd_numeric"] = numeric(analysis["mean_fd"])
    if analysis[["group", "subject_id_norm"]].duplicated().any():
        raise AssertionError("Duplicate group + subject IDs in analysis_subject_table.csv.")

    patients = insomnia_workbook.loc[
        insomnia_workbook["subject_id"].isin(patient_ids)
    ].copy()
    patient_imaging = analysis.loc[
        analysis["group"].eq("INSOMNIA"),
        ["subject_id_norm", "mean_fd_numeric"],
    ].rename(columns={"subject_id_norm": "subject_id"})
    patients = patients.merge(
        patient_imaging,
        on="subject_id",
        how="left",
        validate="one_to_one",
    )
    if len(patients) != 90 or patients["subject_id"].nunique() != 90:
        raise AssertionError("The frozen low-motion patient sample did not resolve to 90 unique records.")
    if patients["mean_fd_numeric"].isna().any() or (patients["mean_fd_numeric"] > 0.30).any():
        raise AssertionError("At least one frozen patient lacks mean FD or exceeds 0.30 mm.")

    hc_imaging = analysis.loc[
        analysis["group"].eq("HC") & analysis["mean_fd_numeric"].le(0.30)
    ].copy()
    if len(hc_imaging) != 95 or hc_imaging["subject_id_norm"].nunique() != 95:
        raise AssertionError(
            f"Expected 95 unique low-motion HC, found {len(hc_imaging)} rows and "
            f"{hc_imaging['subject_id_norm'].nunique()} unique IDs."
        )

    hc95 = pd.DataFrame(
        {
            "subject_id": hc_imaging["subject_id_norm"].astype(str),
            "age": numeric(hc_imaging["age"]),
            "female": numeric(hc_imaging["female"]),
            "mean_fd_qc": hc_imaging["mean_fd_numeric"].astype(float),
        }
    )
    if hc95[["age", "female"]].isna().any().any():
        raise AssertionError("Age or sex is missing in the 95 low-motion HC sample.")

    clinical_columns = [
        "Education_years",
        "sleep-onset latency",
        "sleep efficiency",
        "total sleep time",
        "PSQI",
        "ISI",
        "SDS",
        "SAS",
        "HAMA",
    ]
    hc_complete_mask = pd.Series(True, index=hc_workbook.index)
    for column in clinical_columns:
        hc_complete_mask &= numeric(hc_workbook[column]).notna()
    hc_clinical_complete = hc_workbook.loc[hc_complete_mask].copy()
    if len(hc_clinical_complete) != 77:
        raise AssertionError(
            f"Expected 77 clinically complete HC records, found {len(hc_clinical_complete)}."
        )

    hc57 = hc_clinical_complete.loc[
        hc_clinical_complete["subject_id"].isin(set(hc95["subject_id"]))
    ].copy()
    if len(hc57) != 57 or hc57["subject_id"].nunique() != 57:
        raise AssertionError(
            f"Expected 57 clinically complete low-motion HC, found {len(hc57)}."
        )
    if not set(hc57["subject_id"]).issubset(set(hc95["subject_id"])):
        raise AssertionError("The 57 clinical HC are not a strict subset of the 95 low-motion HC.")

    hc95 = hc95.merge(
        hc57[["subject_id", *clinical_columns]],
        on="subject_id",
        how="left",
        validate="one_to_one",
    )

    sample_info = {
        "patient_n": len(patients),
        "low_motion_hc_n": len(hc95),
        "clinical_low_motion_hc_n": len(hc57),
        "low_motion_hc_without_complete_clinical_n": len(hc95) - len(hc57),
        "patient_mean_fd_max": float(patients["mean_fd_numeric"].max()),
        "hc_mean_fd_max": float(hc95["mean_fd_qc"].max()),
        "clinical_hc_ids": sorted(hc57["subject_id"].tolist()),
        "hc_without_complete_clinical_ids": sorted(
            set(hc95["subject_id"]) - set(hc57["subject_id"])
        ),
    }
    return patients, hc95, hc57, sample_info


def build_source_data(patients: pd.DataFrame, hc95: pd.DataFrame) -> pd.DataFrame:
    patient_source = pd.DataFrame(
        {
            "group": "INSOMNIA",
            "subject_id": patients["subject_id"],
            "age": numeric(patients["Age"]),
            "female": female_from_sex(patients["Sex"]),
            "education": numeric(patients["Education_years"]),
            "mean_fd": numeric(patients["mean_fd_numeric"]),
            "insomnia_duration": numeric(patients["Insominia_Duration"]),
            "total_sleep_time": numeric(patients["total sleep time"]),
            "sleep_onset_latency": numeric(patients["sleep-onset latency"]),
            "sleep_efficiency": numeric(patients["sleep efficiency"]),
            "psqi": numeric(patients["PSQI"]),
            "isi": numeric(patients["ISI"]),
            "sds": numeric(patients["SDS"]),
            "sas": numeric(patients["SAS"]),
            "hama": numeric(patients["HAMA"]),
            "clinical_complete_for_table1": True,
        }
    )

    control_source = pd.DataFrame(
        {
            "group": "HC",
            "subject_id": hc95["subject_id"],
            "age": numeric(hc95["age"]),
            "female": numeric(hc95["female"]),
            "education": numeric(hc95["Education_years"]),
            "mean_fd": numeric(hc95["mean_fd_qc"]),
            "insomnia_duration": np.nan,
            "total_sleep_time": numeric(hc95["total sleep time"]),
            "sleep_onset_latency": numeric(hc95["sleep-onset latency"]),
            "sleep_efficiency": numeric(hc95["sleep efficiency"]),
            "psqi": numeric(hc95["PSQI"]),
            "isi": numeric(hc95["ISI"]),
            "sds": numeric(hc95["SDS"]),
            "sas": numeric(hc95["SAS"]),
            "hama": numeric(hc95["HAMA"]),
            "clinical_complete_for_table1": numeric(hc95["PSQI"]).notna(),
        }
    )
    source = pd.concat([patient_source, control_source], ignore_index=True)
    return source.sort_values(["group", "subject_id"]).reset_index(drop=True)


def describe(values: pd.Series) -> dict[str, float | int]:
    x = numeric(values).dropna().to_numpy(float)
    return {
        "n": int(len(x)),
        "missing": int(len(values) - len(x)),
        "mean": float(np.mean(x)) if len(x) else np.nan,
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        "min": float(np.min(x)) if len(x) else np.nan,
        "max": float(np.max(x)) if len(x) else np.nan,
    }


def welch_df(x: np.ndarray, y: np.ndarray) -> float:
    vx = np.var(x, ddof=1) / len(x)
    vy = np.var(y, ddof=1) / len(y)
    return float((vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1)))


def calculate_results(source: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for spec in VARIABLES:
        insomnia_values = source.loc[source["group"].eq("INSOMNIA"), spec.variable]
        hc_values = source.loc[source["group"].eq("HC"), spec.variable]
        insomnia_desc = describe(insomnia_values)
        hc_desc = describe(hc_values)
        row: dict[str, object] = {
            "characteristic": spec.label,
            "variable": spec.variable,
            "unit": spec.unit,
            "display": "n (%)" if spec.categorical else "mean +/- SD",
            "display_digits": spec.digits,
            **{f"insomnia_{key}": value for key, value in insomnia_desc.items()},
            **{f"hc_{key}": value for key, value in hc_desc.items()},
            "test": "Not tested",
            "statistic_name": np.nan,
            "statistic": np.nan,
            "degrees_freedom": np.nan,
            "p_value_two_sided": np.nan,
        }
        if insomnia_desc["n"] != 90:
            raise AssertionError(
                f"{spec.variable}: expected 90 patient observations, found {insomnia_desc['n']}."
            )
        if spec.patient_only:
            if hc_desc["n"] != 0:
                raise AssertionError(f"{spec.variable}: patient-only variable contains HC data.")
            rows.append(row)
            continue
        if hc_desc["n"] != spec.hc_expected_n:
            raise AssertionError(
                f"{spec.variable}: expected {spec.hc_expected_n} HC observations, found {hc_desc['n']}."
            )

        x = numeric(insomnia_values).dropna().to_numpy(float)
        y = numeric(hc_values).dropna().to_numpy(float)
        if spec.categorical:
            table = np.asarray(
                [
                    [int(np.sum(x == 1)), int(np.sum(x == 0))],
                    [int(np.sum(y == 1)), int(np.sum(y == 0))],
                ]
            )
            chi2, p_value, dof, expected = stats.chi2_contingency(
                table, correction=False
            )
            if np.any(expected < 5):
                odds_ratio, p_value = stats.fisher_exact(table, alternative="two-sided")
                row.update(
                    {
                        "test": "Fisher exact test",
                        "statistic_name": "odds ratio",
                        "statistic": float(odds_ratio),
                        "p_value_two_sided": float(p_value),
                    }
                )
            else:
                row.update(
                    {
                        "test": "Pearson chi-square test",
                        "statistic_name": "chi-square",
                        "statistic": float(chi2),
                        "degrees_freedom": float(dof),
                        "p_value_two_sided": float(p_value),
                    }
                )
        else:
            result = stats.ttest_ind(x, y, equal_var=False)
            row.update(
                {
                    "test": "Welch independent-samples t-test",
                    "statistic_name": "t",
                    "statistic": float(result.statistic),
                    "degrees_freedom": welch_df(x, y),
                    "p_value_two_sided": float(result.pvalue),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    patients, hc95, hc57, sample_info = load_samples()
    source = build_source_data(patients, hc95)
    results = calculate_results(source)

    source.to_csv(SOURCE_CSV, index=False)
    results.to_csv(STATS_CSV, index=False)

if __name__ == "__main__":
    main()
