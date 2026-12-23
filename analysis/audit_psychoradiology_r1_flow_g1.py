"""Rebuild the patient flow, motion selection comparison, and direct G1-SDS test."""
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy import stats


ROOT = _private_root()
D = ROOT / "derivatives"
OUT = D / "psychoradiology_R1_flow_motion_G1_2026_11_28"
CV = D / "contrastive_fc_pls_cv"
PREFIX = "ensemble_scores_schaefer200_default_gsr_"
FILES = {
    "workbook": ROOT / "Insomnia.xlsx",
    "imaging": D / "normative_fc/analysis_subject_table.csv",
    "primary": CV / (PREFIX + "low_motion_cpc10.csv"),
    "sensitivity": CV / (PREFIX + "main_cpc10.csv"),
    "aal3": D / "thalamocortical_gating_aal3_morel/aal3_analysis_dataset_full.csv",
    "morel": D / "thalamocortical_gating_aal3_morel/morel_analysis_dataset_full.csv",
    "gradient": D / "cortical_gradient_contrastive_extension/subject_cortical_gradient_metrics.csv",
    "table1": D / "Table_1_low_motion_90INSOMNIA_95_57HC_2026_09_23/Table1_source_data.csv",
}
COV = ["age", "female", "Education_years", "mean_fd"]
SCALES = ["SDS", "SAS", "HAMA", "ISI", "PSQI"]
SLEEP = ["sleep efficiency", "total sleep time"]
SCORE = "predicted_lv1_brain_score_sds_aligned"
SEED = 20261128
B = 10_000


def keyed(frame, key="subject_id"):
    frame = frame.copy()
    digits = frame[key].astype(str).str.strip().str.extract(r"^sub-?(\d+)$", expand=False)
    if digits.isna().any():
        raise ValueError(f"Invalid ID in {key}")
    frame.index = digits.astype(int).map(lambda n: f"sub-{n:03d}")
    frame.index.name = "patient_id"
    assert frame.index.is_unique
    return frame.sort_index()


def patient_file(key):
    frame = pd.read_csv(FILES[key])
    if "group" in frame:
        frame = frame.loc[frame.group.eq("INSOMNIA")]
    return keyed(frame)


def prepare():
    image = pd.read_csv(FILES["imaging"])
    assert not image.duplicated(["group", "subject_id"]).any()
    assert image.mean_fd.notna().all() and image.mean_fd.ge(0).all()
    hc = image.loc[image.group.eq("HC")]
    assert (len(hc), hc.mean_fd.le(.30).sum()) == (108, 95)
    pat = keyed(image.loc[image.group.eq("INSOMNIA")])
    raw = pd.read_excel(FILES["workbook"], sheet_name="Insomnia组",
                        usecols=["ID", "Sex", "Age", "Education_years", *SCALES, *SLEEP])
    raw = keyed(raw.loc[raw.ID.notna()], "ID")
    assert pat.index.isin(raw.index).all()
    paired = raw.loc[pat.index]
    for col in ["Age", "Education_years", *SCALES, *SLEEP]:
        np.testing.assert_allclose(pd.to_numeric(paired[col]), pat[col], equal_nan=True)
    np.testing.assert_array_equal(paired.Sex.str.strip().str.upper().map({"M": 0, "F": 1}), pat.female)
    np.testing.assert_allclose(pd.to_numeric(paired.Age), pat.age)
    pat["low_motion"] = pat.mean_fd.le(.30)
    pat["complete"] = pat[COV + SCALES + SLEEP].notna().all(axis=1)
    primary, full = patient_file("primary"), patient_file("sensitivity")
    keep = pat.low_motion & pat.complete
    assert set(pat.index[keep]) == set(primary.index)
    assert set(pat.index[pat.complete]) == set(full.index) == set(patient_file("aal3").index) == set(patient_file("morel").index)
    for col in COV + ["SDS", "SAS", "HAMA"]:
        np.testing.assert_allclose(primary[col], pat.loc[primary.index, col])
    table1 = patient_file("table1")
    assert table1.index.equals(primary.index)
    for col in SCALES:
        np.testing.assert_allclose(pat.loc[primary.index, col], table1[col.lower()])
        assert pat[col].notna().equals(pat.complete)

    flow = pd.crosstab(pat.complete, pat.low_motion).reindex(index=[True, False], columns=[True, False])
    np.testing.assert_array_equal(flow, [[90, 17], [19, 5]])
    flow.columns = ["low_motion", "above_threshold"]
    flow.index = pd.Index(["complete", "incomplete"], name="clinical_status")
    flow["total"] = flow.sum(axis=1)
    flow.loc["total"] = flow.sum()
    audit = pat[["mean_fd", "low_motion", "complete", *SCALES]].copy()
    audit["in_primary"] = keep
    audit["in_sensitivity"] = pat.index.isin(full.index)
    audit["missing_fields"] = pat[COV + SCALES + SLEEP].isna().apply(lambda row: "|".join(row.index[row]), axis=1)
    return pat, primary, flow, audit


def compare_motion(pat):
    rows = []
    for col in SCALES:
        keep = pat.loc[pat.complete & pat.low_motion, col].to_numpy()
        omit = pat.loc[pat.complete & ~pat.low_motion, col].to_numpy()
        test = stats.ttest_ind(omit, keep, equal_var=False, alternative="two-sided")
        lo, hi = test.confidence_interval()
        rows.append(dict(scale=col, retained_n=len(keep), excluded_n=len(omit),
                         retained_mean=keep.mean(), retained_sd=keep.std(ddof=1),
                         excluded_mean=omit.mean(), excluded_sd=omit.std(ddof=1),
                         diff_excluded_minus_retained=omit.mean()-keep.mean(),
                         ci95_low=lo, ci95_high=hi, t=test.statistic, df=test.df, p=test.pvalue))
    result = pd.DataFrame(rows)
    result["q_BH_five_scales"] = stats.false_discovery_control(result.p)
    return result


def corr(a, b):
    return np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b))


def residualize(x, design):
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def direct_g1(primary):
    grad = patient_file("gradient")
    g = grad.loc[primary.index]
    assert g.window.eq("full").all() and g.G1_deviation.between(0, 2).all()
    np.testing.assert_allclose(primary[COV], g[COV], atol=1e-8)
    df = primary[COV + ["SDS"]].assign(G1_deviation=g.G1_deviation).copy()
    assert df.shape[0] == 90 and np.isfinite(df.to_numpy()).all()
    design = np.column_stack((np.ones(len(df)), df[COV]))
    assert np.linalg.matrix_rank(design) == design.shape[1]
    qr = np.linalg.qr(design, mode="reduced")[0]
    x, y = df.G1_deviation.to_numpy(), df.SDS.to_numpy()
    xr, yr = residualize(x, design), residualize(y, design)
    reference = corr(xr, residualize(primary[SCORE], design))
    assert round(reference, 3) == -.332
    r = corr(xr, yr)
    dof = len(y) - design.shape[1] - 1
    t = r*np.sqrt(dof/(1-r*r))
    # Freedman-Lane: permute SDS reduced-model residuals and refit nuisance effects.
    rng = np.random.default_rng(SEED)
    exceed = 0
    for _ in range(B):
        perm = rng.permutation(yr)
        rp = corr(xr, perm - qr @ (qr.T @ perm))
        exceed += abs(rp) >= abs(r)
    # Resample intact participants; re-estimate both nuisance regressions each time.
    rng = np.random.default_rng(SEED + 1)
    boot = np.empty(B)
    for i in range(B):
        idx = rng.integers(len(y), size=len(y))
        res = residualize(np.column_stack((x[idx], y[idx])), design[idx])
        boot[i] = corr(res[:, 0], res[:, 1])
    assert np.isfinite(boot).all()
    lo, hi = np.quantile(boot, [.025, .975])
    # Independent check via the coefficient t statistic from the full model.
    full = np.column_stack((design, x))
    beta = np.linalg.lstsq(full, y, rcond=None)[0]
    sigma2 = np.sum((y-full @ beta)**2) / dof
    np.testing.assert_allclose(t, beta[-1]/np.sqrt(sigma2*np.linalg.inv(full.T@full)[-1,-1]), rtol=1e-9)
    df["G1_resid"] = xr
    df["SDS_resid"] = yr
    row = dict(n=len(df), partial_r=r, ci95_boot_low=lo, ci95_boot_high=hi, df=dof, t=t,
               p_parametric=2*stats.t.sf(abs(t), dof), p_permutation=(1+exceed)/(1+B),
               n_exceed=int(exceed), n_permutations=B, bootstrap_n=B, seed_perm=SEED,
               seed_boot=SEED+1, qc_score_G1_partial_r=reference)
    return df, pd.DataFrame([row])


def run():
    pat, primary, flow, audit = prepare()
    scales = compare_motion(pat)
    points, direct = direct_g1(primary)
    private = OUT / "internal_subject_level"
    private.mkdir(parents=True, exist_ok=True)
    flow.to_csv(OUT/"patient_flow.csv")
    scales.to_csv(OUT/"motion_scale_comparison.csv", index=False)
    direct.to_csv(OUT/"G1_SDS_partial_correlation.csv", index=False)
    audit.to_csv(private/"flow_and_scale_availability.csv")
    points.to_csv(private/"primary_G1_SDS.csv")
    qa = {"status":"PASS", "python":platform.python_version(), "pandas":pd.__version__,
          "numpy":np.__version__, "scipy":scipy.__version__,
          "input_files":{k:{"path":str(v), "sha256":hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in FILES.items()},
          "checks":["Patient-level clinical and demographic fields match the workbook for 131 patients",
                    "90 primary IDs match the clinical-complete and low-motion intersection",
                    "107 sensitivity IDs match both full thalamic atlases",
                    "Five primary scales match Table 1 and each has 17 observed excluded patients",
                    "Published brain score-G1 coefficient reproduced to three decimals",
                    "Direct partial-correlation t independently agrees with full regression"]}
    (OUT/"audit.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    print(flow.to_string())
    print(scales.to_string(index=False))
    print(direct.to_string(index=False))


if __name__ == "__main__":
    run()
