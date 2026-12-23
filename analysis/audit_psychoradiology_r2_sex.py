"""Psychoradiology R1: reviewer 2, comments 1-2. Read frozen data only."""
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
import hashlib
import json
import platform

import numpy as np
import pandas as pd
from scipy import stats, __version__ as scipy_version

ROOT = _private_root()
D = ROOT / "derivatives"
OUT = D / "psychoradiology_R2_sex_2026_12_15"
T1 = D / "Table_1_low_motion_90INSOMNIA_95_57HC_2026_09_23/Table1_source_data.csv"
OOF = D / "contrastive_fc_pls_cv/ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv"
BOOK = ROOT / "Insomnia.xlsx"
MEASURES = {
    "total_sleep_time": ("total sleep time", "Total sleep time, h"),
    "sleep_onset_latency": ("sleep-onset latency", "Sleep onset latency, min"),
    "sleep_efficiency": ("sleep efficiency", "Sleep efficiency, %"),
    "psqi": ("PSQI", "PSQI"),
    "isi": ("ISI", "ISI"),
    "hama": ("HAMA", "HAMA"),
    "sds": ("SDS", "SDS"),
    "sas": ("SAS", "SAS"),
}


def patients(path):
    df = pd.read_csv(path).query("group == 'INSOMNIA'").copy()
    ids = df.subject_id.str.strip().str.extract(r"^sub-?([0-9]+)$", expand=False).astype(int)
    assert len(ids) == 90 and ids.is_unique and df.mean_fd.le(.30).all()
    return df.set_index(ids).sort_index()


def checked_sample():
    a, b = patients(T1), patients(OOF)
    assert a.index.equals(b.index)
    np.testing.assert_array_equal(a.female, b.female)
    assert a.female.value_counts().to_dict() == {1: 67, 0: 23}
    w = pd.read_excel(BOOK, sheet_name="Insomnia组",
                      usecols=["ID", "Sex"] + [v[0] for v in MEASURES.values()])
    ids = w.ID.astype(str).str.strip().str.extract(r"^sub-?([0-9]+)$", expand=False)
    w = w.set_index(pd.to_numeric(ids)).loc[a.index]
    assert w.index.is_unique
    np.testing.assert_array_equal(w.Sex.map({"F": 1, "M": 0}), a.female)
    for key, (field, _) in MEASURES.items():
        assert np.isfinite(a[key]).all()
        np.testing.assert_allclose(a[key], pd.to_numeric(w[field]), rtol=0, atol=1e-10)
    assert a.sleep_efficiency.between(0, 1).all()
    a["sleep_efficiency"] *= 100
    return a


def compare(a, key):
    f, m = (a.loc[a.female == code, key].to_numpy() for code in [1, 0])
    t = stats.ttest_ind(f, m, equal_var=False, alternative="two-sided")
    ci = t.confidence_interval(.95)
    bf = stats.levene(f, m, center="median")
    # Cross-check the dispersion statistic as ANOVA on absolute deviations.
    alt = stats.f_oneway(abs(f - np.median(f)), abs(m - np.median(m)))
    np.testing.assert_allclose([bf.statistic, bf.pvalue], [alt.statistic, alt.pvalue])
    diff = f.mean() - m.mean()
    se = np.sqrt(f.var(ddof=1) / len(f) + m.var(ddof=1) / len(m))
    np.testing.assert_allclose([t.statistic, ci.low, ci.high],
                               [diff / se, *stats.t.interval(.95, t.df, loc=diff, scale=se)])
    return dict(measure=key, label=MEASURES[key][1], n_women=len(f), n_men=len(m),
                women_mean=f.mean(), women_sd=f.std(ddof=1), men_mean=m.mean(),
                men_sd=m.std(ddof=1), difference=diff, ci_low=ci.low, ci_high=ci.high,
                welch_t=t.statistic, welch_df=t.df, p_mean=t.pvalue,
                brown_forsythe_F=bf.statistic, df1=1, df2=len(f)+len(m)-2, p_spread=bf.pvalue)


def calculate():
    a = checked_sample()
    invalid = ~a.isi.between(0, 28)
    if invalid.any():
        import warnings
        warnings.warn("Out-of-range scale values: verify the clinical source; frozen values retained.")
    result = pd.DataFrame(compare(a, key) for key in MEASURES)
    p = result[["p_mean", "p_spread"]].to_numpy()
    result[["q_mean", "q_spread"]] = stats.false_discovery_control(p.ravel(), method="bh").reshape(p.shape)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "sex_comparisons_frozen.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    calculate()
