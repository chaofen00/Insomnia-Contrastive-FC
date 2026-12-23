"""Psychoradiology R1 minor 5: within-scan stability of frozen G1 metrics."""
import hashlib
import json
import platform
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import numpy as np
import pandas as pd


ROOT = _private_root()
DERIV = ROOT / "derivatives"
GRAD = DERIV / "cortical_gradient_contrastive_extension"
FILES = {
    "halves": GRAD / "split_half_gradient_metrics.csv",
    "original": GRAD / "gradient_split_half_reliability.csv",
    "primary": DERIV / "contrastive_fc_pls_cv" / "ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv",
}
OUT = DERIV / "psychoradiology_R1_G1_ICC_CI_2026_12_15"
METRICS = ["G1_deviation", "G1_range", "G1_dispersion", "G1_default_sensory_separation"]
KEY = ["group", "subject_id"]
WINDOWS = ["first120", "last120"]
SEED, B, N = 20261215, 10_000, 90


def read_pairs():
    for path in FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    half = pd.read_csv(FILES["halves"])
    primary = pd.read_csv(FILES["primary"]).set_index(KEY, verify_integrity=True).sort_index()
    spec = {"atlas": "schaefer200", "strategy": "default_gsr", "analysis": "low_motion", "n_cpcs": 10}
    if (len(primary) != N or set(primary.index.get_level_values("group")) != {"INSOMNIA"}
            or not primary.mean_fd.between(0, 0.30).all()
            or any(not primary[k].eq(v).all() for k, v in spec.items())):
        raise ValueError("Unexpected primary cohort or model")
    if len(half) != 2*N or set(half.window) != set(WINDOWS) or half[KEY].isna().any().any():
        raise ValueError("Unexpected participant or window counts")
    cov = ["age", "female", "Education_years", "mean_fd"]
    pairs = []
    for window in WINDOWS:
        frame = half.loc[half.window.eq(window)].set_index(KEY, verify_integrity=True).sort_index()
        if not frame.index.equals(primary.index):
            raise ValueError(f"Participant mismatch in {window}")
        np.testing.assert_allclose(frame[cov], primary[cov], atol=1e-9, rtol=0, equal_nan=False)
        if not frame.G1_deviation.between(0, 2).all():
            raise ValueError("Invalid G1 deviation")
        pairs.append(frame[METRICS].to_numpy(dtype=float))
    x = np.stack(pairs, axis=2)  # patient, metric, half
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite paired data")
    return x


def icc21(x):
    """Two-way random, absolute agreement, single measure. Last axes: patient, half."""
    n, k = x.shape[-2:]
    person = x.mean(-1, keepdims=True)
    half = x.mean(-2, keepdims=True)
    resid = x - person - half + half.mean(-1, keepdims=True)
    ms_person = k * person[..., 0].var(-1, ddof=1)
    ms_half = n * half[..., 0, :].var(-1, ddof=1)
    ms_error = (resid**2).sum((-1, -2)) / ((n - 1) * (k - 1))
    return (ms_person - ms_error) / (ms_person + (k - 1)*ms_error + k*(ms_half - ms_error)/n)


def paired_check(x):
    """Independent two-column identity based on sample covariance and squared differences."""
    a, b = x[..., 0], x[..., 1]
    n = a.shape[-1]
    cov = ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).sum(-1)/(n - 1)
    return 2*cov / (2*cov + ((a - b)**2).mean(-1))


def main():
    pairs = read_pairs()
    archived = pd.read_csv(FILES["original"]).set_index("metric", verify_integrity=True).loc[METRICS]
    points = icc21(pairs.transpose(1, 0, 2))
    np.testing.assert_array_equal(archived.n.to_numpy(), np.full(len(METRICS), N))
    np.testing.assert_allclose(points, archived.icc_2_1.to_numpy(), rtol=0, atol=1e-12)
    # One draw per patient keeps the two scan segments together for every metric.
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, N, size=(B, N), dtype=np.int64)
    samples = np.empty((B, len(METRICS)))
    max_error = 0.0
    for i in range(0, B, 250):
        batch = pairs[indices[i:i+250]].transpose(0, 2, 1, 3)
        values = icc21(batch)
        error = np.abs(values - paired_check(batch))
        if not np.isfinite(error).all() or error.max() > 1e-11:
            raise ArithmeticError("Nonfinite or inconsistent bootstrap ICCs")
        max_error = max(max_error, float(error.max()))
        samples[i:i+250] = values
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
    result = pd.DataFrame({
        "metric": METRICS, "n": N, "icc_2_1": points, "ci95_low": lower, "ci95_high": upper,
        "n_bootstrap": B, "seed": SEED,
    })
    audit = {
        "status": "PASS", "manuscript_metric": METRICS[0], "other_metrics": "additional QC only",
        "windows": WINDOWS, "n_paired": N, "exact_primary_id_and_covariate_match": True,
        "estimator": "ICC(2,1): two-way random, single measure, absolute agreement",
        "ci": "pointwise 95% percentile, paired participant resampling of fixed split-half metrics",
        "bootstrap_n": B, "rng": "numpy PCG64", "seed": SEED, "exclusions": 0,
        "max_abs_archive_error": float(np.abs(points-archived.icc_2_1.to_numpy()).max()),
        "max_abs_bootstrap_formula_difference": max_error,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "sources": {k: {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                    for k,p in {**FILES, "script": Path(__file__).resolve()}.items()},
    }
    OUT.mkdir(exist_ok=True, parents=True)
    result.to_csv(OUT / "gradient_icc95.csv", index=False)
    pd.DataFrame(samples, columns=METRICS).to_csv(OUT / "paired_bootstrap_iccs.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    print(result.to_string(index=False))
    print("Maximum bootstrap cross-check error:", max_error)


if __name__ == "__main__":
    main()
