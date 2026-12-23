"""Reviewer 1.6: education in fold-level FC preprocessing; no imputation."""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.cross_decomposition import PLSCanonical
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import run_cv_affect_validation as cv

ROOT = _private_root()
D = ROOT / "derivatives"
OUT = D / "psychoradiology_R1_education_2026_11_28"
TABLE = D / "Table_1_low_motion_90INSOMNIA_95_57HC_2026_09_23" / "Table1_source_data.csv"
FROZEN = D / "contrastive_fc_pls_cv/schaefer200/default_gsr/low_motion/cv_oof_predictions.csv"
ARMS = ("original95", "matched57", "education57")
SCORE = "predicted_lv1_brain_score_sds_aligned"
NREP, NFOLD, CV_SEED, NPERM, PERM_SEED = 20, 5, 20260504, 4999, 20261128


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rrows(a, b):
    a, b = a-a.mean(-1, keepdims=True), b-b.mean(-1, keepdims=True)
    return (a*b).sum(-1) / np.sqrt((a*a).sum(-1)*(b*b).sum(-1))


def batch_pls(x, t, ys):
    # Canonical mode-A NIPALS, one component. Normalization cancels the
    # scalar denominators so iterations only require X'Y (10 by 3).
    xmean = x.mean(0)
    c = (x-xmean).T @ (ys-ys.mean(1, keepdims=True))
    assert np.all(np.linalg.norm(c[:, :, 0], axis=1) > 1e-10)
    ii = np.arange(len(ys))
    v = np.zeros((len(ii), 3, 1))
    v[:, 0, 0] = 1
    old = np.full((len(ii), 10, 1), 100.)
    directions = np.empty((len(ii), 10))
    for _ in range(1000):
        w = c @ v
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        v = c.transpose(0, 2, 1) @ w
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        done = ((w-old)**2).sum(axis=(1, 2)) < 1e-6
        directions[ii[done]] = w[done, :, 0]*np.where(v[done, 1, 0] < 0, -1., 1.)[:, None]
        if done.all():
            break
        keep = ~done
        ii, c, v, old = ii[keep], c[keep], v[keep], w[keep]
    else:
        raise ArithmeticError("NIPALS failed to converge")
    return directions @ (t-xmean).T


def run():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    paths = cv.dataset_paths(ROOT, "schaefer200", "default_gsr")
    sources = [paths.metadata_path, paths.table_path, paths.edges_path, TABLE, FROZEN,
               Path(cv.__file__), Path(__file__).resolve()]
    hashes = {str(p): digest(p) for p in sources}
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, scipy=scipy.__version__)
    signature = hashlib.sha256(json.dumps([hashes, versions], sort_keys=True).encode()).hexdigest()[:16]
    cache = OUT / "internal_checkpoints" / signature
    cache.mkdir(parents=True, exist_ok=True)
    df, edges = cv.load_dataset(ROOT, "schaefer200", "default_gsr")
    hc, pat = cv.eligible_indices(df, "low_motion")
    hc57 = hc[df.loc[hc, "Education_years"].notna()]
    assert edges.shape == (239, 19900) and (len(hc), len(hc57), len(pat)) == (95, 57, 90)
    ids = ["group", "subject_id"]
    assert not df.duplicated(ids).any()
    alltab = df.loc[np.r_[hc, pat]].copy()
    alltab["subject_id"] = alltab.subject_id.str.replace("-", "", regex=False)
    table = pd.read_csv(TABLE)
    check = alltab.merge(table, on=ids, validate="one_to_one", how="outer", indicator=True)
    assert (check._merge == "both").all()
    np.testing.assert_allclose(check.Education_years, check.education, equal_nan=True)
    frozen = pd.read_csv(FROZEN).query("n_cpcs == 10")
    assert len(frozen) == 1800 and not frozen.duplicated(["repeat", "subject_id"]).any()
    pts = df.loc[pat].reset_index(drop=True)
    assert set(pts.subject_id) == set(frozen.subject_id) and len(pts)==pts.subject_id.nunique()
    base = list(cv.CPCA_COVARIATES)
    full = list(cv.PLS_COVARIATES)
    design, _ = cv.covariate_matrix_apply(pts, full)
    assert np.linalg.matrix_rank(design) == 5
    R = np.eye(len(pat)) - design @ np.linalg.pinv(design)
    y = pts[cv.AFFECT_PHENOTYPES].to_numpy(float)
    assert cv.AFFECT_PHENOTYPES == ["SAS", "SDS", "HAMA"]
    # Shared multivariate Freedman-Lane draws. The full-cohort nuisance fit
    # is used only to generate null outcomes, never in predictive fitting.
    residual = R @ y
    rng = np.random.default_rng(PERM_SEED)
    donors = np.array([rng.permutation(len(pat)) for _ in range(NPERM)])
    Y = np.concatenate([y[None], (y-residual)[None]+residual[donors]])
    zys = Y[:, :, 1] @ R.T
    frozen_lookup = frozen.set_index(["repeat", "fold", "subject_id"])[SCORE]
    reference_avg = frozen.groupby("subject_id")[SCORE].mean().loc[pts.subject_id].to_numpy()
    frozen_r = cv.partial_correlation(pts.assign(frozen_oof=reference_avg), "frozen_oof", "SDS")[0]
    assert round(frozen_r, 3) == 0.214
    keys = []
    for rep in range(NREP):
        kfold = KFold(NFOLD, shuffle=True, random_state=CV_SEED+rep)
        for fold, (tr, te) in enumerate(kfold.split(pat), 1):
            assert not set(pat[te]).intersection(np.r_[pat[tr], hc])
            fid = list(zip([rep+1]*len(te), [fold]*len(te), pts.subject_id.iloc[te]))
            ref = frozen_lookup.loc[fid].to_numpy()
            keys.append((rep, fold, tr, te, ref))
    # First build all representations from the exact historical fit function.
    for arm in ARMS:
        for rep, fold, tr, te, ref in keys:
            path = cache / f"{arm}_r{rep+1:02d}_f{fold}.npz"
            if path.exists():
                continue
            hh = hc if arm == "original95" else hc57
            cc = full if arm == "education57" else base
            train = df.loc[np.r_[hh, pat[tr]]]
            assert train[cc].notna().all().all()
            assert np.linalg.matrix_rank(cv.covariate_matrix_apply(train, cc)[0]) == len(cc)+1
            with patch.object(cv, "CPCA_COVARIATES", cc):
                a, b = cv.fit_cpca_project(df, edges, hh, pat[tr], pat[te], 100, CV_SEED+1000*rep+fold)
            x, t = cv.residualize_train_apply(a[:, :10], b[:, :10], pts.iloc[tr], pts.iloc[te], full)
            g, _ = cv.covariate_matrix_apply(pts.iloc[tr], full)
            obs = cv.fold_predictions(df, pat[tr], pat[te], a, b, [10])[SCORE].to_numpy()
            if arm == "original95":
                np.testing.assert_allclose(obs, ref, atol=1e-5, rtol=1e-5)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, x=x, t=t, maker=np.eye(len(tr)) - g @ np.linalg.pinv(g), obs=obs)
            tmp.replace(path)
            if fold==5 and (rep+1)%5==0:
                print(arm, "representations", rep+1, "/", NREP, flush=True)
    summary, oof, null = [], pts[["subject_id"]].copy(), {}
    internal = OUT / "internal_subject_level"
    internal.mkdir(exist_ok=True)
    coverage = np.zeros((NREP, len(pts)), int)
    for rep, fold, tr, te, ref in keys:
        coverage[rep, te] += 1
    assert (coverage==1).all()
    for arm in ARMS:
        rr = np.zeros((NPERM+1, len(pat)))
        repeats = np.zeros((NREP, len(pat)))
        maxerr, maxref = 0., 0.
        for rep, fold, tr, te, ref in keys:
            with np.load(cache / f"{arm}_r{rep+1:02d}_f{fold}.npz") as data:
                x, t, maker, obs = (data[k] for k in ("x", "t", "maker", "obs"))
            repeats[rep, te] = obs
            if arm == "original95":
                maxref = max(maxref, np.abs(obs-ref).max())
            for i in range(0, len(Y), 500):
                j = min(i+500, len(Y))
                ys = maker @ Y[i:j, tr, :]
                ys -= ys.mean(1, keepdims=True)
                ys /= ys.std(1, keepdims=True, ddof=1)
                pred = batch_pls(x, t, ys)
                if i == 0:
                    mod = PLSCanonical(n_components=1, scale=False, max_iter=1000, tol=1e-6).fit(x, ys[1])
                    chk = mod.transform(t)[:, 0]*np.sign(mod.y_weights_[1, 0])
                    maxerr = max(maxerr, np.abs(pred[0]-obs).max(), np.abs(pred[1]-chk).max())
                rr[i:j, te] += pred
        assert maxerr < 1e-7
        rr /= NREP
        np.testing.assert_allclose(rr[0], repeats.mean(0), atol=1e-8)
        rvals = rrows(rr @ R.T, zys)
        assert np.isfinite(rvals).all()
        r = rvals[0]
        dfr = len(pts)-np.linalg.matrix_rank(design)-1
        stat = r*np.sqrt(dfr/(1-r*r))
        pperm = (1+(np.abs(rvals[1:])>=abs(r)).sum())/(1+NPERM)
        if arm=="original95":
            np.testing.assert_allclose(rr[0], reference_avg, atol=1e-6)
            assert abs(r-frozen_r) < 1e-7
        summary.append(dict(model=arm, patients=len(pts), reference_controls=95 if arm=="original95" else 57,
                            edge_nuisance=" + ".join(full if arm=="education57" else base),
                            partial_r=r, df=dfr, analytic_t=stat, analytic_p=2*stats.t.sf(abs(stat), dfr),
                            permutation_p_two_sided=pperm, n_permutations=NPERM,
                            max_reference_score_error=maxref if arm=="original95" else None,
                            max_batch_pls_error=maxerr))
        oof[arm] = repeats.mean(0)
        null[arm] = rvals[1:]
        print("RESULT", arm, r, pperm, flush=True)
    result = pd.DataFrame(summary)
    primary = oof.original95.to_numpy() @ R.T
    result["partial_score_alignment_with_original95"] = [rrows(oof[a].to_numpy() @ R.T,primary) for a in ARMS]
    result.to_csv(OUT / "education_sensitivity_results.csv", index=False)
    oof.to_csv(internal / "oof_mean_scores.csv", index=False)
    pd.DataFrame(null).to_csv(OUT / "permutation_null.csv", index=False)
    q = dict(source_hashes=hashes, versions=versions, repeats=NREP, folds=NFOLD, cv_seed=CV_SEED,
             permutation_seed=PERM_SEED, permutations=NPERM, patients=90, controls=95, controls_with_education=57,
             controls_missing_education=38, source_education_matches_table1=True, folds_match_frozen=True,
             all_patients_once_per_repeat=True, passed=True, seconds=time.monotonic()-start,
             matched_r_difference=float(result.partial_r.iloc[2]-result.partial_r.iloc[1]))
    (OUT/"audit.json").write_text(json.dumps(q, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
