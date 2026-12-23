r"""Rebuild Supplementary Table 2b with Figure 1b's original fold_predictions.

Run with Python in the dedicated analysis environment.
Only the contrast weight changes. The fixed-score permutations are descriptive:
they do not account for the supervised construction or selection of the score.
"""
import hashlib
import json
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.model_selection import KFold

ROOT = _private_root()
D = ROOT / "derivatives"
OUT = D / "psychoradiology_R1_tableS2b_original_PLS_2026_12_16"
CV_FILE = D / "contrastive_fc_pls_cv/schaefer200/default_gsr/low_motion/cv_oof_predictions.csv"
FIGURE = D / "contrastive_fc_estimator_sensitivity/subject_estimator_brain_scores_long.csv"
AUDIT = _SCRIPTS / "run_contrastive_fc_estimator_sensitivity.py"
PREV = D / "psychoradiology_R1_tableS2_fixed_score_2026_12_16/TableS2_fixed_score_10000.csv"
ALPHAS = [0, 0.1, 0.5, 1, 2, 5]
N_CPC, K, REPEATS, POOL = 10, 5, 20, 100
SEED, NPERM = 20260504, 10000
SCORE = "predicted_lv1_brain_score_sds_aligned"
COV = ["age", "female", "Education_years", "mean_fd"]
sys.path.insert(0, str(_SCRIPTS))
import run_cv_affect_validation as cv


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pooled(df, edges, hc, train, test, state):
    # The FC residualization and PCA in cv.fit_cpca_project are alpha-independent.
    rows = np.concatenate([hc, train])
    tr = df.loc[rows].reset_index(drop=True)
    te = df.loc[test].reset_index(drop=True)
    x, z = cv.residualize_train_apply(
        np.asarray(edges[tr.edge_row.to_numpy(int)], dtype=np.float64),
        np.asarray(edges[te.edge_row.to_numpy(int)], dtype=np.float64),
        tr, te, cv.CPCA_COVARIATES)
    pca = cv.PCA(n_components=POOL, svd_solver="randomized", random_state=state)
    fitted = pca.fit_transform(x)
    held = pca.transform(z)
    t = fitted[tr.group.eq("INSOMNIA").to_numpy()]
    b = fitted[tr.group.eq("HC").to_numpy()]
    def covariance(scores):
        centered = scores - scores.mean(axis=0, keepdims=True)
        return centered.T @ centered / (len(scores) - 1)
    return t, held, covariance(t), covariance(b)


def project(train, test, ct, cb, alpha):
    vals, vecs = np.linalg.eigh(ct - alpha * cb)
    vecs = vecs[:, np.argsort(vals)[::-1]]
    if vecs[0, 0] < 0:
        vecs[:, 0] *= -1
    return train @ vecs, test @ vecs


def residuals(patients, scores):
    X = np.column_stack([np.ones(len(patients)), patients[COV].to_numpy(float)])
    require(np.linalg.matrix_rank(X) == 5, "Design rank changed")
    xy = np.column_stack([scores, patients.SDS.to_numpy(float)])
    return xy - X @ np.linalg.lstsq(X, xy, rcond=None)[0]


def fixed_test(patients, scores, indices):
    # Original Fig. 1b scalar procedure, including subject order and +1 correction.
    a, b = residuals(patients, scores).T
    r = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(SEED)
    null = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(NPERM)])
    count = int(np.count_nonzero(np.abs(null) >= abs(r)))
    # Verify each draw via the same common permutation indices and dot products.
    u, v = a - a.mean(), b - b.mean()
    direct = (v[indices] @ u) / (np.linalg.norm(u) * np.linalg.norm(v))
    np.testing.assert_allclose(direct, null, rtol=0, atol=1e-12)
    require(count == int(np.sum(abs(direct) >= abs(r))), "Exceedance count mismatch")
    return r, count, (count + 1) / (NPERM + 1), null


def run():
    start = time.monotonic()
    paths = cv.dataset_paths(ROOT, "schaefer200", "default_gsr")
    inputs = [paths.edges_path, paths.metadata_path, paths.table_path, CV_FILE, FIGURE, AUDIT,
              Path(cv.__file__), Path(__file__).resolve(), PREV]
    hashes = {str(x): sha(x) for x in inputs}
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__)
    tag = hashlib.sha256(json.dumps([hashes, versions], sort_keys=True).encode()).hexdigest()[:16]
    internal = OUT / "internal" / tag
    internal.mkdir(parents=True, exist_ok=True)
    df, edges = cv.load_dataset(ROOT, "schaefer200", "default_gsr")
    hc, pt = cv.eligible_indices(df, "low_motion")
    require(edges.shape == (239, 19900) and (len(hc), len(pt)) == (95, 90), "Unexpected cohort")
    require(not df.duplicated(["group", "subject_id"]).any(), "Duplicate keys")
    require(cv.PLS_COVARIATES == COV and cv.CPCA_COVARIATES == ["age", "female", "mean_fd"],
            "Unexpected covariates")
    require(cv.AFFECT_PHENOTYPES == ["SAS", "SDS", "HAMA"], "Unexpected PLS targets")
    fig = pd.read_csv(FIGURE).query("estimator == 'pearson'").reset_index(drop=True)
    patients = df.loc[pt].reset_index(drop=True)
    require(fig.subject_id.tolist() == patients.subject_id.tolist() and fig.subject_id.is_unique
            and fig.group.eq("INSOMNIA").all(), "Figure 1b order mismatch")
    np.testing.assert_allclose(fig[COV+["SDS"]], patients[COV+["SDS"]], atol=1e-12, rtol=0)
    frozen = pd.read_csv(CV_FILE).query("n_cpcs == @N_CPC").copy()
    require(len(frozen) == 1800 and not frozen.duplicated(["subject_id", "repeat"]).any(), "OOF reference")
    saved = frozen.set_index(["repeat", "fold", "subject_id"])[SCORE]
    idx_primary = ALPHAS.index(1)
    # Run alpha=1 first in every fold and stop immediately on any reference mismatch.
    sequence = [idx_primary] + [j for j in range(len(ALPHAS)) if j != idx_primary]
    oof = np.full((len(ALPHAS), REPEATS, len(pt)), np.nan)
    fold_id = np.zeros((REPEATS, len(pt)), dtype=int)
    maxerr = 0.
    for rep in range(REPEATS):
        path = internal / f"repeat_{rep+1:02d}.npz"
        cached = path.is_file()
        if cached:
            with np.load(path, allow_pickle=False) as ar:
                oof[:, rep] = ar["scores"]
        cvsplit = KFold(K, shuffle=True, random_state=SEED+rep)
        for fold,(tr,te) in enumerate(cvsplit.split(pt),1):
            require(len(tr)==72 and len(te)==18 and not np.intersect1d(tr,te).size
                    and not fold_id[rep,te].any(), "Fold overlap")
            fold_id[rep,te] = fold
            ids = patients.subject_id.iloc[te].tolist()
            ref = saved.loc[[(rep+1,fold,s) for s in ids]].to_numpy()
            if not cached:
                state = SEED + 1000*rep + fold
                raw = pooled(df, edges, hc, pt[tr], pt[te], state)
                for j in sequence:
                    xx, tt = project(*raw, ALPHAS[j])
                    if rep == 0 and fold == 1 and j == idx_primary:
                        ctrl = cv.fit_cpca_project(df, edges, hc, pt[tr], pt[te], POOL, state)
                        for new, orig in zip([xx, tt], ctrl):
                            np.testing.assert_allclose(new, orig, atol=1e-8, rtol=1e-10)
                    pred = cv.fold_predictions(df, pt[tr], pt[te], xx, tt, [N_CPC])
                    require(pred.subject_id.tolist()==ids, "Test order mismatch")
                    oof[j,rep,te] = pred[SCORE].to_numpy()
                    if j == idx_primary:
                        np.testing.assert_allclose(oof[j,rep,te],ref,atol=1e-8,rtol=0)
            err = float(np.max(abs(oof[idx_primary,rep,te]-ref)))
            require(err < 1e-8, "Failed alpha=1 OOF control")
            maxerr = max(maxerr, err)
        require(np.isfinite(oof[:,rep]).all() and (fold_id[rep]>0).all(), "Incomplete repeat")
        if not cached:
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp,scores=oof[:,rep])
            tmp.replace(path)
        if rep==0 or (rep+1)%5==0:
            print(f"OOF {rep+1}/20; maximum alpha=1 difference: {maxerr:.3g}",flush=True)

    indices = np.array([np.arange(len(pt))]*NPERM)
    rng = np.random.default_rng(SEED)
    for ids in indices:
        rng.shuffle(ids)
    prev = pd.read_csv(PREV)
    a = prev.loc[prev.panel.eq("2a") & prev.n_cpcs.eq(10)].iloc[0]
    b = prev.loc[prev.panel.eq("2b")].set_index("alpha")
    rows, nulls = [], {}
    for j,alpha in enumerate(ALPHAS):
        score = oof[j].mean(axis=0)
        if alpha==1:
            np.testing.assert_allclose(score,fig.brain_score,atol=1e-8,rtol=0)
        r, count, pval, null = fixed_test(fig,score,indices)
        if alpha==1:
            require(abs(r-a.partial_r)<1e-10 and count==458 and
                    abs(pval-a.fixed_score_p_two_sided)<1e-12, "Figure 1b control")
        row = dict(n_cpcs=N_CPC, alpha=alpha, n=len(pt), partial_r=r,
                   exceedances=count, permutations=NPERM, fixed_score_permutation_p=pval)
        rows.append(row)
        nulls[f"alpha_{alpha}"]=null
    result = pd.DataFrame(rows)
    compare = result.copy()
    compare["previous_svd_r"] = result.alpha.map(b.partial_r)
    compare["previous_svd_fixed_p"] = result.alpha.map(b.fixed_score_p_two_sided)
    compare["change_fixed_p"] = result.fixed_score_permutation_p - compare.previous_svd_fixed_p
    require(compare.notna().all().all(),"Incomplete prior comparison")
    checks=dict(status="PASS", source_hashes=hashes, versions=versions,
                n_hc=95,n_patients=90, n_cpcs=N_CPC, n_pooled=POOL, alpha_values=ALPHAS,
                repeats=REPEATS, folds=K, oof_per_setting=REPEATS*len(pt),
                cv_seed=SEED, permutation_seed=SEED, permutation_count=NPERM,
                cpca_covariates=cv.CPCA_COVARIATES, pls_and_partial_covariates=COV,
                model="run_cv_affect_validation.fold_predictions, PLSCanonical, 1 component; train-fold SDS orientation",
                procedure="Common SDS residual shuffles, fixed OOF score, two-sided absolute r, plus-one correction. No adjustment across alpha.",
                caveat="Exploratory only: does not account for outcome-informed score construction or model selection.",
                same_subject_order_as_figure1b=True, fold_check="100 folds matched frozen test IDs",
                alpha1_max_per_fold_abs_error=maxerr, alpha1_max_score_error=float(np.max(abs(oof[idx_primary].mean(0)-fig.brain_score))),
                matches_table2a_and_fig1b=True, scalar_and_matrix_permutations_match=True,
                internal_tag=tag, elapsed_seconds=round(time.monotonic()-start,2))
    np.savez_compressed(internal/"permutation_nulls.npz", **nulls)
    np.savez_compressed(internal/"fold_scores.npz",scores=oof,alpha=np.array(ALPHAS),
                        fold=fold_id,patient_ids=fig.subject_id.to_numpy(dtype=str))
    for filename,frame in [("TableS2b_original_PLS_fixed_10000.csv",result),
                           ("TableS2b_PLS_vs_previous_SVD.csv",compare)]:
        path = OUT / filename
        buf = frame.to_csv(index=False,lineterminator="\n").encode("utf-8-sig")
        if path.exists():
            require(path.read_bytes()==buf, f"Conflicting results in {path}; use a new output directory")
        else:
            path.write_bytes(buf)
    (OUT/"TableS2b_QA.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(compare.to_string(index=False))
    print("PASS", checks["elapsed_seconds"], "s")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
