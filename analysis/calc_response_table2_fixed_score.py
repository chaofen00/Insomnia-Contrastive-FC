"""Response Table 2: fixed-score permutation check using the Fig. 1b protocol."""
import hashlib
import json
import platform
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS
import numpy as np
import pandas as pd
root=_private_root()
der=root/'derivatives'
edu=der/'psychoradiology_R1_education_2026_11_28'
inputs=dict(scores=edu/'internal_subject_level/oof_mean_scores.csv',
            reference=der/'contrastive_fc_estimator_sensitivity/subject_estimator_brain_scores_long.csv',
            estimates=edu/'education_sensitivity_results.csv',
            refit_null=edu/'permutation_null.csv',
            figure1_code=_SCRIPTS/'run_contrastive_fc_estimator_sensitivity.py',
            education_code=_SCRIPTS/'audit_psychoradiology_r1_fold_education.py')

OUT = der / 'psychoradiology_R1_response_table2_fixed_score_2026_12_16'
COV = ['age', 'female', 'Education_years', 'mean_fd']
B, SEED = 10000, 20260504
MODELS = ['original95', 'matched57', 'education57']


def calculate():
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    fig = pd.read_csv(inputs['reference'])
    fig = fig.loc[fig.estimator.eq('pearson')].reset_index(drop=True)
    oof = pd.read_csv(inputs['scores'])
    ref = pd.read_csv(inputs['estimates']).set_index('model').loc[MODELS]
    old_null = pd.read_csv(inputs['refit_null'])
    if not (len(fig) == len(oof) == 90 and fig.group.eq('INSOMNIA').all()
            and fig.mean_fd.le(0.30).all() and fig.subject_id.notna().all()
            and fig.subject_id.tolist() == oof.subject_id.tolist()):
        raise ValueError('Patient IDs or cohort differ from Figure 1b')
    frame = fig.merge(oof, on='subject_id', how='left', validate='one_to_one', sort=False)
    np.testing.assert_allclose(frame.original95, frame.brain_score, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(ref.reference_controls, [95,57,57])
    np.testing.assert_array_equal(ref.patients, [90,90,90])
    X = np.column_stack((np.ones(len(frame)), frame[COV]))
    if np.linalg.matrix_rank(X) != 5 or not np.isfinite(frame[MODELS + ['SDS']].values).all():
        raise ValueError('Invalid clinical matrix or scores')

    # Independent check: project out covariates by QR; share permutation indices across models.
    Q = np.linalg.qr(X, mode='reduced')[0]
    mat = frame[MODELS + ['SDS']].to_numpy(float)
    z = mat - Q @ (Q.T @ mat)
    z -= z.mean(axis=0)
    z /= np.linalg.norm(z, axis=0)
    rng = np.random.default_rng(SEED)
    indices = np.array([rng.permutation(len(frame)) for _ in range(B)])
    qrnull = z[indices,-1] @ z[:,:3]

    rows = []
    for j,name in enumerate(MODELS):
        # Exact Fig. 1b calculation: reinitialize RNG to use identical SDS draws.
        xy = frame[[name,'SDS']].to_numpy(float)
        e = xy - X @ np.linalg.lstsq(X, xy, rcond=None)[0]
        r = float(np.corrcoef(e.T)[0,1])
        rng = np.random.default_rng(SEED)
        null = np.array([np.corrcoef(e[:,0],rng.permutation(e[:,1]))[0,1] for _ in range(B)])
        hits = int((np.abs(null) >= abs(r)).sum())
        np.testing.assert_allclose(qrnull[:,j], null, rtol=0, atol=1e-12)
        r_qr = z[:,j] @ z[:,-1]
        np.testing.assert_allclose(r, r_qr, rtol=0, atol=1e-12)
        if hits != np.count_nonzero(abs(qrnull[:,j]) >= abs(r_qr)):
            raise ValueError('Permutation exceedance mismatch')
        p = (1 + hits) / (1 + B)
        info = ref.loc[name]
        alignment = z[:,j] @ z[:,0]
        np.testing.assert_allclose([r,alignment], [info.partial_r,info.partial_score_alignment_with_original95],
                                   rtol=0,atol=1e-10)
        # Retain the previously computed refit test as a separate comparator.
        if not (len(old_null)==info.n_permutations==4999 and np.isfinite(old_null[name]).all()):
            raise ValueError('Invalid refit null')
        old_hits = int((np.abs(old_null[name]) >= abs(info.partial_r)).sum())
        refit_p = (1 + old_hits) / (1 + len(old_null))
        np.testing.assert_allclose(refit_p, info.permutation_p_two_sided, atol=1e-12, rtol=0)
        rows.append(dict(model=name, patients=len(frame), controls=int(info.reference_controls),
                         partial_r=r, fixed_exceedances=hits, fixed_permutations=B,
                         fixed_score_p_two_sided=p, refit_permutations=len(old_null),
                         archived_refit_p_two_sided=refit_p, alignment_to_original=alignment))
    if rows[0]['fixed_exceedances'] != 458:
        raise ValueError('Figure 1b benchmark mismatch')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    data = calculate()
    qa = dict(status='PASS', seed=SEED, covariates=COV, permutations_per_model=B,
              method='Hold OOF scores fixed and permute SDS residuals. Two-sided, (1+hits)/10001, unadjusted.',
              scope='Exploratory; not calibrated for supervised training. The 4999-refit tests are archived comparisons.',
              same_90_patients_in_figure_order=True, figure1b_exceedances=458,
              all_30000_null_correlations_match_qr=True, observed_and_archived_refit_checks=True,
              versions=[platform.python_version(), np.__version__, pd.__version__],
              sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [*inputs.values(),Path(__file__).resolve()]})
    OUT.mkdir(exist_ok=True)
    for name,blob in [('Response_Table2_fixed_score_10000.csv',data.to_csv(index=False).encode('utf-8-sig')),
                      ('QA.json',json.dumps(qa,indent=2).encode('utf-8'))]:
        dest = OUT/name
        if not dest.exists():
            dest.write_bytes(blob)
        elif dest.read_bytes() != blob:
            raise FileExistsError(f'Existing result differs: {dest}')
    print(data.to_string(index=False, float_format=lambda x: f'{x:.9f}'))
    print(qa['status'])
