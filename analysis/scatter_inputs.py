"""Prepare restricted F1b and F3h residuals in a PRIVATE workspace only."""
import numpy as np
import pandas as pd
from study_paths import private_root

COV = ['age', 'female', 'Education_years', 'mean_fd']

def prepare(d):
    scores = pd.read_csv(d/'contrastive_fc_pls_cv'/'ensemble_scores_schaefer200_default_gsr_low_motion_cpc10.csv')
    gradients = pd.read_csv(d/'cortical_gradient_contrastive_extension'/'subject_cortical_gradient_metrics.csv')
    key = ['group', 'subject_id']
    score = 'predicted_lv1_brain_score_sds_aligned'
    merged = scores.merge(gradients.loc[gradients.window=='full',key+['G1_deviation']],
                          on=key, how='left', validate='one_to_one')
    if len(merged)!=90 or not merged.group.eq('INSOMNIA').all():
        raise ValueError('Expected the 90 primary patients')
    x = np.column_stack([np.ones(len(merged)), merged[COV].to_numpy(float)])
    y = merged[[score, 'SDS', 'G1_deviation']].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Missing covariate, G1 or outcome')
    residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if not np.allclose(np.corrcoef(residuals.T)[0,1:], [.213695400483403, -.3323940365492345], atol=1e-8, rtol=0):
        raise ValueError('The input scores do not reproduce the frozen cohort')
    primary = pd.DataFrame(residuals[:,:2], columns=['x_resid','y_resid'])
    cortical = merged[['subject_id', *COV]].copy()
    cortical['brain_score_residual'] = residuals[:,0]
    cortical['G1_deviation_residual'] = residuals[:,2]
    return primary, cortical

if __name__ == '__main__':
    derivatives = private_root()/'derivatives'
    first, third = prepare(derivatives)
    out = derivatives/'restricted_scatter_inputs'
    out.mkdir(exist_ok=False)
    first.to_csv(out/'F1b.csv',index=False)
    third.to_csv(out/'F3h.csv',index=False)
    print('Restricted outputs created. Do not distribute this folder.')
