"""Check release integrity and aggregate concordance. No participant records required."""
from pathlib import Path
from hashlib import sha256
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def verify(root):
    tests = []
    def require(flag, label):
        if not flag:
            raise ValueError(label)
        tests.append(label)
    def same(label, a, b, tol=1e-8):
        if not np.allclose(a, b, rtol=0, atol=tol, equal_nan=True):
            raise ValueError(f'{label}: {a} != {b}')
        tests.append(label)
    def stats(name):
        return pd.read_csv(root/'statistics'/(name+'.csv'))
    def table(name):
        return pd.read_csv(root/'tables'/(name+'.csv'))
    checksums = root/'SHA256SUMS.txt'
    if checksums.is_file():
        for line in checksums.read_text('utf-8').splitlines():
            digest, name = line.split('  ',1)
            p = (root/name).resolve()
            require(p.is_relative_to(root) and sha256(p.read_bytes()).hexdigest()==digest, name)
    figs = pd.read_csv(root/'FIGURE_INDEX.csv')
    plots = {p.stem:pd.read_csv(p) for p in (root/'panels').glob('*.csv')}
    require(len(figs)==43 and set(figs.panel[figs.access=='Restricted'])=={'F1b','F3h'}, 'panel scope')
    require(set(plots)==set(figs.panel[figs.access=='Public'])-{'F3b'},'public data match')
    for row in pd.read_csv(root/'DATA_INDEX.csv').itertuples():
        f=root/row.file
        require(f.is_file() and (f.suffix!='.csv' or len(pd.read_csv(f))==row.rows_or_parcels), row.file)
    t=table('table_1')
    same('patients',t.insomnia_n,90)
    same('controls',t.hc_n.iloc[:3],95)
    same('clinical controls',t.loc[~t.variable.isin(['age','female','mean_fd','insomnia_duration']),'hc_n'],57)
    a=table('supplementary_2b')
    b=table('response_2')
    same('sensitivity P',(1+a.exceedances)/(1+a.permutations),a.fixed_score_permutation_p)
    same('education P',(1+b.fixed_exceedances)/(1+b.fixed_permutations),b.fixed_score_p_two_sided)
    e=stats('fc_estimators')
    same('F1b primary P',e.permutation_p.iloc[0],a.loc[a.alpha==1,'fixed_score_permutation_p'])
    same('F1b original P',e.permutation_p.iloc[0],b.fixed_score_p_two_sided.iloc[0])
    same('F1c',plots['F1c'].value,stats('outcome_models').partial_r)
    same('F1d',plots['F1d'].value,stats('representations').partial_r.iloc[[2,0,1,3]])
    corr=plots['F2b'].iloc[:,1:].to_numpy()
    same('F2b',corr,corr.T)
    same('F2b diagonal',corr.diagonal(),1)
    betas=stats('brain_domains')
    mat=plots['F2c'].set_index('row').rename(index={'depressive symptoms':'depression'})
    same('F2c brain',mat.loc[betas.term,'brain_score'],betas.standardized_beta)
    for r in stats('sleep_domains').itertuples():
        same('F2c '+r.term+' '+r.outcome,mat.loc[r.term,r.outcome],r.standardized_beta)
    same('F2d',plots['F2d'].value,betas.standardized_beta)
    same('F2e',plots['F2e'].value,stats('domain_contrasts').estimate)
    same('F2f',plots['F2f'].value,stats('commonality').r2_component)
    net=stats('cortical_networks').set_index('network_pair')
    matrix=plots['F3c'].set_index('network')
    for pair,row in net.iterrows():
        u,v=pair.split('__')
        same('F3c '+pair,matrix.loc[u,v],row.observed_mean_signed_weight)
    for k,field in [('F3d','observed_mean_abs_weight'),('F3e','boot_mean_signed_weight')]:
        same(k,plots[k].value,net.loc[plots[k].label.str.replace('-','__'),field])
    parcels=plots['F3g']
    same('F3f',plots['F3f'].y,parcels.groupby('network').G1.mean().loc[plots['F3f'].label])
    same('F3g',spearmanr(parcels.G1,parcels.loading).statistic,stats('parcel_spin').spearman_r.iloc[0])
    same('F3h',stats('G1_brain_score').query("metric=='G1_deviation'").partial_r,stats('full_vs_half').full_scan_partial_r.iloc[0])
    for k,src,col in [('F4b','atlas_map_agreement','spearman_r'),('F4c','thalamic_GCC','joint_partial_r'),
                      ('F4d','disjoint_coordination','joint_cross_atlas_bidirectional_r'),
                      ('F4e','conditional_hierarchies','thal_given_cortical_joint_r'),
                      ('F5c','cross_half_thalamic','joint_cross_atlas_bidirectional_r'),
                      ('F5d','cross_half_thalamic','joint_cross_atlas_bidirectional_r')]:
        families=plots[k].label.str.replace(' ','_')
        same(k,plots[k].value,stats(src).set_index('family').loc[families,col])
    half=stats('cross_half_cortical').iloc[0]
    same('F5b',plots['F5b'].value,[half.r_first_score_to_last_G1_deviation,half.r_last_score_to_first_G1_deviation,half.joint_bidirectional_r])
    same('S1a',plots['S1a'].value,stats('reliability').iloc[0,4:7].astype(float))
    windows=stats('scan_windows')
    same('S1b',plots['S1b'].correlation_with_full_score,windows.groupby('n_tr').correlation_with_full_score.mean())
    same('S1c',plots['S1c'].value,[windows.correlation_with_full_score.min(),windows.motion_p.min(),round(e.partial_r_sds[0],3)])
    same('S2a',plots['S2a'].value,e.partial_r_sds)
    m=plots['S2b'].iloc[:,1:].to_numpy()
    same('S2b',m,m.T)
    for letter,name in [('a','spatial_null'),('b','spatial_conditional')]:
        p=plots['S3'+letter]
        same('S3'+letter,p.value,stats(name).set_index('network_pair').loc[p.label,'empirical_z'])
    for letter,atlas in [('a','aal3'),('b','morel')]:
        p=plots['S4'+letter]
        same('S4'+letter,p.value,stats(atlas+'_nuclei').set_index('feature').loc['TCFC_'+p.label.str.replace('-','__'),'partial_r'])
    pairs=plots['S4c']
    same('S4c effects',pairs[['x','y','combined_q']],stats('family_convergence')[['partial_r_aal3','partial_r_morel','combined_q']])
    same('S4c map',spearmanr(pairs.x,pairs.y).statistic,stats('family_map').effect_map_spearman_rho.iloc[0])
    same('S4c q',(pairs.combined_q<.05).sum(),9)
    raw=stats('without_GSR')
    same('S5a',plots['S5a'].value,np.arctanh(raw[['partial_r_aal3','partial_r_morel']]).mean(axis=1))
    same('S5b',plots['S5b'].value,stats('consensus_prediction').partial_r)
    same('S5c',plots['S5c'].value,stats('consensus_reliability').icc_2_1)
    d=stats('network_GCC')
    d.index=d.atlas.str.upper()+' '+d.family.str.replace('_',' ')+' '+d.network
    for k,col in [('S6a','network_partial_r_given_gcc_and_global_other'),('S6b','gcc_partial_r_given_network_and_global_other')]:
        same(k,plots[k].value,d.loc[plots[k].label,col])
    for name,p in plots.items():
        if 'lo' in p:
            valid=p.lo.notna()|p.hi.notna()
            require(p.value[valid].between(p.lo[valid],p.hi[valid]).all(),name+' intervals')
    print('PASS:',len(tests),'aggregate, structure and integrity checks. No participant-level inference performed.')

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'Data')
    verify(args.parse_args().data.expanduser().resolve())
