"""Additional exploratory checks specified in plan/experiment-protocol.md.

Run run_pilot.py --sample-size 0 --require-complete-coverage first. No LM inference and no outcome-driven
sample-size search. Public output contains aggregate data and anonymous points.
"""
from pathlib import Path
import argparse, json, time, platform
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--data-dir',type=Path,default=ROOT/'data')
ap.add_argument('--analysis-dir',type=Path,default=ROOT/'analysis_outputs/expanded')
ap.add_argument('--output-dir',type=Path,default=ROOT/'results/expanded')
a=ap.parse_args(); out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
start=time.monotonic()
summary=json.loads((a.analysis_dir/'pilot_summary.json').read_text())
for name in ['pilot_correlations.csv','paired_reliability_differences.csv','text_split_sensitivity.csv','heldout_prediction.csv']:
    (out/name).write_bytes((a.analysis_dir/name).read_bytes())
(out/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
old=pd.read_csv(ROOT/'results/pilot_correlations.csv').assign(cohort='Original 120')
new=pd.read_csv(out/'pilot_correlations.csv').assign(cohort='All eligible 871')
pd.concat([old,new],ignore_index=True).to_csv(out/'stability_comparison.csv',index=False)
s=pd.read_csv(a.analysis_dir/'reader_slopes.csv')
assert len(s)==s.uniform_id.nunique()==summary['counts']['eligible_readers']==871
assert summary['counts']['coverage_candidates_before_both_halves_audit']==873
assert summary['text_A']==[1,3,5,7,9,11] and summary['text_B']==[2,4,6,8,10,12]
assert s[['Contrast_A','Contrast_B']].notna().all().all()
s[['Contrast_A','Contrast_B']].rename(columns={'Contrast_A':'D_set_A','Contrast_B':'D_set_B'}).to_csv(out/'contrast_coordinates.csv',index=False,float_format='%.12f')

cols=['uniform_id','lang','trialnum','wordnum','unique_id','dur','firstrun.dur','firstfix.dur','length','freq','GPT2_res','XGLM_res']
d=pd.read_csv(a.data_dir/'Mecol2_ready.csv',usecols=cols)
w=pd.read_csv(a.data_dir/'surprisal_mecol2.csv')
d=d[d.uniform_id.isin(s.uniform_id)].merge(w[['unique_id','GPT2','XGLM']],on='unique_id',validate='many_to_one')
d=d.dropna(subset=['dur','length','freq','GPT2','XGLM','GPT2_res','XGLM_res'])
d=d[(d.dur>0)&(d.dur<2000)&(d['firstfix.dur']>80)&(d['firstfix.dur']<800)&(d['firstrun.dur']<1000)&(d.wordnum>1)&(~d.unique_id.isin(['A69','K15']))].copy()
assert len(d)==summary['counts']['pilot_rows']==796603
assert d.groupby('uniform_id').lang.nunique().eq(1).all() and d.lang.nunique()==24
coverage=d.groupby(['uniform_id',d.trialnum%2]).trialnum.agg(['size','nunique'])
assert len(coverage)==871*2 and coverage['size'].min()>=180 and coverage['nunique'].min()>=3
d['y']=np.log(d.dur)
pred_rows=[]
features=['length','freq','wordnum','GPT2','XGLM']
for direction,traintexts in [('A_to_B',[1,3,5,7,9,11]),('B_to_A',[2,4,6,8,10,12])]:
    train=d[d.trialnum.isin(traintexts)].copy(); test=d[~d.trialnum.isin(traintexts)].copy()
    stim=train.drop_duplicates('unique_id');mu=stim[features].mean();sd=stim[features].std(ddof=0)
    for q in [train,test]:
        q[features]=(q[features]-mu)/sd
        q['M']=(q.GPT2+q.XGLM)/2;q['D']=(q.GPT2-q.XGLM)/2
    models={'Controls':[], 'GPT2':['GPT2'],'XGLM':['XGLM'],'Average':['M'],'Joint':['M','D']}
    for label,extra in models.items():
        names=['length','freq','wordnum']+extra
        means=train.groupby('uniform_id')[names+['y']].mean()
        x=train[names].to_numpy()-means.loc[train.uniform_id,names].to_numpy()
        y=train.y.to_numpy()-means.loc[train.uniform_id,'y'].to_numpy()
        beta=np.linalg.lstsq(x,y,rcond=None)[0]
        intercept=means.y-means[names].to_numpy()@beta
        residual=y-x@beta
        sigma2=float(residual@residual/len(residual))
        errors=test.y.to_numpy()-intercept.loc[test.uniform_id].to_numpy()-test[names].to_numpy()@beta
        lp=-.5*(np.log(2*np.pi*sigma2)+errors**2/sigma2)
        pred_rows.append({'direction':direction,'predictor':label,'n':len(test),'sse':float(errors@errors),'sum_log_density':float(lp.sum()),'train_sigma_log_ms':float(np.sqrt(sigma2))})
pd.DataFrame(pred_rows).to_csv(out/'population_prediction_folds.csv',index=False)
agg=pd.DataFrame(pred_rows).groupby('predictor')[['n','sse','sum_log_density']].sum()
agg['rmse_log_ms']=np.sqrt(agg.sse/agg.n)
agg['mean_log_density']=agg.sum_log_density/agg.n
agg['delta_mean_log_density_vs_controls']=agg.mean_log_density-agg.loc['Controls','mean_log_density']
agg.reset_index().to_csv(out/'population_prediction.csv',index=False)

site=d.groupby('uniform_id').lang.first()
s['site']=site.loc[s.uniform_id].to_numpy()
cent=s[['Contrast_A','Contrast_B']]-s.groupby('site')[['Contrast_A','Contrast_B']].transform('mean')
def corr(x):return float(np.corrcoef(x[:,0],x[:,1])[0,1])
groups=[np.flatnonzero(s.site.to_numpy()==v) for v in sorted(s.site.unique())]
rng=np.random.default_rng(20261219)
draws=[]
for _ in range(2000):draws.append(np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]))
rows=[]
for label,x in [('Pooled D',s[['Contrast_A','Contrast_B']].to_numpy()),('Site-centered D',cent.to_numpy())]:
    vals=[corr(x[ix]) for ix in draws];lo,hi=np.quantile(vals,[.025,.975])
    rows.append({'measure':label,'r':corr(x),'site_cluster_ci_low':float(lo),'site_cluster_ci_high':float(hi),'n_readers':len(s),'n_language_site_labels':len(groups)})
pd.DataFrame(rows).to_csv(out/'site_sensitivity.csv',index=False)

old_slopes=pd.read_csv(ROOT/'results/reader_slopes.csv')
shared_cols=[c for c in old_slopes.columns if c.endswith(('_A','_B'))]
old_vectors=old_slopes[shared_cols].to_numpy();new_vectors=s[shared_cols].to_numpy()
subset=all(np.any(np.max(np.abs(new_vectors-v),axis=1)<1e-9) for v in old_vectors)
assert subset, 'Original reader-slope vectors should recur in the expanded cohort'
checks={'passed':True,'cohort_readers':len(s),'cohort_rows':len(d),'original_reader_estimates_reappear_in_expanded':bool(subset),
 'odd_even_split_and_word_filters_unchanged':True,'both_halves_explicitly_required':True,
 'public_coordinates_have_no_reader_ids':True,'public_coordinate_decimal_places':12,
 'population_prediction':'Shared coefficients and train-only reader intercepts/scaling/variance; held-out whole texts for the same readers. Gaussian log density of log duration.',
 'site_sensitivity':'Cluster by 24 language labels. Centering subtracts each label mean per half. Labels need not correspond to independent collection sites.',
 'limitations':['Expanded cohort includes the original 120; not independent replication.','Source outlier masks use all texts.','Intervals do not include sampling of new texts.','OLS slopes contain estimation error.'],
 'runtime_seconds':time.monotonic()-start,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
(out/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(agg[['rmse_log_ms','delta_mean_log_density_vs_controls']].to_string())
print(pd.DataFrame(rows).to_string(index=False))
print(json.dumps(checks))
