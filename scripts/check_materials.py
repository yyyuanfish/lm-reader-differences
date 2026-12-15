"""Post hoc material robustness audit. Fit all unique six-versus-six text partitions.

Text dummies are projected out by centering each variable within reader and text.
The resulting normal equations are additive across the 12 texts. Compare against
the slower raw-row least squares implementation on the fixed and 20 drawn splits.
"""
import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-dir',type=Path,default=root/'data')
p.add_argument('--analysis-dir',type=Path,default=root/'analysis_outputs/expanded')
p.add_argument('--output-dir',type=Path,default=root/'results/expanded')
args=p.parse_args()
out=args.output_dir
s=pd.read_csv(args.analysis_dir/'reader_slopes.csv')
info=json.loads((args.analysis_dir/'pilot_summary.json').read_text())
features=['length','freq','wordnum','GPT2','XGLM']
d=pd.read_csv(args.data_dir/'Mecol2_ready.csv',usecols=['uniform_id','lang','trialnum','wordnum','unique_id','dur','firstrun.dur','firstfix.dur','length','freq','GPT2_res','XGLM_res'])
w=pd.read_csv(args.data_dir/'surprisal_mecol2.csv')
d=d[~d.lang.isin(['en','en_uk'])].merge(w[['unique_id','GPT2','XGLM']],on='unique_id',validate='many_to_one')
d=d.dropna(subset=features+['GPT2_res','XGLM_res','dur'])
d=d[(d.dur>0)&(d.dur<2000)&(d['firstfix.dur']>80)&(d['firstfix.dur']<800)&(d['firstrun.dur']<1000)&(d.wordnum>1)&(~d.unique_id.isin(['A69','K15']))].copy()
assert d.groupby('unique_id').trialnum.nunique().max()==1 and d.groupby('uniform_id').lang.nunique().max()==1
coverage=d.groupby(['uniform_id',d.trialnum%2]).trialnum.agg(['size','nunique']).unstack()
candidate=coverage[(coverage['size'].min(axis=1)>=180)&(coverage['nunique'].min(axis=1)>=3)]
complete=candidate.dropna()
assert len(candidate)==873 and set(complete.index)==set(s.uniform_id) and len(s)==871
old_ids=np.random.default_rng(20261215).choice(np.sort(candidate.index),size=120,replace=False)
assert set(old_ids).issubset(set(s.uniform_id))
orig=pd.read_csv(root/'results/reader_slopes.csv').drop(columns='reader')
assert np.allclose(s[s.uniform_id.isin(old_ids)][orig.columns],orig,atol=1e-10,rtol=0)
d=d[d.uniform_id.isin(s.uniform_id)].copy()
assert len(d)==796603
for c in features:
    m,sd=info['scales'][c]
    d[c]=(d[c]-m)/sd
d['M']=(d.GPT2+d.XGLM)/2
d['D']=(d.GPT2-d.XGLM)/2
d['y']=np.log(d.dur)
names=features+['M','D','y']
keys=['uniform_id','trialnum']
v=d[names]-d.groupby(keys)[names].transform('mean')
g=d.groupby(keys).indices
idx={k:i for i,k in enumerate(s.uniform_id)}
moments=np.zeros((12,len(s),len(names),len(names)))
counts=np.zeros((12,len(s)),int)
arr=v.to_numpy()
for (r,t),ix in g.items():
    u=arr[ix]
    moments[t-1,idx[r]]=u.T@u
    counts[t-1,idx[r]]=len(ix)
def fitset(a):
    x=moments[a].sum(axis=0)
    res=[]
    for extra in [[3],[4],[5],[5,6]]:
        cols=[0,1,2]+extra
        lhs=x[:,cols][:,:,cols]
        rhs=x[:,cols,-1:]
        ok=(counts[a].sum(axis=0)>=100)&((counts[a]>0).sum(axis=0)>=2)
        res.append(np.linalg.solve(lhs[ok],rhs[ok])[:,-len(extra):,0])
    b=np.full((len(s),5),np.nan)
    b[ok]=np.column_stack(res)
    return b
labels=['GPT2','XGLM','Average','JointMean','Contrast']
def corrs(x,y):
    x=x-x.mean(0)
    y=y-y.mean(0)
    return (x*y).sum(0)/np.sqrt((x*x).sum(0)*(y*y).sum(0))
def unique_half(a):
    return tuple(sorted(a if 1 in a else set(range(1,13))-set(a)))
a0=unique_half(info['text_A'])
splits=[(1,)+q for q in combinations(range(2,13),5)]
rows=[]
low=np.sort(counts,axis=0)[:6]
common=(low.sum(0)>=100)&((low>0).sum(0)>=2)
for a in splits:
    mask=np.isin(np.arange(1,13),a)
    u,v=fitset(mask),fitset(~mask)
    both=np.isfinite(u[:,0]+v[:,0])
    assert np.all(both[common])
    rr=corrs(u[both],v[both])
    fixed=corrs(u[common],v[common])
    if a==a0:
        for h,z in [('A',u),('B',v)]:
            assert np.allclose(z,s[[k+'_'+h for k in labels]],rtol=0,atol=1e-10)
    rows.append(dict(text_A=','.join(map(str,a)),n=int(both.sum()),**dict(zip(labels,rr)),common_n=int(common.sum()),common_D=fixed[-1],delta_average_gpt2=rr[2]-rr[0]))
t=pd.DataFrame(rows)
rnd=pd.read_csv(out/'text_split_sensitivity.csv')
for row in rnd.itertuples():
    ids=unique_half(list(map(int,row.text_A.split(','))))
    rec=rows[splits.index(ids)]
    assert rec['n']==row.n_readers and max(abs(rec[k]-getattr(row,k)) for k in labels)<1e-10
t.to_csv(out/'all_partitions.csv',index=False)
# A descriptive contrast with the new readers only, conditional on the same materials.
rng=np.random.default_rng(20261220)
a=s.loc[~s.uniform_id.isin(old_ids),['Contrast_A','Contrast_B']].to_numpy()
resamp=a[rng.integers(len(a),size=(2000,len(a)))]
boot=corrs(resamp[:,:,0].T,resamp[:,:,1].T)
# Vary reader count with fixed trial counts, using the empirical 871-reader distribution.
z=s[['Contrast_A','Contrast_B']].to_numpy()
widths=[]
for n in [120,200,300,871]:
    q=z[rng.integers(len(z),size=(5000,n))]
    r=corrs(q[:,:,0].T,q[:,:,1].T)
    widths.append([n,*np.quantile(r,[.025,.5,.975])])
pd.DataFrame(widths,columns=['n','p025','median','p975']).to_csv(out/'resampling_precision.csv',index=False)
def stats(x):return dict(zip(['min','median','max'],np.quantile(x,[0,.5,1]).tolist()))
report={'analysis':'Exploratory after the expanded run, all 462 unordered balanced partitions of the same 12 texts.',
 'primary_reproduced':True,'random_draws_reproduced':len(rnd),'distinct_draws':len({unique_half(list(map(int,a.split(',')))) for a in rnd.text_A}),
 'n_partitions':len(t),'n_range':stats(t.n),'D':stats(t.Contrast),'common_n':int(common.sum()),'common_D':stats(t.common_D),
 'avg_lower_than_GPT2':int((t.delta_average_gpt2<0).sum()),'avg_higher_than_XGLM':int((t.Average>t.XGLM).sum()),'delta_average_gpt2':stats(t.delta_average_gpt2),
 'additional_readers':{'n':len(a),'r':float(np.corrcoef(a.T)[0,1]),'reader_percentiles':np.quantile(boot,[.025,.975]).tolist()},
 'cross_model_cross_text':{k:float(s[k[:k.index('/')]].corr(s[k[k.index('/')+1:]])) for k in ['GPT2_A/XGLM_B','XGLM_A/GPT2_B']},
 'observed_D_variance_A':float(s.Contrast_A.var()),'observed_D_variance_B':float(s.Contrast_B.var()),'observed_D_covariance':float(s.Contrast_A.cov(s.Contrast_B))}
(out/'material_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
print(widths)
