"""Numerical audit, single-token sensitivity, and derived summaries for the four studies."""
from shared import *
import json
from pathlib import Path
tests=0
def eq(x,y,tol=3e-9):
    global tests
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)
    tests+=1
sl=pd.read_csv(out/'stability.csv')
mat=pd.read_csv(out/'splits.csv')
assert len(mat)==mat.text_A.nunique()==462
stimlen=int(len(stim))
stability=[]
for subset in ['','common_']:
    order=mat[subset+'gpt_surprisal']-mat[subset+'gpt_entropy']
    stability.append(dict(analysis='gpt',subset='common' if subset else 'varying',n_first_higher=(order>0).sum(),median_difference=order.median()))
    for k in pairs:
        difference=mat[subset+k+'_M']-mat[subset+k+'_D']
        stability.append(dict(analysis=k,subset='common' if subset else 'varying',n_first_higher=(difference>0).sum(),median_difference=difference.median()))
save(stability,'split_order')
# Verify the moment-based OLS with explicit subject-by-subject dummy regressions for a small private fixture.
f=np.load(cache/'fixture.npz')
a=np.load(cache/'pred_fixture.npz')
for fold,train,test in [('A_to_B',A,B),('B_to_A',B,A)]:
    q=C[train].sum(0)
    for group,feats in dict(pairs,gpt=('GPT2','gpt_nae')).items():
        blend=group in pairs
        U=variables(base+list(feats),blend=blend)
        z=trans(q,U[1:,1:])
        slopes=solve(z)
        trained=variables(base+list(feats),train,blend=blend)
        raw=trans(S[train].sum(0),trained)
        yz=center(raw).sum(0)
        beta=solve(yz)
        for i in range(4):
            x=f['X'][f['r']==i]
            texts=f['t'][f['r']==i]
            tr=np.isin(texts,train)
            xx=x[tr]@U
            J=np.column_stack([xx[:,:-1],np.eye(12)[texts[tr]][:,train[1:]]])
            fitted=np.linalg.lstsq(J,xx[:,-1],rcond=None)[0]
            eq(fitted[1:6],slopes[i])
            xx=x[tr]@trained
            intercept=(xx[:,-1]-xx[:,1:-1]@beta).mean()
            fit=np.r_[intercept,beta,-1]
            eq(trained@fit,a[group+'__'+fold+'__both'][i])
            # All person-level changes retain the correct training-only mean.
            for name in a.files:
                if name.startswith(group+'__'+fold+'__'):
                    coef=a[name][i]
                    eq((x[tr]@coef).mean(),0.)
                    for t in test:
                        eq(np.sum((x[texts==t]@coef)**2),coef@S[t,i]@coef)
            # Independently refit a personal slope using the row-level training residual.
            which='personal_M' if blend else 'personal_S'
            choices=pd.read_csv(out/'training_choices.csv')
            shrink=choices[(choices.analysis==group)&(choices.fold==fold)&(choices.choice==which+'_adaptation')].value.iloc[0]
            u=xx[:,-3];u0=u-u.mean()
            adj=-(u0@(xx@fit))/(u0@u0)
            fit[-3]+=adj*shrink
            fit[0]-=u.mean()*adj*shrink
            eq(trained@fit,a[group+'__'+fold+'__'+which][i])
for suf in ['','_lopo']:
    d=pd.read_csv(out/('text_losses'+suf+'.csv'))
    v=pd.read_csv(out/('prediction'+suf+'.csv'))
    for row in v.itertuples():
        f1=d[(d.analysis==row.analysis)&(d.method==row.method)]
        assert len(f1)==f1.text.nunique()==12
        assert row.n==int(f1.n.sum())==int(S[:,:,0,0].sum())
        r=np.sqrt(f1.sse.sum()/row.n)
        r0=np.sqrt(f1.ref_sse.sum()/row.n)
        eq(row.rmse,r)
        eq(row.ref_rmse,r0)
        eq(row.rmse_gain,r0-r)
        assert row.lo<=row.hi
# Single-token-only sensitivity, same readers even if restricting positions reduces coverage.
single=np.load(cache/'single.npy')
assert (single[:,:,0,0]<=S[:,:,0,0]).all()
rec=[]
for feat in ['gpt_nae','top_sum']:
    tv=variables(base+['GPT2',feat])[1:,1:]
    u,v=[solve(trans(center(single)[ix].sum(0),tv)) for ix in [A,B]]
    bS=bootcor(u[:,-2],v[:,-2]);bH=bootcor(u[:,-1],v[:,-1])
    lo,hi=percentile(bS-bH)
    rec.append(dict(feature=feat,n=n,n_rows=int(single[:,:,0,0].sum()),min_n_per_half=int(min(single[ix,:,0,0].sum(0).min() for ix in [A,B])),
        r_surprisal=cor(u[:,-2],v[:,-2]),r_entropy=cor(u[:,-1],v[:,-1]),diff_lo=lo,diff_hi=hi))
print(save(rec,'single_token'))
report=dict(all_passed=True,checks=tests,readers=n,words=stimlen,n_obs=int(S[:,:,0,0].sum()),bootstrap_draws=len(W),
    partitions=len(mat),reader_fixtures_tested=4,chart_data='Use stability.csv, prediction.csv and reader_alignment.csv')
(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
