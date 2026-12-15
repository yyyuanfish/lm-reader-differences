"""Cross-passage slope consistency and reader-specific relative fit."""
from itertools import combinations
from shared import A,B,S,C,W,save,base,pairs,trans,variables,cor,bootcor,percentile,n,cache
import numpy as np
import pandas as pd

def half(q,features,kind='pair',controls=base):
    # Project out the identical lexical controls. Each q already removes passage intercepts.
    z=variables(controls+list(features))[1:,1:]
    a=trans(q,z)
    u=a[:,:-3,-3:]
    # Token count is constant in some small alternative halves. Project out the
    # estimable nuisance columns. Require the two focal effects to have full rank.
    block=a[:,:-3,:-3]
    # Most lexical designs are full rank. The rare constant-count cases and
    # collinear subtoken counts need a generalized inverse.
    if len(controls)==3:
        proj=np.linalg.solve(block,u)
    elif controls[-1]=='lag_gpt' or controls==base+['gpt_tokens']:
        estimable=(block[:,3,3]>1e-8)
        proj=np.empty_like(u)
        proj[estimable]=np.linalg.solve(block[estimable],u[estimable])
        proj[~estimable]=np.linalg.pinv(block[~estimable],rcond=1e-10,hermitian=True)@u[~estimable]
    else:
        proj=np.linalg.pinv(block,rcond=1e-10,hermitian=True)@u
    v=a[:,-3:,-3:]-u.transpose(0,2,1)@proj
    assert np.min(v[:,0,0]*v[:,1,1]-v[:,0,1]**2)>1e-8
    xy=v[:,:2,-1]
    xvar=v[:,:2,:2].diagonal(axis1=-2,axis2=-1)
    p=xy**2/(xvar*v[:,2:3,2])
    single=xy/xvar
    beta=np.linalg.solve(v[:,:2,:2],xy[:,:,None])[:,:,0]
    if kind=='pair':
        # bM=b1+b2 and bD=b1-b2 for M=(z1+z2)/2, D=(z1-z2)/2.
        return dict(first=single[:,0],second=single[:,1],M=beta.sum(1),D=beta[:,0]-beta[:,1],
            fit_gap=p[:,0]-p[:,1])
    return dict(surprisal_only=single[:,0],entropy_only=single[:,1],surprisal=beta[:,0],entropy=beta[:,1])
analyses={key:(v,'pair',base) for key,v in pairs.items()}
for suff,extra in [('',[]),('_tokens',['gpt_tokens']),('_tokens_lag',['gpt_tokens','lag_gpt'])]:
    analyses['gpt'+suff]=(('GPT2','gpt_nae'),'entropy',base+extra)
if 'compact' in pairs:
    analyses['compact_tokens']=(pairs['compact'],'pair',base+['qwen25_tokens','smol1_tokens'])
analyses['top_sum']=(('GPT2','top_sum'),'entropy',base)
analyses['top_sum_adjusted']=(('GPT2','top_sum'),'entropy',base+['gpt_tokens','lag_gpt'])
primary=[];diff=[];winners=[]
for name,(features,kind,controls) in analyses.items():
    a,b=[half(C[ix].sum(0),features,kind,controls) for ix in [A,B]]
    rb={};obs={}
    for k in a:
        x,y=a[k],b[k]
        r=obs[k]=cor(x,y)
        draws=rb[k]=bootcor(x,y)
        lo,hi=percentile(draws)
        primary.append(dict(analysis=name,measure=k,n=n,r=r,lo=lo,hi=hi,
            spearman=cor(pd.Series(x).rank().values,pd.Series(y).rank().values),
            mean_A=x.mean(),mean_B=y.mean(),sd_A=x.std(ddof=1),sd_B=y.std(ddof=1)))
        if k=='fit_gap':
            l=x>0;h=y>0
            ra,rb2=l.mean(),h.mean()
            e=ra*rb2+(1-ra)*(1-rb2)
            p=(l==h).mean()
            ra0,rb0,agree=(W@np.column_stack([l,h,l==h])/n).T
            exp=ra0*rb0+(1-ra0)*(1-rb0)
            ll,hh=percentile(agree-exp)
            winners.append(dict(analysis=name,first_share_A=ra,first_share_B=rb2,both_first=(l&h).sum(),
                both_second=(~l&~h).sum(),switch=(l!=h).sum(),same=p,independent=e,
                excess=p-e,lo=ll,hi=hh,kappa=(p-e)/(1-e)))
    contrast=[('M','D')] if kind=='pair' else [('surprisal','entropy'),('surprisal_only','entropy_only')]
    for i,j in contrast:
        lo,hi=percentile(rb[i]-rb[j]);diff.append(dict(analysis=name,comparison=i+' minus '+j,delta_r=obs[i]-obs[j],lo=lo,hi=hi))
print(save(primary,'stability')[['analysis','measure','r','lo','hi','spearman']].round(4).to_string(index=False))
print(save(winners,'reader_alignment').round(4).to_string(index=False))
print(save(diff,'stability_contrasts').round(4).to_string(index=False))
# For all alternative text assignments keep original sensitivity thresholds, fixed reader subset in parallel.
import sys
if '--primary-only' in sys.argv:sys.exit()
cnt=S[:,:,0,0]
mn=np.sort(cnt,axis=0)[:6]
common=(mn.sum(0)>=100)&((mn>0).sum(0)>=2)
all_rows=[]
for gr in combinations(range(1,12),5):
    mask=np.isin(np.arange(12),(0,)+gr)
    ok=np.ones(n,dtype=bool)
    for v in (mask,~mask):
        ok&=(cnt[v].sum(0)>=100)&((cnt[v]>0).sum(0)>=2)
    left,right=C[mask].sum(0)[ok],C[~mask].sum(0)[ok]
    item=dict(text_A=','.join(map(str,np.where(mask)[0]+1)),n=int(ok.sum()),common_n=int(common.sum()))
    for name in [*pairs,'gpt','gpt_tokens_lag','top_sum','top_sum_adjusted']:
        a,b=[half(q,*analyses[name]) for q in [left,right]]
        for k in a:
            if k not in ('M','D','fit_gap','entropy','surprisal'):continue
            var=name+'_'+k
            item[var]=cor(a[k],b[k])
            item['common_'+var]=cor(a[k][common[ok]],b[k][common[ok]])
    all_rows.append(item)
d=save(all_rows,'splits')
assert len(d)==462
k=d[d.text_A=='1,3,5,7,9,11'].iloc[0]
for row in primary:
    key=row['analysis']+'_'+row['measure']
    if key in k:assert abs(k[key]-row['r'])<1e-9
stats=[dict(measure=c,minimum=d[c].min(),median=d[c].median(),maximum=d[c].max(),n_positive=(d[c]>0).sum()) for c in d if c!='text_A']
print(save(stats,'split_ranges').round(4).to_string(index=False))
