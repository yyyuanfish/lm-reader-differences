"""Nested whole-text prediction using paired reader losses and training-only shrinkage.
Matrix statistics store [intercept, features, log time]. A coefficient vector ends in -1.
"""
from shared import S,n,A,B,W,base,pairs,center,solve,trans,variables,percentile,save,cache
import numpy as np
import pandas as pd
import json,sys
lopo='--leave-one-out' in sys.argv
suffix='_lopo' if lopo else ''
from collections import defaultdict
grid=np.array([0.,.1,.25,.5,.75,1.])
def dot(q,x,y):
    return ((q@y[...,None])[...,0]*x).sum(-1)
def pooled(q,cols):
    ix=[j-1 for j in cols]+[q.shape[-1]-2]
    H=center(q).sum(0)
    beta=np.zeros((len(q),q.shape[-1]))
    beta[:,-1]=-1.
    if cols:beta[:,cols]=solve(H[np.ix_(ix,ix)])
    beta[:,0]=-(q[:,0]*beta).sum(-1)/q[:,0,0]
    return beta
def direction(q,coef,cols):
    # Adjust a subset of slopes, with change in intercept to maintain each training reader's mean.
    ix=[j-1 for j in cols]
    H=center(q)
    rhs=-(H@coef[:,1:,None])[:,ix,:]
    D=H[:,ix,:][:,:,ix]
    res=np.zeros_like(coef)
    res[:,cols]=(np.linalg.pinv(D,rcond=1e-10,hermitian=True)@rhs)[:,:,0]
    res[:,0]=-(q[:,0]*res).sum(-1)/q[:,0,0]
    return res
def fit_fold(train,test,cols,kind):
    z=variables(cols,train,blend=kind=='pair')
    q=trans(S[train].sum(0),z)
    v=trans(S[test],z)
    assert q[:,0,0].min()>0
    ctrl=list(range(1,len(cols)-1))
    ix,jx=len(cols)-1,len(cols)
    b={'controls':pooled(q,ctrl),'both':pooled(q,ctrl+[ix,jx])}
    if kind=='pair':
        b['average']=pooled(q,ctrl+[ix])
        for label,sign in [('first',1.),('second',-1.)]:
            # One score is M+D and the other M-D. Express both fits in M,D coordinates.
            P=np.eye(q.shape[2]);P[jx,ix]=sign
            b[label]=pooled(trans(q,P),ctrl+[ix])@P.T
    else:
        b['surprisal']=pooled(q,ctrl+[ix]);b['entropy']=pooled(q,ctrl+[jx])
    return q,v,b
def nested(train,test,cols,kind,group,fold):
    folds=[fit_fold(train[train!=k],[k],cols,kind) for k in train]
    q,V,b=fit_fold(train,test,cols,kind)
    refs={'controls':'controls','both':'controls'}
    def put(label,coef,ref):
        b[label]=coef
        refs[label]=ref
    if kind=='pair':
        for j in ('first','second','average'):refs[j]='controls'
        # Stack reader-held-in, passage-held-out predictions within outer training data.
        grad=np.zeros(n);curv=np.zeros(n)
        for _,v,h in folds:
            d=h['first']-h['second']
            grad+=dot(v[0],h['second'],d)
            curv+=dot(v[0],d,d)
        w=np.clip(-grad/np.maximum(curv,1e-12),0,1)
        g=float(np.clip(-grad.sum()/curv.sum(),0,1))
        fixed_best='first' if 2*grad.sum()+curv.sum()<=0 else 'second'
        put('selected_global',b[fixed_best],'average')
        def mix(alpha):
            return b['second']+np.asarray(alpha).reshape(-1,1)*(b['first']-b['second'])
        put('selected_personal',mix((2*grad+curv<=0).astype(float)),'selected_global')
        put('mix_global',mix(g),'average')
        put('mix_personal',mix(w),'mix_global')
        put('mix_partial',mix(.75*g+.25*w),'mix_global')
        params.append(dict(analysis=group,fold=fold,choice='global_first_weight',value=g))
        params.append(dict(analysis=group,fold=fold,choice='personal_mean_first_weight',value=w.mean()))
        params.append(dict(analysis=group,fold=fold,choice='personal_boundary_share',value=((w==0)|(w==1)).mean()))
        params.append(dict(analysis=group,fold=fold,choice='selected_global_first',value=float(fixed_best=='first')))
    else:
        refs['both']='surprisal'
        refs['surprisal']='controls'
        refs['entropy']='controls'
    def tune(prev,new,index):
        # One shrinkage factor shared across readers. Minimize inner validation SSE only.
        changes=[];loss=np.zeros(len(grid))
        for x,v,h in folds:
            d=direction(x,h[prev],index)
            changes.append(d)
            loss+=2*grid*dot(v[0],h[prev],d).sum()+grid**2*dot(v[0],d,d).sum()
        shrink=grid[np.argmin(loss)]
        params.append(dict(analysis=group,fold=fold,choice=new+'_adaptation',value=shrink))
        for (_,v,h),d in zip(folds,changes):h[new]=h[prev]+shrink*d
        step=direction(q,b[prev],index)
        put(new,b[prev]+shrink*step,prev)
        if len(index)==1:
            # Expected loss after randomly permuting just the learned slope adjustments.
            # Preserve every recipient's training intercept/mean using their own feature mean.
            ix=index[0]
            unit=np.zeros_like(step);unit[:,ix]=1;unit[:,0]=-q[:,0,ix]/q[:,0,0]
            dv=step[:,ix]*shrink
            perm=dot(V,b[prev],b[prev])+2*dv.mean()*dot(V,unit,b[prev])+(dv**2).mean()*dot(V,unit,unit)
            extras[new+'_shuffled']=(perm,new)
    extras={}
    left,right=('M','D') if kind=='pair' else ('S','H')
    tune('both','personal_'+left,[len(cols)-1])
    tune('personal_'+left,'personal_'+left+right,[len(cols)])
    tune('both','personal_'+right,[len(cols)])
    if kind!='pair':
        tune('surprisal','personal_S_alone',[len(cols)-1])
    # Check whether individual lexical responses explain apparent gains for focal features.
    tune('both','personal_controls',[1,2,3])
    tune('personal_controls','lexical_plus_'+left,[len(cols)-1])
    tune('lexical_plus_'+left,'lexical_plus_'+left+right,[len(cols)])
    tests={k:(dot(V,u,u),refs[k]) for k,u in b.items()}
    tests.update(extras)
    if kind=='pair':
        tests['mix_partial_vs_both']=(tests['mix_partial'][0],'both')
    else:
        tests['SH_vs_personal_S_alone']=(tests['personal_SH'][0],'personal_S_alone')
    # Verify the individual fits reproduce training reader means and store private checks.
    for k,v in b.items():
        assert abs((q[:,0]*v).sum(-1)).max()<1e-7
        if group in ['gpt','released','compact']:
            fixture[group+'__'+fold+'__'+k]=v[:4]@variables(cols,train,blend=kind=='pair').T
    N=V[:,:,0,0]
    for key,(errs,ref) in tests.items():
        if key=='controls':continue
        assert np.isfinite(errs).all() and errs.min()>=-1e-7
        store_results[group,key,ref].append((N.sum(0),errs.sum(0),tests[ref][0].sum(0)))
        for k,t in enumerate(test):
            nd=N[k].sum()
            bytext.append(dict(analysis=group,method=key,ref=ref,fold=fold,text=int(t+1),n=int(nd),
                sse=errs[k].sum(),ref_sse=tests[ref][0][k].sum(),rmse_gain=np.sqrt(tests[ref][0][k].sum()/nd)-np.sqrt(errs[k].sum()/nd)))
params=[]
fixture={}
bytext=[]
store_results=defaultdict(list)
outer=[('A_to_B',A,B),('B_to_A',B,A)]
if lopo:outer=[('hold_'+str(i+1),np.delete(np.arange(12),i),np.array([i])) for i in range(12)]
for group,features in pairs.items():
    for fold,tr,te in outer:
        nested(tr,te,base+list(features),'pair',group,fold)
for group,controls in [('gpt',base),('gpt_tokens_lag',base+['gpt_tokens','lag_gpt']),('top_sum',base),('top_sum_adjusted',base+['gpt_tokens','lag_gpt'])]:
    for fold,tr,te in outer:
        nested(tr,te,controls+['GPT2','top_sum' if group.startswith('top_sum') else 'gpt_nae'],'gpt',group,fold)
df=save(bytext,'text_losses'+suffix)
np.savez(cache/('pred_fixture'+suffix+'.npz'),**fixture)
save(params,'training_choices'+suffix)
totals={}
results=[]
for (group,key,ref),parts in store_results.items():
    sizes,y,z=[np.sum(u,axis=0) for u in zip(*parts)]
    nobs=sizes.sum()
    rm=np.sqrt(y.sum()/nobs)
    rm0=np.sqrt(z.sum()/nobs)
    a,b,c=(W@np.column_stack([sizes,y,z])).T
    lo,hi=percentile(np.sqrt(c/a)-np.sqrt(b/a))
    gains=[np.sqrt(r.sum()/nn.sum())-np.sqrt(l.sum()/nn.sum()) for nn,l,r in parts]
    counts=df[(df.analysis==group)&(df.method==key)]
    results.append(dict(analysis=group,method=key,ref=ref,n=int(nobs),rmse=rm,ref_rmse=rm0,rmse_gain=rm0-rm,
        lo=lo,hi=hi,relative_gain_pct=(1-rm/rm0)*100,**({} if lopo else dict(gain_AtoB=gains[0],gain_BtoA=gains[1])),
        n_texts_better=int((counts.rmse_gain>1e-12).sum()),n_readers_better=int((z-y>1e-12).sum())))
    totals[group+'__'+key]=np.column_stack([sizes,y,z])
np.savez(cache/('reader_losses'+suffix+'.npz'),**totals)
pr=save(results,'prediction'+suffix)
print(pr[~pr.method.str.endswith('_shuffled')][['analysis','method','ref','rmse_gain','lo','hi','relative_gain_pct','n_texts_better']].round(7).to_string(index=False))
