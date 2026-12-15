"""Common operations on additive cross products. Python 3.12, NumPy 2, pandas 2."""
import numpy as np
import pandas as pd
from design import cache,out
data=np.load(cache/'design.npz')
S,stim,tid,names=[data[k] for k in ['S','stim','t','names']]
names=list(names)
n=S.shape[1]
A=np.arange(0,12,2)
B=np.arange(1,12,2)
pairs={'released':('GPT2','XGLM')}
if 'qwen25' in names:pairs['compact']=('qwen25','smol1')
base=['length','freq','wordnum']
def center(q):
    return q[...,1:,1:]-q[...,1:,:1]*q[...,:1,1:]/np.maximum(1,q[...,:1,:1])
C=center(S)
def variables(cols,tr=None,blend=False):
    """Transform selected columns to standardized features using distinct training positions."""
    v=stim if tr is None else stim[np.isin(tid,tr)]
    ix=[names.index(c) for c in ['one']+cols+['y']]
    mat=np.eye(len(names))[:,ix]
    sd=v[:,ix[1:-1]].std(0)
    mat[0,1:-1]=-v[:,ix[1:-1]].mean(0)
    mat[:,1:-1]/=sd
    if blend:mat[:,-3:-1]=mat[:,-3:-1]@np.array([[.5,.5],[.5,-.5]])
    return mat
def trans(q,z):return (z.T@q)@z
def solve(q):
    return np.linalg.solve(q[...,:-1,:-1],q[...,:-1,-1:])[...,0]
def cor(u,v):
    x=u-u.mean(axis=0)
    y=v-v.mean(axis=0)
    return np.sum(x*y,axis=0)/np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
def boots(seed=20261216):
    ix=np.random.default_rng(seed).integers(n,size=(2000,n))
    offset=n*np.arange(len(ix))[:,None]
    return np.bincount((ix+offset).ravel(),minlength=n*len(ix)).reshape(-1,n).astype(float)
W=boots()
def percentile(q):
    return np.quantile(q,[.025,.975])
def bootcor(x,y):
    a,b,c,d,e=(W@np.column_stack([x,y,x*x,y*y,x*y])/n).T
    return (e-a*b)/np.sqrt((c-a*a)*(d-b*b))
def save(rows,name):
    df=pd.DataFrame(rows)
    assert not df.isna().any().any(),name
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.11g')
    return df
