"""Common MECO sample and sufficient statistics for all alignment comparisons."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[2]
cache=root/'analysis_outputs/alignment'
out=root/'results/alignment'
out.mkdir(exist_ok=True,parents=True)
cache.mkdir(exist_ok=True,parents=True)
def build(data,modern,*,recovery_rows=False):
    # Filter exactly as in the released-score pilot. Do not use skipped words as zero-duration rows.
    cols=['uniform_id','lang','trialnum','wordnum','unique_id','dur','firstrun.dur','firstfix.dur','length','freq','GPT2_res','XGLM_res']
    w=pd.read_csv(data/'surprisal_mecol2.csv')[['unique_id','wordnum','GPT2','XGLM']]
    w=w.merge(pd.read_csv(cache/'gpt.csv'),on='unique_id',validate='one_to_one')
    assert len(w)==1658
    w['text']=w.unique_id.str[0].apply(lambda x:ord(x)-64)
    w=w.sort_values(['text','wordnum'])
    assert (w.groupby('text').wordnum.diff().dropna()==1).all()
    if modern:
        for model in ['qwen25','smol1']:
            w=w.merge(pd.read_csv(cache/(model+'.csv')),on='unique_id',validate='one_to_one')
        assert len(w)==1658
    # Lag by one displayed word, including skipped words in context as in the LM input.
    w['lag_gpt']=w.groupby('text').gpt_local.shift(1)
    # Position 2 can have only one prior token. Retain lagged surprisal for the first included word.
    both=w[w.wordnum>2]
    err=(both.GPT2-both.gpt_local).abs()
    assert err.max()<.001 and both.gpt_nae.between(0,1).all()
    audit={'n_scored_gpt_comparable':len(both),'gpt_vs_release_r':both.GPT2.corr(both.gpt_local),
           'gpt_max_abs_error_bits':err.max(),'gpt_median_abs_error_bits':err.median()}
    chunks=[]
    for q in pd.read_csv(data/'Mecol2_ready.csv',usecols=cols,chunksize=75000):
        q=q[~q.lang.isin(['en','en_uk'])].dropna(subset=['dur','length','freq','GPT2_res','XGLM_res'])
        q=q[(q.dur>0)&(q.dur<2000)&(q['firstfix.dur']>80)&(q['firstfix.dur']<800)&
            (q['firstrun.dur']<1000)&(q.wordnum>1)&(~q.unique_id.isin(['A69','K15']))]
        chunks.append(q[['uniform_id','unique_id','trialnum','wordnum','lang','dur','length','freq']])
    d=pd.concat(chunks,ignore_index=True)
    del chunks
    assert not d.duplicated(['uniform_id','unique_id']).any() and d.unique_id.isin(w.unique_id).all()
    d=d[d.unique_id.isin(w.dropna(subset=['GPT2','XGLM']).unique_id)]
    def ids(q):
        a=q.groupby(['uniform_id',q.trialnum%2]).trialnum.agg(['size','nunique']).unstack().dropna()
        return a[(a['size'].min(axis=1)>=180)&(a['nunique'].min(axis=1)>=3)].index
    prev=ids(d)
    assert len(prev)==871 and d.uniform_id.isin(prev).sum()==796603
    d=d[d.wordnum>2]
    keep=ids(d)
    assert set(keep)<=set(prev)
    d=d[d.uniform_id.isin(keep)].sort_values(['uniform_id','trialnum','wordnum']).copy()
    d=d.merge(w.drop(columns='wordnum'),on='unique_id',validate='many_to_one')
    assert (d.trialnum==d.text).all()
    d['one']=1.
    d['y']=np.log(d.dur)
    features=['one','length','freq','wordnum','GPT2','XGLM','gpt_nae','gpt_tokens','lag_gpt','top_sum']
    if modern:features+=['qwen25','smol1','qwen25_tokens','smol1_tokens']
    features+=['y']
    assert np.isfinite(d[features].to_numpy()).all()
    stim=d.drop_duplicates('unique_id').sort_values(['text','wordnum'])
    if recovery_rows:
        # Anonymous local row indices suffice for re-creating the observed designs.
        r=pd.Categorical(d.uniform_id,categories=sorted(keep)).codes
        word=pd.Index(stim.unique_id).get_indexer(d.unique_id)
        assert r.min()==word.min()==0
        return r,word,d.y.to_numpy()
    f=stim[features[1:-1]]
    audit.update({'n_readers':len(keep),'n_obs':len(d),'n_words':len(stim),'n_texts':int(stim.text.nunique()),
         'n_language_labels':int(d.lang.nunique()),'n_excluded_from_pilot':len(prev)-len(keep),
         'min_rows_per_half':int(d.groupby(['uniform_id',d.trialnum%2]).size().min()),
         'n_rows_removed':796603-len(d),'modern':modern,'model_input':'released word_clean, one space between words, no special tokens or prompts',
         'outcome':'ln total fixation time in ms on fixated words only'})
    for c in ['GPT2','XGLM','gpt_nae']+(['qwen25','smol1'] if modern else []):
        audit[c+'_mean']=float(f[c].mean())
        audit[c+'_sd']=float(f[c].std(ddof=0))
    audit['surprisal_nae_word_r']=float(f.GPT2.corr(f.gpt_nae))
    audit['released_word_r']=float(f.GPT2.corr(f.XGLM))
    if modern:audit['compact_word_r']=float(f.qwen25.corr(f.smol1))
    (out/'sample.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)
    f.corr().to_csv(out/'word_correlations.csv',float_format='%.9g')
    # Retain a separate post hoc single-token sensitivity set with the same readers.
    x=d[features].to_numpy()
    ids_by_row={k:i for i,k in enumerate(sorted(keep))}
    S=np.zeros((12,len(keep),len(features),len(features)))
    single=np.zeros_like(S)
    for (k,t),index in d.groupby(['uniform_id','trialnum']).indices.items():
        u=x[index]
        S[t-1,ids_by_row[k]]=u.T@u
        one=u[u[:,features.index('gpt_tokens')]==1]
        single[t-1,ids_by_row[k]]=one.T@one
    assert int(S[:,:,0,0].sum())==len(d)
    np.savez(cache/'design.npz',S=S,names=np.array(features),stim=stim[features].to_numpy(),t=stim.text.to_numpy()-1)
    np.save(cache/'single.npy',single)
    # Independent row-level test fixture for direct regression checks. This file stays private.
    v=d[d.uniform_id.isin(sorted(keep)[:4])]
    np.savez(cache/'fixture.npz',X=v[features].to_numpy(),t=v.text.to_numpy()-1,r=v.uniform_id.map(ids_by_row).to_numpy())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=root/'data')
    p.add_argument('--baseline-only',action='store_true')
    a=p.parse_args()
    build(a.data_dir,not a.baseline_only)
