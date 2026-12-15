"""Additional paired comparisons holding the choice of baseline explicit."""
from shared import cache,out,pairs,W,np,pd,percentile,save
rows=[]
for scheme,suffix in [('6+6',''),('11+1','_lopo')]:
    table=np.load(cache/('reader_losses'+suffix+'.npz'))
    scores=pd.read_csv(out/('text_losses'+suffix+'.csv'))
    for group in [*pairs,'gpt']:
        if group=='gpt':
            methods=['personal_S_alone','personal_SH','both']
            refs=['surprisal','personal_H']
            methods.append('personal_S')
        else:
            methods=['selected_personal','mix_personal','mix_partial','personal_M','personal_MD']
            refs=['first','second','average','mix_global','both','personal_D','selected_personal']
            methods.append('personal_D')
        for method in methods:
            for ref in refs:
                if method==ref:continue
                sizes,y,_=table[group+'__'+method].T
                n,z,_=table[group+'__'+ref].T
                assert np.array_equal(n,sizes)
                a,b,c=(W@np.column_stack([sizes,y,z])).T
                lo,hi=percentile(np.sqrt(c/a)-np.sqrt(b/a))
                base=np.sqrt(z.sum()/n.sum())
                gain=base-np.sqrt(y.sum()/n.sum())
                reader_gain=np.sqrt(z/n)-np.sqrt(y/n)
                sc=scores[scores.analysis==group].pivot(index='text',columns='method',values='sse')
                delta=sc[ref]-sc[method]
                rows.append(dict(scheme=scheme,pair=group,method=method,ref=ref,rmse_gain=gain,
                    lo=lo,hi=hi,relative_gain_pct=100*gain/base,n_better_readers=(reader_gain>1e-12).sum(),
                    n_tied_readers=(abs(reader_gain)<=1e-12).sum(),median_reader_gain=np.median(reader_gain),
                    n_better_texts=(delta>1e-10).sum()))
d=save(rows,'alternative_baselines')
print(d[(d.pair!='gpt')&(d.method=='selected_personal')&(d.ref.isin(['first','mix_global','average']))].round(7).to_string(index=False))
