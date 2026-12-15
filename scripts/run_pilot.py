"""Reproducible meeting pilot using released human data and GPT-2/XGLM scores.

This is an exploratory OLS pipeline check, not the proposed latent reliability model.
Run from any directory with Python + numpy + pandas. No model API is called.
"""
from pathlib import Path
import json, platform, argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'analysis_outputs')
parser.add_argument('--sample-size', type=int, default=120,
                    help='Reader count; 0 uses all eligible readers. Default preserves the original pilot.')
parser.add_argument('--skip-row-export', action='store_true',
                    help='Omit the large intermediate reader-word table.')
parser.add_argument('--require-complete-coverage', action='store_true',
                    help='Explicitly require nonmissing coverage in both halves (used in expanded analysis).')
args = parser.parse_args()
DATA = args.data_dir.resolve()
OUT = args.output_dir.resolve()
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261215
rng = np.random.default_rng(SEED)
cols = ['uniform_id','lang','trialnum','wordnum','unique_id','dur',
        'firstrun.dur','firstfix.dur','length','freq','GPT2_res','XGLM_res','Cloze_res']
d = pd.read_csv(DATA/'Mecol2_ready.csv', usecols=cols)
w = pd.read_csv(DATA/'surprisal_mecol2.csv')
assert not w.unique_id.duplicated().any()
assert not d.duplicated(['uniform_id','unique_id']).any()
counts = {'released_rows':len(d), 'released_readers':d.uniform_id.nunique(), 'word_positions':len(w)}
d = d[~d.lang.isin(['en','en_uk'])].copy()
counts['l2_readers'] = d.uniform_id.nunique()
counts['l2_rows_before_common_filters'] = len(d)
d = d.merge(w[['unique_id','GPT2','XGLM','Cloze']],on='unique_id',validate='many_to_one')
# Honor release cleaning and use exactly the same observations for both LMs.
d = d.dropna(subset=['dur','length','freq','GPT2','XGLM','GPT2_res','XGLM_res'])
d = d[(d.dur>0)&(d.dur<2000)&(d['firstfix.dur']>80)&(d['firstfix.dur']<800)&
      (d['firstrun.dur']<1000)&(d.wordnum>1)&(~d.unique_id.isin(['A69','K15']))].copy()
counts['common_valid_l2_rows'] = len(d)
counts['common_valid_l2_readers'] = d.uniform_id.nunique()
TEXT_A = [1,3,5,7,9,11]
TEXT_B = [2,4,6,8,10,12]
d['half'] = np.where(d.trialnum.isin(TEXT_A),'A','B')
coverage = d.groupby(['uniform_id','half']).agg(n=('dur','size'),texts=('trialnum','nunique')).unstack('half')
eligible = coverage[(coverage['n'].min(axis=1)>=180)&(coverage['texts'].min(axis=1)>=3)].index.to_numpy()
if args.require_complete_coverage or args.sample_size != 120:
    # pandas min skips missing halves. The original 120 sampled readers all
    # had both halves, but two unsampled candidates did not. Keep the default
    # sampling path for exact reproduction; use this audit in the expanded run.
    counts['coverage_candidates_before_both_halves_audit'] = len(eligible)
    eligible = coverage[(coverage['n'].notna().all(axis=1)) &
                        (coverage['texts'].notna().all(axis=1)) &
                        (coverage['n'].min(axis=1)>=180) &
                        (coverage['texts'].min(axis=1)>=3)].index.to_numpy()
counts['eligible_readers'] = len(eligible)
if args.sample_size < 0:
    raise ValueError('--sample-size must be nonnegative')
ids = sorted(eligible if args.sample_size == 0 else rng.choice(np.sort(eligible),size=min(args.sample_size,len(eligible)),replace=False))
d = d[d.uniform_id.isin(ids)].sort_values(['uniform_id','trialnum','wordnum']).copy()
counts.update(pilot_readers=len(ids),pilot_rows=len(d),pilot_words=d.unique_id.nunique(),pilot_texts=d.trialnum.nunique())
counts['pilot_sites'] = d.lang.nunique()
counts['median_rows_per_reader'] = float(d.groupby('uniform_id').size().median())
counts['min_rows_per_half'] = int(d.groupby(['uniform_id','half']).size().min())
d['y'] = np.log(d.dur)
# Common stimulus scaling, with each word counted once. No outcome enters this step.
stim = d.drop_duplicates('unique_id')
scale_cols = ['GPT2','XGLM','length','freq','wordnum']
scales = {c:(float(stim[c].mean()),float(stim[c].std(ddof=0))) for c in scale_cols}
for c,(mu,sd) in scales.items(): d['z_'+c]=(d[c]-mu)/sd
d['M'] = (d.z_GPT2+d.z_XGLM)/2
d['D'] = (d.z_GPT2-d.z_XGLM)/2
if not args.skip_row_export:
    d.to_csv(OUT/'pilot_rows.csv',index=False)
pd.DataFrame({'uniform_id':ids}).to_csv(OUT/'sampled_readers.csv',index=False)

def fit(part, predictors, text_intercepts=True):
    base = np.column_stack([np.ones(len(part)),part[['z_length','z_freq','z_wordnum']].to_numpy()])
    if text_intercepts:
        base=np.column_stack([base,pd.get_dummies(part.trialnum,drop_first=True,dtype=float).to_numpy()])
    X=np.column_stack([base,part[predictors].to_numpy()])
    beta=np.linalg.lstsq(X,part.y.to_numpy(),rcond=None)[0]
    return beta[-len(predictors):]

def slopes(textA):
    rows=[]
    for rid,p in d.groupby('uniform_id',sort=True):
        row={'uniform_id':rid}
        for h,mask in [('A',p.trialnum.isin(textA)),('B',~p.trialnum.isin(textA))]:
            q=p[mask]
            if len(q)<100 or q.trialnum.nunique()<2:break
            for label,col in [('GPT2','z_GPT2'),('XGLM','z_XGLM'),('Average','M')]:
                row[label+'_'+h]=float(fit(q,[col])[0])
            m,contrast=fit(q,['M','D'])
            row['JointMean_'+h]=float(m); row['Contrast_'+h]=float(contrast)
        if 'Contrast_B' in row:rows.append(row)
    return pd.DataFrame(rows)

def corr(x,y): return float(np.corrcoef(x,y)[0,1])
s=slopes(TEXT_A); s.to_csv(OUT/'reader_slopes.csv',index=False)
labels=['GPT2','XGLM','Average','JointMean','Contrast']
boot_rng=np.random.default_rng(SEED+1)
boot_idx=boot_rng.integers(0,len(s),size=(2000,len(s)))
boot={}
reliability=[]
for label in labels:
    x=s[label+'_A'].to_numpy(); y=s[label+'_B'].to_numpy()
    vals=np.array([corr(x[ix],y[ix]) for ix in boot_idx]);boot[label]=vals
    lo,hi=np.quantile(vals,[.025,.975])
    reliability.append({'predictor':label,'r':corr(x,y),'ci_low':float(lo),'ci_high':float(hi),'n_readers':len(s)})
pd.DataFrame(reliability).to_csv(OUT/'pilot_correlations.csv',index=False)
paired=[]
for base in ['GPT2','XGLM']:
    vals=boot['Average']-boot[base]
    point=next(z['r'] for z in reliability if z['predictor']=='Average')-next(z['r'] for z in reliability if z['predictor']==base)
    paired.append({'comparison':'Average minus '+base,'delta_r':point,'ci_low':float(np.quantile(vals,.025)),'ci_high':float(np.quantile(vals,.975))})
pd.DataFrame(paired).to_csv(OUT/'paired_reliability_differences.csv',index=False)

# Material sensitivity: 20 predetermined random balanced whole-text splits.
split_rng=np.random.default_rng(SEED+2);splitrows=[]
for k in range(20):
    a=sorted(split_rng.choice(np.arange(1,13),6,replace=False).tolist()); z=slopes(a)
    row={'split':k+1,'text_A':','.join(map(str,a)),'n_readers':len(z)}
    for label in labels:row[label]=corr(z[label+'_A'],z[label+'_B'])
    splitrows.append(row)
pd.DataFrame(splitrows).to_csv(OUT/'text_split_sensitivity.csv',index=False)

# New-text prediction for the same readers, using only training-text preprocessing.
# No text fixed effect: an unseen text cannot inherit a fitted text intercept.
predrows=[]
for direction,traintexts in [('A_to_B',TEXT_A),('B_to_A',TEXT_B)]:
    trainwords=d[d.trialnum.isin(traintexts)].drop_duplicates('unique_id')
    mu=trainwords[scale_cols].mean();sd=trainwords[scale_cols].std(ddof=0)
    for rid,p in d.groupby('uniform_id',sort=True):
        train=p[p.trialnum.isin(traintexts)];test=p[~p.trialnum.isin(traintexts)]
        a=(train[scale_cols]-mu)/sd;b=(test[scale_cols]-mu)/sd
        X0=np.column_stack([np.ones(len(a)),a[['length','freq','wordnum']]])
        Z0=np.column_stack([np.ones(len(b)),b[['length','freq','wordnum']]])
        for label in ['Controls','GPT2','XGLM','Average']:
            X=X0;Z=Z0
            if label!='Controls':
                xa=(a.GPT2+a.XGLM)/2 if label=='Average' else a[label]
                za=(b.GPT2+b.XGLM)/2 if label=='Average' else b[label]
                X=np.column_stack([X,xa]); Z=np.column_stack([Z,za])
            beta=np.linalg.lstsq(X,train.y,rcond=None)[0]
            errors=test.y.to_numpy()-Z@beta
            predrows.append({'uniform_id':rid,'direction':direction,'predictor':label,'n':len(test),'sse':float(errors@errors)})
pr=pd.DataFrame(predrows);pr.to_csv(OUT/'prediction_by_reader.csv',index=False)
pred=[]
for label,q in pr.groupby('predictor'):
    pred.append({'predictor':label,'rmse_log_ms':float(np.sqrt(q.sse.sum()/q.n.sum())),'n_predictions':int(q.n.sum())})
pd.DataFrame(pred).to_csv(OUT/'heldout_prediction.csv',index=False)

word_metrics={'gpt2_xglm_raw_word_r':corr(stim.GPT2,stim.XGLM),
              'D_sd':float(d.drop_duplicates('unique_id').D.std(ddof=0))}
summary={'status':'Exploratory pilot, real human data; no new LM inference', 'seed':SEED,
 'counts':counts,'text_A':TEXT_A,'text_B':TEXT_B,'scales':scales,'word_metrics':word_metrics,
 'correlations':reliability,'paired_differences':paired,'heldout_prediction':pred,
 'text_split_range':{l:{'min':float(min(x[l] for x in splitrows)),'max':float(max(x[l] for x in splitrows)),'median':float(np.median([x[l] for x in splitrows]))} for l in labels},
 'limitations':['OLS slopes contain estimation error; correlations are not latent reliability.',
 '95% bootstrap intervals resample readers and condition on this text split.',
 'The 20 split results describe sensitivity, not 20 independent replications.',
 'Shared release outlier flags use all texts; prediction is a pipeline check, not a pristine test set.',
 'Selection requires >=180 valid rows and >=3 texts in each initial half.',
 'No causal mechanism, cognitive trait, or modern-model conclusion follows.'],
 'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}
(OUT/'pilot_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
