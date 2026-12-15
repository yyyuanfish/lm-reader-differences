"""Verify published reader and prediction results, plus all four standalone plots.
Requires analysis_outputs/expanded from run_pilot.py for private full-precision slopes.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
folder = root / 'results/expanded'
read = lambda f: pd.read_csv(folder / (f + '.csv'))
slopes = pd.read_csv(root / 'analysis_outputs/expanded/reader_slopes.csv')
assert len(slopes) == slopes.uniform_id.nunique() == 871
xy = read('contrast_coordinates')
assert list(xy.columns) == ['D_set_A', 'D_set_B']
np.testing.assert_allclose(xy, slopes[['Contrast_A', 'Contrast_B']], atol=5.1e-13, rtol=0)
cor = read('pilot_correlations').set_index('predictor')
idx = np.random.default_rng(20261216).integers(0, len(xy), (2000,len(xy)))
boot = {}
for name in cor.index:
    u,v = slopes[[name + '_A', name + '_B']].to_numpy().T
    a,b = u[idx],v[idx]
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    boot[name] = (a*b).sum(axis=1) / np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    np.testing.assert_allclose(cor.loc[name,['r','ci_low','ci_high']],
        [np.corrcoef(u,v)[0,1], *np.quantile(boot[name],[.025,.975])],atol=1e-12,rtol=0)
for row in read('paired_reliability_differences').itertuples():
    ref = row.comparison.split()[-1]
    np.testing.assert_allclose([row.delta_r,row.ci_low,row.ci_high],
        [cor.loc['Average','r']-cor.loc[ref,'r'],*np.quantile(boot['Average']-boot[ref],[.025,.975])],atol=1e-12,rtol=0)
parts=read('all_partitions')
assert len(parts)==parts.text_A.nunique()==462 and parts.common_n.eq(690).all()
assert all(len(set(x.split(',')))==6 and x.startswith('1,') for x in parts.text_A)
assert (parts.Average<parts.GPT2).sum()==459 and (parts.Average>parts.XGLM).sum()==462
np.testing.assert_array_equal(np.histogram(parts.Contrast,np.arange(1,10)/50)[0],read('partition_bins').partitions)
mat=json.loads((folder/'material_checks.json').read_text())
for k,col in [('D','Contrast'),('common_D','common_D')]:
    np.testing.assert_allclose([mat[k][i] for i in ['min','median','max']],np.quantile(parts[col],[0,.5,1]),atol=1e-12,rtol=0)
folds=read('population_prediction_folds')
agg=folds.groupby('predictor')[['n','sse','sum_log_density']].sum()
pred=read('population_prediction').set_index('predictor').loc[agg.index]
assert agg.n.eq(796603).all() and len(folds)==10
lp=agg.sum_log_density/agg.n
np.testing.assert_allclose(np.sqrt(agg.sse/agg.n),pred.rmse_log_ms,atol=1e-12,rtol=0)
np.testing.assert_allclose(lp-lp['Controls'],pred.delta_mean_log_density_vs_controls,atol=1e-12,rtol=0)
manifest=json.loads((root/'figures/expanded_manifest.json').read_text())
assert len(manifest)==8
for entry in manifest:
    assert hashlib.sha256((root/entry['path']).read_bytes()).hexdigest()==entry['sha256']
report={'passed':True,'paired_reader_resamples':2000,'paired_differences_verified':2,'predictor_intervals_verified':len(cor),
        'contrast_points_verified':len(xy),'public_plot_decimals':12,'balanced_splits_verified':len(parts),
        'prediction_fold_rows_checked':len(folds),'png_and_svg_checksums_verified':len(manifest)}
(root/'checks/expanded.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
