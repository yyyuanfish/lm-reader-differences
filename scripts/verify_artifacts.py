"""Cross-check result tables, paired bootstrap intervals and standalone figure data.

The checks run without presentation files.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / 'results/pilot_summary.json').read_text())
slopes = pd.read_csv(ROOT / 'results/reader_slopes.csv')
checks = []
def ok(message):
    checks.append(message)
def near(a, b, tolerance=1e-10):
    assert np.allclose(a, b, atol=tolerance, rtol=0), (a, b)

assert len(slopes) == summary['counts']['pilot_readers'] == 120
assert slopes.reader.is_unique
assert summary['counts']['pilot_rows'] == 109363
assert summary['counts']['pilot_texts'] == 12
assert summary['counts']['pilot_words'] == 1583
ok('Pilot denominator: 120 readers, 109363 observations, 12 texts, 1583 usable words')

reported = pd.read_csv(ROOT / 'results/pilot_correlations.csv').set_index('predictor')
indices = np.random.default_rng(summary['seed'] + 1).integers(0, len(slopes), (2000, len(slopes)))
boot = {}
for row in summary['correlations']:
    name = row['predictor']
    a = slopes[name + '_A'].to_numpy()
    b = slopes[name + '_B'].to_numpy()
    r = np.corrcoef(a, b)[0, 1]
    near(r, row['r'])
    boot[name] = np.array([np.corrcoef(a[k], b[k])[0, 1] for k in indices])
    lo, hi = np.quantile(boot[name], [0.025, 0.975])
    near([lo, hi], [row['ci_low'], row['ci_high']])
    near(reported.loc[name, ['r', 'ci_low', 'ci_high']].to_numpy(), [r, lo, hi])
ok('All five slope correlations and 2000-resample bootstrap intervals match the coefficients')
for row in summary['paired_differences']:
    base = row['comparison'].removeprefix('Average minus ')
    near(row['delta_r'], reported.loc['Average', 'r'] - reported.loc[base, 'r'])
    near([row['ci_low'], row['ci_high']], np.quantile(boot['Average'] - boot[base], [0.025, 0.975]))
ok('Paired average-minus-single-model differences use the same resampled readers')

pred = pd.read_csv(ROOT / 'results/prediction_by_reader.csv')
for row in summary['heldout_prediction']:
    q = pred[pred.predictor == row['predictor']]
    assert int(q.n.sum()) == row['n_predictions'] == 109363
    near(np.sqrt(q.sse.sum() / q.n.sum()), row['rmse_log_ms'])
splits = pd.read_csv(ROOT / 'results/text_split_sensitivity.csv')
assert len(splits) == 20
for key, values in summary['text_split_range'].items():
    near([splits[key].min(), splits[key].max(), splits[key].median()],
         [values['min'], values['max'], values['median']])
ok('Held-out RMSE and text-split summaries match their lower-level output tables')

plot = pd.read_csv(ROOT / 'plot_data/slide11_reader_contrast.csv')
assert len(plot) == 120
near(plot.D_set_A, slopes.Contrast_A.round(6), 1e-12)
near(plot.D_set_B, slopes.Contrast_B.round(6), 1e-12)
stability = pd.read_csv(ROOT / 'plot_data/slide10_stability.csv').set_index('predictor')
for name in ['GPT2', 'XGLM', 'Average']:
    near(stability.loc[name, ['r', 'ci_low', 'ci_high']].to_numpy(),
         reported.loc[name, ['r', 'ci_low', 'ci_high']].to_numpy())
ok('Standalone plotting data match all 120 reader coordinates and stability results')
manifest = json.loads((ROOT / 'figures/manifest.json').read_text())
for item in manifest['files']:
    assert hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
ok('Standalone PNG and SVG figure hashes match the figure manifest')
report = {'passed': True, 'checks': checks, 'scope': 'Numerical consistency and standalone figure integrity'}
(ROOT / 'checks').mkdir(exist_ok=True)
(ROOT / 'checks/verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
