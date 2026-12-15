"""Generate standalone result figures from the published pilot tables."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.18,
                     'svg.hashsalt': 'lm-reader-differences'})
files = []
def save(fig, name):
    for ext in ['png', 'svg']:
        path = OUT / f'{name}.{ext}'
        metadata = {'Date': None} if ext == 'svg' else {}
        fig.savefig(path, dpi=300, bbox_inches='tight', metadata=metadata)
        files.append({'path': str(path.relative_to(ROOT)),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    plt.close(fig)

cor = pd.read_csv(ROOT / 'results/pilot_correlations.csv').set_index('predictor')
names = ['GPT2', 'XGLM', 'Average']
labels = ['GPT-2', 'XGLM', 'Equal-weight average']
fig, ax = plt.subplots(figsize=(7.2, 3.5), layout='constrained')
for y, name, color in zip(range(3), names, ['#0072B2', '#E69F00', '#009E73']):
    row = cor.loc[name]
    ax.errorbar(row.r, y, xerr=[[row.r-row.ci_low], [row.ci_high-row.r]],
                fmt='o', color=color, capsize=4, markersize=7)
    ax.text(0.54, y, f'{row.r:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]', va='center', fontsize=10)
ax.set(yticks=range(3), yticklabels=labels, xlim=(-0.22, 0.91), ylim=(2.5, -0.5),
       xticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8], xlabel='Cross-text correlation of estimated reader slopes',
       title='Slope stability: 120 readers')
ax.axvline(0, color='#555555', linewidth=0.8, linestyle='--')
fig.supxlabel('Bars: 95% paired reader-bootstrap intervals; fixed text split', fontsize=9)
save(fig, 'slope_stability')

coords = pd.read_csv(ROOT / 'plot_data/slide11_reader_contrast.csv')
row = cor.loc['Contrast']
fig, ax = plt.subplots(figsize=(6.8, 5), layout='constrained')
ax.scatter(coords.D_set_A, coords.D_set_B, s=23, color='#009E73', alpha=0.85)
ax.axhline(0, color='#888888', linewidth=0.6)
ax.axvline(0, color='#888888', linewidth=0.6)
ax.set(xlabel='D slope, text set A', ylabel='D slope, text set B',
       xlim=(-0.2, 0.2), ylim=(-0.4, 0.3),
       title=f'Model contrast: r = {row.r:.2f}, 95% CI [{row.ci_low:.2f}, {row.ci_high:.2f}]')
fig.supxlabel('One point = one reader; 120 readers. Joint M + D regressions.', fontsize=10)
save(fig, 'reader_contrast')

pred = pd.read_csv(ROOT / 'results/heldout_prediction.csv').set_index('predictor')
splits = pd.read_csv(ROOT / 'results/text_split_sensitivity.csv')
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
order = ['Controls', 'GPT2', 'XGLM', 'Average']
for i, name in enumerate(order):
    v = pred.loc[name, 'rmse_log_ms']
    left.plot(v, i, 'o', color='#0072B2')
    left.annotate(f'{v:.4f}', (v, i), xytext=(5, 6), textcoords='offset points', fontsize=9)
left.set(yticks=range(4), yticklabels=['Controls', 'GPT-2', 'XGLM', 'Average'],
         ylim=(3.5, -0.5), xlim=(0.4968, 0.5002), xlabel='RMSE of log TFT (lower is better)',
         title='New texts for the same readers')
left.ticklabel_format(axis='x', style='plain', useOffset=False)
right.scatter(splits['split'], splits.Contrast, color='#D55E00', s=28)
right.axhline(splits.Contrast.median(), color='#555555', linestyle='--', linewidth=1,
              label=f'Median {splits.Contrast.median():.2f}')
right.set(xlabel='Predrawn split index', ylabel='D-slope correlation',
          title='20 overlapping text splits', xticks=[1,5,10,15,20], ylim=(0,0.22))
right.legend(frameon=False, loc='upper right')
fig.supxlabel('Exploratory checks; source filtering uses all texts. Splits are not independent replications.', fontsize=9)
save(fig, 'prediction_and_splits')

(OUT/'manifest.json').write_text(json.dumps({'description':'Standalone plots generated from the released pilot result tables.', 'files':files}, indent=2)+'\n')
print('Generated three standalone figures in PNG and SVG formats.')
