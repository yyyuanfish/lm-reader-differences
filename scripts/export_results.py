"""Export small result tables and anonymous plotting rows from the full local run."""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-dir', type=Path, default=ROOT / 'analysis_outputs')
args = parser.parse_args()
out = ROOT / 'results'
out.mkdir(exist_ok=True)
for name in ['pilot_summary.json', 'pilot_correlations.csv', 'paired_reliability_differences.csv',
             'heldout_prediction.csv', 'text_split_sensitivity.csv']:
    shutil.copyfile(args.input_dir / name, out / name)

slopes = pd.read_csv(args.input_dir / 'reader_slopes.csv')
mapping = {source: f'R{i+1:03d}' for i, source in enumerate(sorted(slopes.uniform_id))}
for name in ['reader_slopes.csv', 'prediction_by_reader.csv']:
    frame = pd.read_csv(args.input_dir / name)
    frame.insert(0, 'reader', frame.uniform_id.map(mapping))
    frame.drop(columns='uniform_id').to_csv(out / name, index=False)

plot = pd.DataFrame({'reader': slopes.uniform_id.map(mapping),
                     'D_set_A': slopes.Contrast_A.round(6),
                     'D_set_B': slopes.Contrast_B.round(6)})
(ROOT / 'plot_data').mkdir(exist_ok=True)
plot.to_csv(ROOT / 'plot_data/slide11_reader_contrast.csv', index=False)
correlations = pd.read_csv(out / 'pilot_correlations.csv')
correlations[correlations.predictor.isin(['GPT2', 'XGLM', 'Average'])].to_csv(
    ROOT / 'plot_data/slide10_stability.csv', index=False)
print('Exported aggregate results, anonymous coefficients and exact slide plotting data')
