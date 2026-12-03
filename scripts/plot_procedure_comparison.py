"""Overlay the feature-decoding time courses of two regression procedures.

Plots RAW (not chance-corrected) R^2, so that the offset caused by the train/test
difference in mean rating stays visible:
  line    group-mean raw held-out R^2 (per-participant values from the regression
          parquet files)
  band    95% bootstrap CI over participants of the raw R^2
  dashed  chance level: the group-mean permutation null (raw R^2 minus the
          chance-corrected score in the group time-course CSV from
          plot_feature_decoding.py)
No significance bars: the repeated-CV permutation null is too narrow (see the
report), so its p-values are not shown.

    python scripts/plot_procedure_comparison.py
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from plot_feature_decoding import FEATURES, TITLES, SMOOTH_WINDOW
from src.temporal import smooth

PROCEDURES = {  # label: (per-participant regression dir, group timecourse csv, colour)
    'Fixed split (current)': ('data/interim/FeatureRegression',
                              'data/interim/PlotFeatureDecoding/feature_decoding_timecourse.csv', '#222222'),
    'Repeated CV, single trials': ('data/interim/FeatureRegressionCV',
                                   'data/interim/PlotFeatureDecodingCV/feature_decoding_timecourse.csv', '#d95f02'),
}
Y_RAW = 'Held-out $R^2$ (raw)'


def raw_stats(reg_dir, csv, n_boot=5000, seed=0):
    """Group raw R^2, its bootstrap CI over participants, and the null mean,
    as a DataFrame (feature, time, raw, low, high, null_mean)."""
    files = sorted(glob(f'{reg_dir}/sub-*_features.parquet'))
    vals = []
    for f in files:
        d = pd.read_parquet(f, columns=['feature', 'time', 'value']).sort_values(['feature', 'time'])
        vals.append(d['value'].to_numpy())
    keys = d[['feature', 'time']].reset_index(drop=True)
    vals = np.stack(vals)                                           # (S, feature*time)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(files), size=(n_boot, len(files)))
    lo, hi = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5], axis=0)
    out = keys.assign(raw=vals.mean(0), low=lo, high=hi)
    g = pd.read_csv(csv)
    g['null_mean'] = g['raw_r2'] - g['score']                       # group-mean null (raw scale)
    out = out.merge(g[['feature', 'time', 'raw_r2', 'null_mean']], on=['feature', 'time'])
    if not np.allclose(out['raw'], out['raw_r2'], atol=1e-6):
        raise ValueError(f'{reg_dir}: raw R2 does not match {csv}')
    print(f'{reg_dir}: {len(files)} participants')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out_dir', '-o', default='data/interim/PlotProcedureComparison')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    dfs = {label: raw_stats(reg, csv) for label, (reg, csv, _) in PROCEDURES.items()}
    pd.concat([d.assign(procedure=k) for k, d in dfs.items()]).to_csv(
        f'{args.out_dir}/feature_procedure_comparison_raw.csv', index=False)
    sns.set_context('paper')
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 8), sharex=True, sharey=True)
    for ax, feature, title in zip(axes.ravel(), FEATURES, TITLES):
        for label, (_, _, color) in PROCEDURES.items():
            d = dfs[label]
            d = d[d.feature == feature].sort_values('time')
            t = d.time.to_numpy()
            s = {k: smooth(d[k].to_numpy(), window_size=SMOOTH_WINDOW) for k in ['raw', 'low', 'high', 'null_mean']}
            ax.fill_between(t, s['low'], s['high'], color=color, alpha=0.15, linewidth=0)
            ax.plot(t, s['raw'], color=color, linewidth=1.3)
            ax.plot(t, s['null_mean'], color=color, linewidth=1.0, linestyle=(0, (3, 2)), alpha=0.9)
        ax.set_title(title)
        ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
        for x in (0, 500):
            ax.axvline(x, color='grey', linestyle='--', linewidth=0.8, zorder=0)
        ax.set_xlim(-200, 1000)
        ax.spines[['right', 'top']].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(Y_RAW)
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    handles = [Line2D([0], [0], color=c, lw=2) for _, _, c in PROCEDURES.values()]
    handles.append(Line2D([0], [0], color='grey', lw=1, linestyle=(0, (3, 2))))
    fig.legend(handles, list(PROCEDURES) + ['chance (null mean), dashed'],
               loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{args.out_dir}/feature_procedure_comparison.{ext}', dpi=300)
    print(f'saved {args.out_dir}/feature_procedure_comparison.{{pdf,png}}')


if __name__ == '__main__':
    main()
