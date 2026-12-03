"""Group ROI-decoding results for selected ROIs from two ROI definitions, overlaid
(default: MT and EBA, original fracridge vs revised GLMsingle ROIs).

Same statistics as plot_roi_decoding.py, separately for each ROI definition:
  chance  each EEG participant's refit permutation-null mean
  score   chance-corrected Pearson r, averaged over fMRI then EEG participants
  CI      95% bootstrap over EEG participants (10,000 resamples)
  test    one-tailed sign-flip test over EEG participants (10,000 flips),
          cluster-corrected over time; bars below the curves, onset in ms

    python scripts/plot_roi_set_comparison.py
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import ndimage

from plot_roi_decoding import load_roi_arrays, load_timecourse, SMOOTH_WINDOW
from src.temporal import smooth

SETS = [  # (label, regression dir, colour)
    ('Original ROIs (fracridge)', 'data/interim/fMRIRegressionTS', '#888888'),
    ('Revised ROIs (GLMsingle)', 'data/interim/fMRIRegressionTS_glmsingle_MT-EBA', '#338ea7'),
]
TITLES = {'MT': 'MT', 'EBA': 'EBA', 'EVC': 'EVC', 'LOC': 'LOC', 'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--rois', nargs='+', default=['MT', 'EBA'])
    parser.add_argument('--out_dir', default='data/interim/PlotROISetComparison')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    stats = []
    for label, reg_dir, _ in SETS:
        values, null_means, rois, times = load_roi_arrays(glob(f'{reg_dir}/sub-*_rois.parquet'))
        keep = np.isin(rois, args.rois)
        df = load_timecourse(values[:, keep], null_means[:, keep], rois[keep], times)
        stats.append(df.assign(roi_set=label, n_eeg=values.shape[0]))
    stats = pd.concat(stats, ignore_index=True)
    stats.to_csv(f'{args.out_dir}/roi_set_comparison_timecourse.csv', index=False)

    fig, axes = plt.subplots(1, len(args.rois), figsize=(3.6 * len(args.rois), 3), sharey=True)
    axes = np.atleast_1d(axes)
    ymin = min(-0.05, stats['low_ci'].min() - 0.06)
    for ax, roi in zip(axes, args.rois):
        for k, (label, _, color) in enumerate(SETS):
            d = stats[(stats.roi_name == roi) & (stats.roi_set == label)].sort_values('time')
            t = d['time'].to_numpy()
            ax.fill_between(t, smooth(d['low_ci'].to_numpy(), SMOOTH_WINDOW),
                            smooth(d['high_ci'].to_numpy(), SMOOTH_WINDOW),
                            color=color, alpha=0.25, edgecolor=None)
            ax.plot(t, smooth(d['score'].to_numpy(), SMOOTH_WINDOW), color=color, lw=1.5)
            lab, n = ndimage.label(d['p'].to_numpy() < 0.05)
            y = ymin + 0.02 + 0.02 * k
            for i in range(1, n + 1):
                ct = t[lab == i]
                ax.hlines(y, ct.min(), ct.max(), color=color, lw=2)
                if i == 1:
                    ax.text(ct.min(), y + 0.004, f'{ct.min():.0f} ms', fontsize=6, color=color)
        ax.axvline(0, color='grey', ls='--', lw=1, zorder=0)
        ax.axvline(500, color='grey', ls='--', lw=1, zorder=0)
        ax.axhline(0, color='grey', lw=1, zorder=0)
        ax.set_xlim(-200, 1000)
        ax.set_ylim(ymin, stats['high_ci'].max() + 0.03)  # shared y: fit every band
        ax.set_title(TITLES.get(roi, roi))
        ax.set_xlabel('Time (ms)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Prediction ($r$, chance-corrected)')
    fig.legend([Line2D([0], [0], color=c, lw=2) for _, _, c in SETS], [l for l, _, _ in SETS],
               loc='upper center', ncol=len(SETS), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{args.out_dir}/roi_set_comparison_{"-".join(args.rois)}.{ext}', dpi=200)
    print(f'saved {args.out_dir}/roi_set_comparison_{"-".join(args.rois)}.pdf')


if __name__ == '__main__':
    main()
