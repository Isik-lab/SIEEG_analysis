"""Compare EEG -> fMRI ROI decoding between the original (fracridge) and the
revised (GLMsingle) ROIs, scored with Pearson r and R^2.

Inputs: data/interim/ROIComparison/{fracridge,glmsingle}_{pearsonr,r2_score}/sub-XX_rois.parquet
(fmri_regression.py, manuscript-era code, --n_perm 0).

  - each EEG participant's score is averaged over the fMRI participants
  - R^2 only: baseline shift, subtracting each EEG participant's mean pre-stimulus
    (time < 0) R^2 for that ROI (not the permutation null mean)
  - line: mean over EEG participants; band: +/- 1 SEM over EEG participants
  - centered 11-sample moving average for plotting (src.temporal.smooth, as in the
    revision figures; the statistics are on unsmoothed data)
No permutation tests or bootstraps.

Layout: one row per ROI; left Pearson r, right R^2; original and revised overlaid.

    python scripts/plot_roi_comparison.py
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.temporal import smooth

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ROI_TITLES = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
ROI_SETS = {'fracridge': ('Original ROIs (fracridge)', '#888888'),
            'glmsingle': ('Revised ROIs (GLMsingle)', '#338ea7')}
SCORES = {'pearsonr': 'Prediction ($r$)', 'r2_score': '$R^2$ (pre-stim baseline)'}
SMOOTH_WINDOW = 11


def load(in_dir, roi_set, score):
    """(EEG participant, ROI, time) array, averaged over fMRI participants."""
    files = sorted(glob(f'{in_dir}/{roi_set}_{score}/sub-*_rois.parquet'))
    if not files:
        raise FileNotFoundError(f'no files in {in_dir}/{roi_set}_{score}')
    arrays, times = [], None
    for f in files:
        df = pd.read_parquet(f, columns=['time', 'fmri_subj_id', 'roi_name', 'value'])
        mean = df[df.roi_name.isin(ROIS)].groupby(['roi_name', 'time'])['value'].mean()
        t = np.sort(df.time.unique())
        mean = mean.reindex(pd.MultiIndex.from_product([ROIS, t]))
        if mean.isna().any():
            raise ValueError(f'{f}: missing ROIs or time points')
        if times is None:
            times = t
        elif not np.array_equal(times, t):
            raise ValueError(f'{f}: time points differ from the other files')
        arrays.append(mean.to_numpy().reshape(len(ROIS), len(t)))
    values = np.stack(arrays)
    if score == 'r2_score':
        values = values - values[:, :, times < 0].mean(axis=2, keepdims=True)
    print(f'{roi_set} {score}: {len(files)} EEG participants')
    return values, times


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--in_dir', default='data/interim/ROIComparison/touchstone')
    parser.add_argument('--out_dir', default='data/interim/PlotROIComparison')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(ROIS), 2, figsize=(7.5, 10), sharex=True, sharey='col')
    rows = []
    for icol, (score, ylabel) in enumerate(SCORES.items()):
        for roi_set, (label, color) in ROI_SETS.items():
            values, times = load(args.in_dir, roi_set, score)
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
            for iroi, roi in enumerate(ROIS):
                m = smooth(mean[iroi], window_size=SMOOTH_WINDOW)
                s = smooth(sem[iroi], window_size=SMOOTH_WINDOW)
                ax = axes[iroi, icol]
                ax.fill_between(times, m - s, m + s, color=color, alpha=0.25, edgecolor=None)
                ax.plot(times, m, color=color, linewidth=1.5)
                rows.append(pd.DataFrame({'score': score, 'roi_set': roi_set, 'roi_name': roi,
                                          'time': times, 'mean': mean[iroi], 'sem': sem[iroi],
                                          'n_eeg': len(values)}))
        for iroi, title in enumerate(ROI_TITLES):
            ax = axes[iroi, icol]
            ax.axvline(0, color='grey', linestyle='dashed', linewidth=1, zorder=0)
            ax.axvline(500, color='grey', linestyle='dashed', linewidth=1, zorder=0)
            ax.axhline(0, color='grey', linewidth=1, zorder=0)
            ax.set_xlim([-200, 1000])
            ax.spines[['right', 'top']].set_visible(False)
            ax.set_title(f'{title}: {"Pearson" if score == "pearsonr" else "R$^2$"}', fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
        axes[-1, icol].set_xlabel('Time (ms)')
    handles = [Line2D([0], [0], color=c, lw=2) for _, c in ROI_SETS.values()]
    fig.legend(handles, [l for l, _ in ROI_SETS.values()], loc='upper center', ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{args.out_dir}/roi_comparison.{ext}', dpi=200)
    pd.concat(rows).to_csv(f'{args.out_dir}/roi_comparison_timecourse.csv', index=False)
    print(f'Saved {args.out_dir}/roi_comparison.pdf')


if __name__ == '__main__':
    main()
