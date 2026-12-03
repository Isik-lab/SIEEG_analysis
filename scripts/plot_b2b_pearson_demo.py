"""Diagnostic: why Pearson r is a poor score for back-to-back with a single rating.

With one rating x, stage 2 predicts the test fMRI as a + b * x_test, so its Pearson
r with the test fMRI is sign(b) * corr(x_test, y_test): a constant whose sign is
set by the EEG at each time point. This plots, for one rating and two ROIs, every
EEG participant's raw r time course (no smoothing, no statistics) and the group mean:
  left   one fMRI participant: each EEG participant's curve jumps between +c and -c
  right  averaged over the fMRI participants (what enters the group analysis)

Input: the existing elife-revisions back-to-back outputs (data/interim/Back2Back,
column r = Pearson r on the test set).

    python scripts/plot_b2b_pearson_demo.py --feature expanse --rois EBA pSTS
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TITLES = {'EVC': 'EVC', 'MT': 'MT', 'LOC': 'LOC', 'EBA': 'EBA', 'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--feature', default='expanse')
    parser.add_argument('--rois', nargs='+', default=['EBA', 'pSTS'])
    parser.add_argument('--fmri_subj', type=int, default=1, help='fMRI participant for the left column')
    parser.add_argument('--highlight', default='sub-10', help='EEG participant drawn in colour')
    parser.add_argument('--in_dir', default='data/interim/Back2Back')
    parser.add_argument('--out_dir', default='data/interim/PlotB2BPearsonDemo')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    files = sorted(glob(f'{args.in_dir}/sub-*_feature-{args.feature}.parquet'))
    df = pd.concat([pd.read_parquet(f, columns=['time', 'fmri_subj_id', 'roi_name', 'r'])
                    .assign(eeg=Path(f).name.split('_')[0]) for f in files], ignore_index=True)
    df = df[df.roi_name.isin(args.rois)]
    print(f'{df.eeg.nunique()} EEG participants, feature {args.feature}')

    fig, axes = plt.subplots(len(args.rois), 2, figsize=(9, 3.0 * len(args.rois)),
                             sharex=True, squeeze=False)
    for i, roi in enumerate(args.rois):
        d = df[df.roi_name == roi]
        one = d[d.fmri_subj_id == args.fmri_subj].pivot(index='time', columns='eeg', values='r')
        avg = d.groupby(['time', 'eeg']).r.mean().unstack()
        for j, (wide, label) in enumerate([(one, f'fMRI participant {args.fmri_subj}'),
                                           (avg, 'mean over fMRI participants')]):
            ax = axes[i, j]
            ax.plot(wide.index, wide.to_numpy(), color='grey', lw=0.5, alpha=0.25)
            ax.plot(wide.index, wide[args.highlight], color='tab:orange', lw=1.0)
            ax.plot(wide.index, wide.mean(axis=1), color='black', lw=2)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(0, color='grey', ls='--', lw=0.8)
            ax.axvline(500, color='grey', ls='--', lw=0.8)
            ax.set_xlim(-200, 1000)
            ax.set_title(f'{TITLES.get(roi, roi)}: {label}', fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
            if j == 0:
                ax.set_ylabel('Pearson $r$ (test set)')
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.suptitle(f'Back-to-back, rating: {args.feature}. Grey: each EEG participant; '
                 f'orange: {args.highlight}; black: mean over EEG participants',
                 fontsize=11)
    fig.tight_layout()
    out = f'{args.out_dir}/b2b_pearson_demo_{args.feature}_{"-".join(args.rois)}'
    for ext in ['png', 'pdf']:
        fig.savefig(f'{out}.{ext}', dpi=200)
    print('saved', out + '.png')


if __name__ == '__main__':
    main()
