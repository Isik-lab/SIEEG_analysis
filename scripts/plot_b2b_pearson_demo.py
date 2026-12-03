"""Diagnostic: why Pearson r is a poor score for back-to-back with a single rating.

With one rating x, stage 2 predicts the test fMRI as a + b * x_test, so its Pearson
r with the test fMRI is sign(b) * corr(x_test, y_test): a constant whose sign is
set by the EEG at each time point.

For one rating and one fMRI participant, per ROI (columns):
  top     each EEG participant (rows) x time, coloured by r: only two colours exist
          (+c and -c), so every participant's "time course" is a sequence of sign flips
  bottom  the group mean over EEG participants (the curve the analysis reports), which
          is just c * (fraction positive - fraction negative)
Input: the existing elife-revisions back-to-back outputs (data/interim/Back2Back,
column r = Pearson r on the test set). Unsmoothed, no statistics.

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
    parser.add_argument('--fmri_subj', type=int, default=1)
    parser.add_argument('--in_dir', default='data/interim/Back2Back')
    parser.add_argument('--out_dir', default='data/interim/PlotB2BPearsonDemo')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    files = sorted(glob(f'{args.in_dir}/sub-*_feature-{args.feature}.parquet'))
    df = pd.concat([pd.read_parquet(f, columns=['time', 'fmri_subj_id', 'roi_name', 'r'])
                    .assign(eeg=Path(f).name.split('_')[0]) for f in files], ignore_index=True)
    df = df[df.roi_name.isin(args.rois) & (df.fmri_subj_id == args.fmri_subj)]
    print(f'{df.eeg.nunique()} EEG participants, feature {args.feature}, fMRI participant {args.fmri_subj}')

    n = len(args.rois)
    fig = plt.figure(figsize=(5.4 * n, 6.4))
    gs = fig.add_gridspec(2, 3 * n, height_ratios=[2.2, 1], width_ratios=[1, 0.03, 0.12] * n,
                          hspace=0.12, wspace=0.05)
    for j, roi in enumerate(args.rois):
        wide = df[df.roi_name == roi].pivot(index='eeg', columns='time', values='r')
        t = wide.columns.to_numpy()
        c = np.abs(wide.to_numpy()).max()
        n_levels = len(np.unique(np.round(np.abs(wide.to_numpy()), 6)))  # float32 noise ~1e-9
        print(f'{roi}: |r| takes {n_levels} value(s): {c:.4f}')
        step = t[1] - t[0]
        edges = np.append(t - step / 2, t[-1] + step / 2)

        ax = fig.add_subplot(gs[0, 3 * j])
        im = ax.pcolormesh(edges, np.arange(len(wide) + 1), wide.to_numpy(), cmap='RdBu_r',
                           vmin=-c, vmax=c, shading='flat')
        ax.invert_yaxis()
        ax.set_yticks(np.arange(len(wide)) + 0.5, wide.index if j == 0 else [], fontsize=7)
        ax.set_xlim(-200, 1000)
        ax.tick_params(labelbottom=False)
        for x in (0, 500):
            ax.axvline(x, color='black', ls='--', lw=0.8)
        ax.set_title(f'{TITLES.get(roi, roi)}: Pearson $r$ is always $\\pm${c:.3f}', fontsize=11)
        if j == 0:
            ax.set_ylabel('EEG participant')
        cax = fig.add_subplot(gs[0, 3 * j + 1])
        cbar = fig.colorbar(im, cax=cax, ticks=[-c, 0, c])
        cbar.ax.set_yticklabels([f'{-c:.3f}', '0', f'+{c:.3f}'], fontsize=8)
        cbar.set_label('Pearson $r$', fontsize=9)

        ax = fig.add_subplot(gs[1, 3 * j])
        ax.plot(t, wide.mean(axis=0), color='black', lw=1.5)
        ax.axhline(0, color='grey', lw=0.8)
        ax.axhline(c, color='tab:red', lw=0.8, ls=':')
        ax.axhline(-c, color='tab:blue', lw=0.8, ls=':')
        for x in (0, 500):
            ax.axvline(x, color='grey', ls='--', lw=0.8)
        ax.set_xlim(-200, 1000)
        ax.set_ylim(-1.05 * c, 1.05 * c)
        ax.set_xlabel('Time (ms)')
        ax.spines[['top', 'right']].set_visible(False)
        if j == 0:
            ax.set_ylabel('Mean over EEG\nparticipants ($r$)')
    fig.suptitle(f'Back-to-back, single rating ({args.feature}), fMRI participant {args.fmri_subj}: '
                 'each EEG participant only flips sign over time', fontsize=12)
    out = f'{args.out_dir}/b2b_pearson_demo_{args.feature}_{"-".join(args.rois)}'
    for ext in ['png', 'pdf']:
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
    print('saved', out + '.png')


if __name__ == '__main__':
    main()
