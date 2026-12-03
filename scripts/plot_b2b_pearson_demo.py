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
    df_all = df[df.roi_name.isin(args.rois)]
    df = df_all[df_all.fmri_subj_id == args.fmri_subj]
    print(f'{df.eeg.nunique()} EEG participants, feature {args.feature}, fMRI participant {args.fmri_subj}')

    n = len(args.rois)
    fmris = sorted(df_all.fmri_subj_id.unique())
    nl = len(fmris) + 1
    fig = plt.figure(figsize=(5.4 * n, 4.2 + 1.35 * nl))
    gs = fig.add_gridspec(1 + nl, 3 * n, height_ratios=[2.6] + [1] * nl,
                          width_ratios=[1, 0.03, 0.12] * n, hspace=0.35, wspace=0.05)
    for j, roi in enumerate(args.rois):
        wide = df[df.roi_name == roi].pivot(index='eeg', columns='time', values='r')
        t = wide.columns.to_numpy()
        c = np.abs(wide.to_numpy()).max()
        n_levels = len(np.unique(np.round(np.abs(wide.to_numpy()), 6)))  # float32 noise ~1e-9
        print(f'{roi}: |r| takes {n_levels} value(s): {c:.4f}')
        step = t[1] - t[0]
        edges = np.append(t - step / 2, t[-1] + step / 2)

        # top: fMRI participant 1, each EEG participant x time (only two colours)
        ax = fig.add_subplot(gs[0, 3 * j])
        im = ax.pcolormesh(edges, np.arange(len(wide) + 1), wide.to_numpy(), cmap='RdBu_r',
                           vmin=-c, vmax=c, shading='flat')
        ax.invert_yaxis()
        ax.set_yticks(np.arange(len(wide)) + 0.5, wide.index if j == 0 else [], fontsize=7)
        ax.set_xlim(-200, 1000)
        ax.tick_params(labelbottom=False)
        for x in (0, 500):
            ax.axvline(x, color='black', ls='--', lw=0.8)
        ax.set_title(f'{TITLES.get(roi, roi)}, fMRI participant {args.fmri_subj}: '
                     f'$r$ is always $\\pm${c:.3f}', fontsize=11)
        if j == 0:
            ax.set_ylabel('EEG participant')
        cbar = fig.colorbar(im, cax=fig.add_subplot(gs[0, 3 * j + 1]), ticks=[-c, 0, c])
        cbar.ax.set_yticklabels([f'{-c:.3f}', '0', f'+{c:.3f}'], fontsize=8)
        cbar.set_label('Pearson $r$', fontsize=9)

        # below: mean over EEG participants for each fMRI participant, then their average
        d = df_all[df_all.roi_name == roi]
        per_fmri = d.groupby(['fmri_subj_id', 'time']).r.mean().unstack()   # mean over EEG
        c_k = d.assign(a=d.r.abs()).groupby('fmri_subj_id').a.max()
        ylim = 1.08 * c_k.max()
        rows = [(f'fMRI participant {k}: mean over EEG participants (bounds $\\pm${c_k[k]:.3f})',
                 per_fmri.loc[k], c_k[k], 'black') for k in fmris]
        rows.append(('Average over fMRI participants (the reported curve)',
                     per_fmri.mean(axis=0), None, 'tab:purple'))
        for i, (title, y, ck, colour) in enumerate(rows):
            ax = fig.add_subplot(gs[1 + i, 3 * j])
            ax.plot(t, y, color=colour, lw=1.3)
            ax.axhline(0, color='grey', lw=0.8)
            if ck is not None:
                ax.axhline(ck, color='tab:red', lw=0.8, ls=':')
                ax.axhline(-ck, color='tab:blue', lw=0.8, ls=':')
            for x in (0, 500):
                ax.axvline(x, color='grey', ls='--', lw=0.8)
            ax.set_xlim(-200, 1000)
            ax.set_ylim(-ylim, ylim)
            ax.set_title(title, fontsize=9)
            ax.spines[['top', 'right']].set_visible(False)
            if i < nl - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Time (ms)')
            if j == 0:
                ax.set_ylabel('$r$')
    fig.suptitle(f'Back-to-back, single rating ({args.feature}): each EEG participant only flips '
                 'sign over time', fontsize=12)
    out = f'{args.out_dir}/b2b_pearson_demo_{args.feature}_{"-".join(args.rois)}'
    for ext in ['png', 'pdf']:
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
    print('saved', out + '.png')


if __name__ == '__main__':
    main()
