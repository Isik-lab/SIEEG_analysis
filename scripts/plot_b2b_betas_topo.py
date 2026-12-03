"""Topographic maps of the back-to-back channel patterns (saved by scripts/back_to_back.py
to <sub>_feature-<feature>_b2b_betas.parquet):
for each ROI, one row per feature, in time bins. Patterns are averaged over fMRI
participants within each EEG participant, then over EEG participants. Same
layout and conventions as plot_feature_betas_topo.py and plot_roi_betas_topo.py:
one symmetric diverging scale per row, and a frame when the back-to-back result
for that feature and ROI (plot_back2back.py) is significant at more than half of
the time points in the window.
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

from plot_feature_betas_topo import significant_bins, plot_grid
from plot_reliability_topo import make_info, head_sphere
from plot_roi_decoding import ROIS, ROI_TITLES
from plot_back2back import FEATURES, FEATURE_TITLES

CAPTION = ('Framed: back-to-back result for that feature significant at more than half '
           'of the time points in the window (cluster-corrected, one-tailed p < .05)')


def load_patterns(pattern_dir, rois):
    """Mean over fMRI participants within each EEG participant, then over EEG
    participants. Files may hold one feature or several; each (EEG participant,
    feature) is counted once."""
    keys = ['time', 'roi_name', 'feature', 'channel']
    out = []
    for f in sorted(glob(f'{pattern_dir}/sub-*_b2b_betas.parquet')):
        df = pd.read_parquet(f, columns=keys + ['pattern'])
        df = df[df.roi_name.isin(rois)]
        df = df.groupby(keys, as_index=False)['pattern'].mean()
        out.append(df.assign(subject=Path(f).name.split('_')[0]))
    df = pd.concat(out, ignore_index=True).drop_duplicates(['subject'] + keys)
    n = df.groupby('feature').subject.nunique()
    print(f'EEG participants per feature: {n.to_dict()}')
    return df.groupby(keys, as_index=False)['pattern'].mean()


def bin_patterns(df, edges):
    """Average over time within [lo, hi) bins."""
    df = df[(df.time >= edges[0]) & (df.time < edges[-1])].copy()
    df['bin_start'] = edges[:-1][np.digitize(df.time, edges[1:-1])]
    return df.groupby(['roi_name', 'feature', 'bin_start', 'channel'], as_index=False)['pattern'].mean()


def main():
    parser = argparse.ArgumentParser(description='Topomaps of the back-to-back channel patterns')
    parser.add_argument('--pattern_dir', '-b', type=str, default='data/interim/B2BBetas')
    parser.add_argument('--vhdr', type=str, default='data/raw/SIdyads_EEG/sub-01/sub-01.vhdr')
    parser.add_argument('--b2b_csv', type=str,
                        default='data/interim/PlotBack2Back/joint_decoding_timecourse.csv',
                        help='group back-to-back statistics (plot_back2back.py) used to mark maps')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotB2BBetas')
    parser.add_argument('--bin_size', type=float, default=50)
    parser.add_argument('--bin_range', type=float, nargs=2, default=[100, 500])
    args = parser.parse_args()
    edges = np.arange(args.bin_range[0], args.bin_range[1] + args.bin_size, args.bin_size)
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    df = load_patterns(args.pattern_dir, ROIS)
    channels = sorted(df.channel.unique())
    info, radius = make_info(channels, args.vhdr)
    sphere = head_sphere(info, radius)
    binned = bin_patterns(df, edges)
    binned.to_csv(f'{args.out_dir}/b2b_patterns_binned.csv', index=False)

    stats = pd.read_csv(args.b2b_csv) if Path(args.b2b_csv).is_file() else None
    if stats is None:
        print(f'No back-to-back results at {args.b2b_csv}; maps are not marked')
    present = [f for f in FEATURES if f in set(binned.feature)]
    titles = [t for f, t in zip(FEATURES, FEATURE_TITLES) if f in present]
    sig_all = []
    for roi, roi_title in zip(ROIS, ROI_TITLES):
        rdf = binned[binned.roi_name == roi].drop(columns='roi_name')
        sig = None
        if stats is not None:
            sig = significant_bins(stats[stats.roi_name == roi], edges)
            sig_all.append(sig.assign(roi_name=roi))
        plot_grid(f'{args.out_dir}/b2b_pattern_topo_{roi}.pdf', rdf, 'pattern', present, titles,
                  channels, info, sphere, edges, sig, caption=f'{roi_title}. {CAPTION}')
    if sig_all:
        pd.concat(sig_all, ignore_index=True).to_csv(f'{args.out_dir}/b2b_patterns_significant_windows.csv',
                                                     index=False)
    print('finished')


if __name__ == '__main__':
    main()
