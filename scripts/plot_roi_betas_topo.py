"""Topographic maps of the EEG -> fMRI ROI decoding weights (scripts/roi_betas.py),
averaged over fMRI participants within each EEG participant and then over EEG
participants, in time bins. Same layout and conventions as
plot_feature_betas_topo.py: activation patterns (channel correlation with the
decoded signal) and ridge weights, one symmetric diverging scale per ROI row, and
a frame when the ROI decoding (plot_roi_decoding.py) is significant at more than
half of the time points in the window.
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

from plot_feature_betas_topo import bin_values, significant_bins, plot_grid
from plot_reliability_topo import make_info, head_sphere
from plot_roi_decoding import ROIS, ROI_TITLES

CAPTION = ('Framed: EEG decoding of that ROI significant at more than half '
           'of the time points in the window (cluster-corrected, one-tailed p < .05)')


def load_betas(beta_dir, rois):
    out = []
    for f in sorted(glob(f'{beta_dir}/*_roi_betas.parquet')):
        df = pd.read_parquet(f, columns=['time', 'channel', 'roi_name', 'beta', 'pattern'])
        df = df[df.roi_name.isin(rois)]
        out.append(df.groupby(['time', 'roi_name', 'channel'], as_index=False)[['beta', 'pattern']].mean())
    print(f'Loaded {len(out)} EEG participants')
    df = pd.concat(out, ignore_index=True)
    df = df.groupby(['time', 'roi_name', 'channel'], as_index=False)[['beta', 'pattern']].mean()
    return df.rename(columns={'roi_name': 'feature'})  # the shared helpers group by 'feature'


def main():
    parser = argparse.ArgumentParser(description='Topomaps of the EEG -> fMRI ROI decoding weights')
    parser.add_argument('--beta_dir', '-b', type=str, default='data/interim/ROIBetas')
    parser.add_argument('--vhdr', type=str, default='data/raw/SIdyads_EEG/sub-01/sub-01.vhdr')
    parser.add_argument('--decoding_csv', type=str,
                        default='data/interim/PlotROIDecoding/roi_decoding_timecourse.csv')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotROIBetas')
    parser.add_argument('--bin_size', type=float, default=50)
    parser.add_argument('--bin_range', type=float, nargs=2, default=[100, 500])
    args = parser.parse_args()
    edges = np.arange(args.bin_range[0], args.bin_range[1] + args.bin_size, args.bin_size)
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    df = load_betas(args.beta_dir, ROIS)
    channels = sorted(df.channel.unique())
    info, radius = make_info(channels, args.vhdr)
    sphere = head_sphere(info, radius)
    binned = bin_values(df, edges)
    binned.rename(columns={'feature': 'roi_name'}).to_csv(f'{args.out_dir}/roi_betas_binned.csv', index=False)
    sig = significant_bins(pd.read_csv(args.decoding_csv).rename(columns={'roi_name': 'feature'}), edges)
    sig.rename(columns={'feature': 'roi_name'}).to_csv(f'{args.out_dir}/roi_betas_significant_windows.csv',
                                                       index=False)
    for quantity in ['pattern', 'beta']:
        plot_grid(f'{args.out_dir}/roi_{quantity}_topo.pdf', binned, quantity, ROIS, ROI_TITLES,
                  channels, info, sphere, edges, sig, caption=CAPTION)
    print('finished')


if __name__ == '__main__':
    main()
