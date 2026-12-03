"""Topographic maps of the EEG -> fMRI ROI decoding weights (scripts/roi_betas.py,
touchstone fit), averaged over fMRI participants within each EEG participant and
then over EEG participants, in time bins.

Two figures, one per quantity:
  pattern  activation patterns (Haufe et al., 2014, NeuroImage 87:96-110) with a
           unit-variance decoded signal: each channel's correlation with the
           decoded signal. These can be read as where the decoded signal is.
  beta     ridge decoding weights (z-scored EEG -> z-scored ROI response). Weights
           of a backward model also carry noise suppression, so they do not show
           where the signal is.

Each row (ROI) has its own symmetric diverging colour scale centred on 0. A map is
framed when the ROI decoding (plot_roi_decoding.py, cluster-corrected sign-flip
test) is significant at more than half of the time points in the window.

Ported from elife-revisions (plot_roi_betas_topo.py with the helpers of
plot_feature_betas_topo.py, which is not on this branch).
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from plot_reliability_topo import make_info, head_sphere

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ROI_TITLES = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
LABELS = {'beta': 'Ridge weight', 'pattern': 'Activation pattern ($r$)'}
CBAR_LABELS = {'beta': 'Ridge weight', 'pattern': 'Correlation of each channel with the predicted ROI response ($r$)'}  # one per row's colour bar
FONT = {'title': 13, 'row': 13, 'tick': 10, 'suptitle': 15, 'note': 11}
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
    return df.groupby(['time', 'roi_name', 'channel'], as_index=False)[['beta', 'pattern']].mean()


def bin_values(df, edges):
    """Average over time within [lo, hi) bins -> DataFrame (roi_name, bin_start, channel)."""
    df = df[(df.time >= edges[0]) & (df.time < edges[-1])].copy()
    df['bin_start'] = edges[:-1][np.digitize(df.time, edges[1:-1])]
    return df.groupby(['roi_name', 'bin_start', 'channel'], as_index=False)[['beta', 'pattern']].mean()


def significant_bins(decoding, edges, alpha=0.05):
    """Fraction of time points with p < alpha in each [lo, hi) bin, per ROI
    (significant = frac_sig > 0.5)."""
    d = decoding[(decoding.time >= edges[0]) & (decoding.time < edges[-1])].copy()
    d['bin_start'] = edges[:-1][np.digitize(d.time, edges[1:-1])]
    out = (d.assign(sig=d.p < alpha).groupby(['roi_name', 'bin_start'], as_index=False)['sig']
           .mean().rename(columns={'sig': 'frac_sig'}))
    out['significant'] = out.frac_sig > 0.5
    return out


def plot_grid(out_file, binned, quantity, rois, titles, channels, info, sphere, edges, sig=None,
              caption=None):
    n_rows, n_cols = len(rois), len(edges) - 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.55 * n_cols + 2.6, 1.6 * n_rows + 1.0),
                             dpi=300, squeeze=False)
    height = fig.get_figheight()
    fig.subplots_adjust(top=1 - 0.8 / height, bottom=0.45 / height)
    cbars = []
    for i, roi in enumerate(rois):
        rdf = binned[binned.roi_name == roi]
        maps = [rdf[rdf.bin_start == lo].set_index('channel').loc[channels, quantity].to_numpy()
                for lo in edges[:-1]]
        vmax = np.nanmax(np.abs(maps))
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            ax = axes[i, j]
            im, _ = mne.viz.plot_topomap(maps[j], info, axes=ax, show=False, sphere=sphere,
                                         cmap='RdBu_r', vlim=(-vmax, vmax), contours=0,
                                         sensors=False, outlines='head')
            if i == 0:
                ax.set_title(f'{lo:.0f}–{hi:.0f}', fontsize=FONT['title'])
            if sig is not None:
                row = sig[(sig.roi_name == roi) & (sig.bin_start == lo)]
                if len(row) and bool(row.significant.iloc[0]):
                    ax.add_patch(Rectangle((-0.04, -0.04), 1.08, 1.08, transform=ax.transAxes,
                                           fill=False, edgecolor='black', linewidth=2.2,
                                           clip_on=False, zorder=10))
        axes[i, 0].text(-0.12, 0.5, titles[i], transform=axes[i, 0].transAxes,
                        ha='right', va='center', fontsize=FONT['row'])
        cbar = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.02, pad=0.015)
        cbar.ax.tick_params(labelsize=FONT['tick'])
        cbars.append(cbar)
    # One label for all the colour bars, reading top to bottom, beside the middle of the column
    top, bottom = cbars[0].ax.get_position(), cbars[-1].ax.get_position()
    fig.text(top.x1 + 0.045, (top.y1 + bottom.y0) / 2, CBAR_LABELS[quantity], rotation=270,
             ha='center', va='center', fontsize=FONT['row'])
    # No title or note on the figure: the manuscript caption explains it
    if caption:
        fig.text(0.5, 0.2 / fig.get_figheight(), caption, ha='center', va='top', fontsize=FONT['note'])
    fig.savefig(out_file, bbox_inches='tight')
    fig.savefig(Path(out_file).with_suffix('.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Topomaps of the EEG -> fMRI ROI decoding weights')
    parser.add_argument('--beta_dir', '-b', type=str, default='data/interim/ROIBetasTS')
    parser.add_argument('--vhdr', type=str, default='data/raw/SIdyads_EEG/sub-01/sub-01.vhdr')
    parser.add_argument('--decoding_csv', type=str,
                        default='data/interim/PlotROIDecodingTS/roi_decoding_timecourse.csv')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotROIBetasTS')
    parser.add_argument('--bin_size', type=float, default=50)
    parser.add_argument('--bin_range', type=float, nargs=2, default=[0, 500])
    args = parser.parse_args()
    edges = np.arange(args.bin_range[0], args.bin_range[1] + args.bin_size, args.bin_size)
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    df = load_betas(args.beta_dir, ROIS)
    channels = sorted(df.channel.unique())
    info, radius = make_info(channels, args.vhdr)
    sphere = head_sphere(info, radius)
    binned = bin_values(df, edges)
    binned.to_csv(f'{args.out_dir}/roi_betas_binned.csv', index=False)
    sig = significant_bins(pd.read_csv(args.decoding_csv), edges)
    sig.to_csv(f'{args.out_dir}/roi_betas_significant_windows.csv', index=False)
    for quantity in ['pattern', 'beta']:
        plot_grid(f'{args.out_dir}/roi_{quantity}_topo.pdf', binned, quantity, ROIS, ROI_TITLES,
                  channels, info, sphere, edges, sig)
    print('finished')


if __name__ == '__main__':
    main()
