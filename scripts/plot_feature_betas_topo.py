"""Topographic maps of the feature-decoding weights (scripts/feature_betas.py),
averaged over participants, in time bins.

Two figures per feature set, one per quantity:
  pattern  activation patterns (Haufe et al., 2014, NeuroImage 87:96-110) with a
           unit-variance decoded signal: each channel's correlation with the
           decoded signal. These can be read as where the decoded signal is.
  beta     ridge decoding weights (z-scored EEG -> z-scored rating). Weights of a
           backward model also carry noise suppression, so they do not show where
           the feature is represented.

Each row (feature) has its own symmetric diverging colour scale centered on 0.
A map is framed when most of its time window is significant in the decoding
analysis (cluster-corrected p < .05 at more than half of the time points,
from plot_feature_decoding.py).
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

FEATURES = ['expanse', 'object', 'agent_distance', 'facingness',
            'joint_action', 'communication', 'valence', 'arousal']
TITLES = ['spatial expanse', 'object directedness', 'agent distance', 'facingness',
          'joint action', 'communication', 'valence', 'arousal']
SEPARATE = (['communication_500ms'], ['communication\n(500 ms ratings)'])
LABELS = {'beta': 'Ridge weight', 'pattern': 'Activation pattern ($r$)'}
FONT = {'title': 13, 'row': 13, 'tick': 10, 'suptitle': 15, 'note': 11}


def load_betas(beta_dir):
    files = sorted(glob(f'{beta_dir}/*_feature_betas.parquet'))
    df = pd.concat([pd.read_parquet(f, columns=['time', 'channel', 'feature', 'beta', 'pattern'])
                    .assign(subject=Path(f).name.split('_')[0]) for f in files], ignore_index=True)
    print(f'Loaded {df.subject.nunique()} participants, {df.channel.nunique()} channels, '
          f'{df.feature.nunique()} features')
    return df.groupby(['time', 'feature', 'channel'], as_index=False)[['beta', 'pattern']].mean()


def bin_values(df, edges):
    """Average over time within [lo, hi) bins -> DataFrame (feature, bin_start, channel)."""
    df = df[(df.time >= edges[0]) & (df.time < edges[-1])].copy()
    df['bin_start'] = edges[:-1][np.digitize(df.time, edges[1:-1])]
    return df.groupby(['feature', 'bin_start', 'channel'], as_index=False)[['beta', 'pattern']].mean()


def significant_bins(decoding_csv, edges, alpha=0.05):
    """Fraction of time points with p < alpha in each [lo, hi) bin, per feature.
    Returns a DataFrame (feature, bin_start, frac_sig, significant = frac_sig > 0.5)."""
    d = decoding_csv.copy() if isinstance(decoding_csv, pd.DataFrame) else pd.read_csv(decoding_csv)
    d = d[(d.time >= edges[0]) & (d.time < edges[-1])].copy()
    d['bin_start'] = edges[:-1][np.digitize(d.time, edges[1:-1])]
    out = (d.assign(sig=d.p < alpha).groupby(['feature', 'bin_start'], as_index=False)['sig']
           .mean().rename(columns={'sig': 'frac_sig'}))
    out['significant'] = out.frac_sig > 0.5
    return out


CAPTION = ('Framed: decoding of that feature significant at more than half '
           'of the time points in the window (cluster-corrected, one-tailed p < .05)')


def plot_grid(out_file, binned, quantity, features, titles, channels, info, sphere, edges, sig=None,
              caption=CAPTION):
    n_rows, n_cols = len(features), len(edges) - 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.55 * n_cols + 2.6, 1.6 * n_rows + 1.0),
                             dpi=300, squeeze=False)
    # Thin top/bottom margins: the title and the caption sit just outside the maps
    height = fig.get_figheight()
    fig.subplots_adjust(top=1 - 0.8 / height, bottom=0.45 / height)
    for i, feature in enumerate(features):
        fdf = binned[binned.feature == feature]
        maps = [fdf[fdf.bin_start == lo].set_index('channel').loc[channels, quantity].to_numpy()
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
                row = sig[(sig.feature == feature) & (sig.bin_start == lo)]
                if len(row) and bool(row.significant.iloc[0]):
                    ax.add_patch(Rectangle((-0.04, -0.04), 1.08, 1.08, transform=ax.transAxes,
                                           fill=False, edgecolor='black', linewidth=2.2,
                                           clip_on=False, zorder=10))
        axes[i, 0].text(-0.12, 0.5, titles[i], transform=axes[i, 0].transAxes,
                        ha='right', va='center', fontsize=FONT['row'])
        cbar = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.02, pad=0.015)
        cbar.ax.tick_params(labelsize=FONT['tick'])
    fig.suptitle(f'{LABELS[quantity]}, mean over participants (time windows in ms)',
                 fontsize=FONT['suptitle'], y=1 - 0.15 / fig.get_figheight(), va='top')
    if sig is not None:
        fig.text(0.5, 0.2 / fig.get_figheight(), caption, ha='center', va='top', fontsize=FONT['note'])
    fig.savefig(out_file, bbox_inches='tight')
    fig.savefig(Path(out_file).with_suffix('.png'), bbox_inches='tight', dpi=150)  # for the HTML report
    plt.close(fig)


class PlotFeatureBetasTopo:
    def __init__(self, args):
        self.beta_dir = args.beta_dir
        self.vhdr = args.vhdr
        self.out_dir = args.out_dir
        self.decoding_csv = args.decoding_csv
        self.edges = np.arange(args.bin_range[0], args.bin_range[1] + args.bin_size, args.bin_size)
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        print(vars(self))

    def run(self):
        df = load_betas(self.beta_dir)
        channels = sorted(df.channel.unique())
        info, radius = make_info(channels, self.vhdr)
        sphere = head_sphere(info, radius)
        binned = bin_values(df, self.edges)
        binned.to_csv(f'{self.out_dir}/feature_betas_binned.csv', index=False)
        sig = None
        if self.decoding_csv and Path(self.decoding_csv).is_file():
            sig = significant_bins(self.decoding_csv, self.edges)
            sig.to_csv(f'{self.out_dir}/feature_betas_significant_windows.csv', index=False)
        else:
            print(f'No decoding results at {self.decoding_csv}; maps are not marked')
        for quantity in ['pattern', 'beta']:
            plot_grid(f'{self.out_dir}/feature_{quantity}_topo.pdf', binned, quantity,
                      FEATURES, TITLES, channels, info, sphere, self.edges, sig)
            if SEPARATE[0][0] in set(binned.feature):
                plot_grid(f'{self.out_dir}/communication_500ms_{quantity}_topo.pdf', binned, quantity,
                          SEPARATE[0], SEPARATE[1], channels, info, sphere, self.edges, sig)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Topomaps of the feature-decoding weights')
    parser.add_argument('--beta_dir', '-b', type=str, default='data/interim/FeatureBetas')
    parser.add_argument('--vhdr', type=str, default='data/raw/SIdyads_EEG/sub-01/sub-01.vhdr',
                        help='BrainVision header with the cap coordinates')
    parser.add_argument('--decoding_csv', type=str,
                        default='data/interim/PlotFeatureDecoding_R2/feature_decoding_timecourse.csv',
                        help='group decoding statistics (plot_feature_decoding.py) used to mark maps')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotFeatureBetas')
    parser.add_argument('--bin_size', type=float, default=50)
    parser.add_argument('--bin_range', type=float, nargs=2, default=[100, 500])
    args = parser.parse_args()
    PlotFeatureBetasTopo(args).run()


if __name__ == '__main__':
    main()
