import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from src.stats import spearman_brown


def load_channel_reliability(channel_dir, data_split='test'):
    """Per-channel split-half r averaged over participants, at each time point."""
    files = sorted(glob(f'{channel_dir}/*_set-{data_split}_channels.parquet'))
    df = []
    for file in files:
        subj_df = pd.read_parquet(file, columns=['time', 'channel', 'r'])
        subj_df['eeg_subj_id'] = Path(file).name.split('_')[0]
        df.append(subj_df)
    df = pd.concat(df, ignore_index=True)
    print(f'Loaded {df.eeg_subj_id.nunique()} participants, {df.channel.nunique()} channels')
    return df.groupby(['time', 'channel'], as_index=False)['r'].mean()


def make_info(channels, vhdr_file):
    """mne Info using the cap coordinates stored in the BrainVision header.

    Cz was the online reference, so it has no coordinate in the header; it was
    restored by re-referencing and is placed at the vertex of the same sphere.
    """
    raw = mne.io.read_raw_brainvision(vhdr_file, preload=False, verbose='error')
    ch_pos = raw.get_montage().get_positions()['ch_pos']
    radius = np.median([np.linalg.norm(p) for p in ch_pos.values()])
    ch_pos['Cz'] = np.array([0., 0., radius])
    missing = set(channels) - set(ch_pos)
    if missing:
        raise ValueError(f'No position for channels: {missing}')
    montage = mne.channels.make_dig_montage(ch_pos={ch: ch_pos[ch] for ch in channels},
                                            coord_frame='head')
    info = mne.create_info(list(channels), sfreq=400., ch_types='eeg')
    info.set_montage(montage)
    return info, radius


def head_sphere(info, radius):
    """Head outline for plot_topomap with every sensor inside it.

    The header coordinates put the ear-level ring (Fpz-T7-Oz) on the head
    outline and FT9/TP9/FT10/TP10 below it. Enlarge the outline so every sensor
    is inside it (EEGLAB-style), which avoids colouring a wide band outside the
    head by extrapolation.
    """
    pos = np.array([p for p in info.get_montage().get_positions()['ch_pos'].values()])
    max_polar = np.degrees(np.arccos(np.clip(pos[:, 2] / np.linalg.norm(pos, axis=1), -1, 1))).max()
    return (0., 0., 0., radius * (max_polar / 90) * 1.03)


def window_reliability(df, start, end, channels):
    """Average split-half r within [start, end) ms, then Spearman-Brown correct."""
    win = df[(df.time >= start) & (df.time < end)]
    r = win.groupby('channel')['r'].mean().reindex(channels)
    return spearman_brown(r.to_numpy())


def plot_topo(ax, values, info, sphere, vlim, title, sensors=True, fontsize=8):
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False, sphere=sphere,
                                 cmap='Reds', vlim=vlim, contours=0,
                                 sensors=sensors, outlines='head')
    ax.set_title(title, fontsize=fontsize)
    return im


class PlotReliabilityTopo:
    def __init__(self, args):
        self.channel_dir = args.channel_dir
        self.vhdr = args.vhdr
        self.out_dir = args.out_dir
        self.main_window = args.main_window
        self.bin_size = args.bin_size
        self.bin_range = args.bin_range
        self.data_split = args.data_split
        # Test-set outputs keep their original names; other splits are tagged
        self.tag = '' if self.data_split == 'test' else f'_{self.data_split}'
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        print(vars(self))

    def run(self):
        df = load_channel_reliability(self.channel_dir, self.data_split)
        channels = sorted(df.channel.unique())
        info, radius = make_info(channels, self.vhdr)
        sphere = head_sphere(info, radius)

        # Window values
        start, end = self.main_window
        main = window_reliability(df, start, end + 1e-6, channels)  # inclusive of end
        edges = np.arange(self.bin_range[0], self.bin_range[1] + self.bin_size, self.bin_size)
        bins = [(lo, hi, window_reliability(df, lo, hi, channels))
                for lo, hi in zip(edges[:-1], edges[1:])]

        # Save the numbers behind the plots
        table = pd.DataFrame({'channel': channels, f'r_sb_{start:.0f}-{end:.0f}ms': main})
        for lo, hi, vals in bins:
            table[f'r_sb_{lo:.0f}-{hi:.0f}ms'] = vals
        table.to_csv(f'{self.out_dir}/reliability_topo{self.tag}.csv', index=False)

        # 1) Single topomap for the main window
        vmax = np.nanmax(main)
        fig, ax = plt.subplots(figsize=(2.6, 2.6), dpi=600)
        im = plot_topo(ax, main, info, sphere, (0, vmax), f'{start:.0f}–{end:.0f} ms')
        cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label('Reliability (Spearman-Brown $r$)', fontsize=7)
        cbar.ax.tick_params(labelsize=6)
        for ext in ['pdf', 'png']:  # png for the HTML report
            fig.savefig(f'{self.out_dir}/reliability_topo{self.tag}_{start:.0f}-{end:.0f}ms.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else 'figure')
        plt.close(fig)

        # 2) Time-binned topomaps on a shared color scale (manuscript figure; same style as
        #    the ROI activation-pattern figure: no sensors, titles in ms without units, one
        #    colour-bar label reading top to bottom; the caption gives the units)
        vmax = np.nanmax([np.nanmax(v) for _, _, v in bins])
        ncols = 5
        nrows = int(np.ceil(len(bins) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(1.55 * ncols + 1.2, 1.6 * nrows), dpi=600,
                                 squeeze=False)
        for ax, (lo, hi, vals) in zip(axes.ravel(), bins):
            im = plot_topo(ax, vals, info, sphere, (0, vmax), f'{lo:.0f}–{hi:.0f}',
                           sensors=False, fontsize=13)
        for ax in axes.ravel()[len(bins):]:
            ax.axis('off')
        cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
        cbar.set_label('Split-half reliability (Spearman–Brown $r$)', fontsize=13,
                       rotation=270, labelpad=18, va='bottom')
        cbar.ax.tick_params(labelsize=10)
        for ext in ['pdf', 'png']:  # png for the HTML report
            fig.savefig(f'{self.out_dir}/reliability_topo{self.tag}_{self.bin_size:.0f}ms_bins.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else 'figure')
        plt.close(fig)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Topographic maps of channel-wise EEG reliability')
    parser.add_argument('--channel_dir', '-c', type=str, default='data/interim/eegReliability/channels',
                        help='directory of per-participant channel reliability parquets')
    parser.add_argument('--data_split', '-d', type=str, default='test',
                        help='stimulus set of the channel files (sub-XX_set-<split>_channels.parquet)')
    parser.add_argument('--vhdr', type=str, default='data/raw/SIdyads_EEG/sub-01/sub-01.vhdr',
                        help='BrainVision header with the cap coordinates')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotReliability')
    parser.add_argument('--main_window', type=float, nargs=2, default=[50, 400])
    parser.add_argument('--bin_size', type=float, default=50)
    parser.add_argument('--bin_range', type=float, nargs=2, default=[0, 750])
    args = parser.parse_args()
    PlotReliabilityTopo(args).run()


if __name__ == '__main__':
    main()
