"""Back-to-back heatmap: one panel per ROI, rows = features, columns = time.

Cells are coloured by the group-mean prediction (the `score` column of
plot_back2back.py's joint_decoding_timecourse.csv, unsmoothed, not chance-corrected)
and shown only where the cluster-corrected sign-flip test is significant (p < .05).
All ROIs share one colormap; the two ROIs in a row share one colour scale (range of
their significant cells, optionally capped with --row_vmax; default 0.4 for EVC/MT),
shown once, to the right of the row.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ROI_TITLES = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
FEATURES = ['alexnet', 'moten', 'expanse', 'object', 'agent_distance', 'facingness',
            'joint_action', 'communication', 'valence', 'arousal']
FEATURE_TITLES = ['AlexNet-conv2', 'motion energy', 'spatial expanse', 'object directedness',
                  'agent distance', 'facingness', 'joint action', 'communication',
                  'valence', 'arousal']
CMAP = 'Reds'  # one colormap for all ROIs; one colour scale per row of ROIs


def truncated(name, lo=0.2, hi=1.0):
    # drop the near-white end so the weakest significant cells stay visible on white
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f'{name}_trunc', base(np.linspace(lo, hi, 256)))


CBAR_LABELS = {'r': 'Prediction ($r$)', 'r2': 'Prediction ($R^2$)'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-i', '--in_csv', required=True, help='joint_decoding_timecourse.csv')
    ap.add_argument('-o', '--out', required=True, help='output path without extension')
    ap.add_argument('--metric', choices=['r', 'r2'], default='r')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--row_vmax', type=str, default='0.4,,',
                    help='comma-separated upper colour limit per row (empty = data maximum); '
                         'larger values are drawn in the darkest colour')
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    times = np.sort(df['time'].unique())
    dt = np.median(np.diff(times))
    edges = np.append(times - dt / 2, times[-1] + dt / 2)

    fig, axes = plt.subplots(3, 2, figsize=(8.5, 9), sharex=True, constrained_layout=True)
    caps = [float(c) if c.strip() else None for c in args.row_vmax.split(',')]
    caps += [None] * (3 - len(caps))
    mats = []
    for roi in ROIS:
        mat = np.full((len(FEATURES), len(times)), np.nan)
        for ifeat, feat in enumerate(FEATURES):
            g = df[(df.roi_name == roi) & (df.feature == feat)].set_index('time').reindex(times)
            sig = g['p'].to_numpy() < args.alpha
            mat[ifeat, sig] = g['score'].to_numpy()[sig]
        mats.append(mat)

    for iroi, (mat, title) in enumerate(zip(mats, ROI_TITLES)):
        ax = axes.flat[iroi]
        row = mats[2 * (iroi // 2): 2 * (iroi // 2) + 2]
        ax.set_facecolor('white')
        mesh = None
        if np.isfinite(mat).any():
            vmin = min(np.nanmin(m) for m in row if np.isfinite(m).any())
            vmax = max(np.nanmax(m) for m in row if np.isfinite(m).any())
            if caps[iroi // 2] is not None:
                vmax = min(vmax, caps[iroi // 2])
            mesh = ax.pcolormesh(edges, np.arange(len(FEATURES) + 1), np.ma.masked_invalid(mat),
                                 cmap=truncated(CMAP), vmin=vmin, vmax=vmax, shading='flat')
        else:
            ax.text(0.5, 0.5, 'no significant time points', transform=ax.transAxes,
                    ha='center', va='center', fontsize=8, color='0.4')
        if iroi % 2 == 1:
            # one colour bar per row, on the right
            if mesh is None and np.isfinite(mats[iroi - 1]).any():
                mesh = axes.flat[iroi - 1].collections[0]
            if mesh is not None:
                cb = fig.colorbar(mesh, ax=axes[iroi // 2, :].tolist(), pad=0.01, fraction=0.025)
                cb.set_label(CBAR_LABELS[args.metric], fontsize=8, rotation=270, labelpad=12)
                cb.ax.tick_params(labelsize=7)
        # faint row separators and stimulus on/offset
        for y in range(1, len(FEATURES)):
            ax.axhline(y, color='0.9', linewidth=0.5, zorder=0)
        for x in (0, 500):
            ax.axvline(x, color='0.5', linestyle='--', linewidth=0.7)
        ax.set_ylim(len(FEATURES), 0)
        ax.set_yticks(np.arange(len(FEATURES)) + 0.5)
        ax.set_yticklabels(FEATURE_TITLES if iroi % 2 == 0 else [], fontsize=8)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(edges[0], edges[-1])
        ax.set_title(title, fontsize=10)
        if iroi >= 4:
            ax.set_xlabel('Time (ms)')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'))
    print('saved', out.with_suffix('.png'))


if __name__ == '__main__':
    main()
