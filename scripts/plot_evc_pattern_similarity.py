"""Supplementary figure: similarity of the ROI activation patterns to the EVC pattern
(scripts/evc_pattern_similarity.py). (A) cosine similarity of each ROI's pattern to EVC's, across EEG
participants; (B) EVC-EVC similarity minus each lateral ROI's similarity to EVC (ROI-EVC), with
significant clusters (no onset labels; the onsets are given in the caption). Conventions of plot_roi_decoding.py: ROI colours and labels, 11-sample centered moving
average for display only, mean and 95% bootstrap CI, dashed lines at stimulus onset and offset.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import ndimage

from src.temporal import smooth

SMOOTH_WINDOW = 11
ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
LABELS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
COLORS = ['#8bd9b2', '#40b7ad', '#338ea7', '#37659d', '#403c7b', '#2e1e3a']   # plot_roi_decoding.py


def plot_panel(ax, df, rois, ylabel, show_sig):
    for roi in rois:
        g = df[df.roi_name == roi].sort_values('time')
        color = COLORS[ROIS.index(roi)]
        sm = {k: smooth(g[k].to_numpy(), window_size=SMOOTH_WINDOW) for k in ['score', 'low_ci', 'high_ci']}
        ax.fill_between(g.time, sm['low_ci'], sm['high_ci'], edgecolor=None, color=color, alpha=0.2)
        ax.plot(g.time, sm['score'], color=color, linewidth=1.5)
    ymin, ymax = ax.get_ylim()
    if show_sig:
        span = ymax - ymin
        ymin -= 0.04 * span * (len(rois) + 1)
        for k, roi in enumerate(rois):
            g = df[df.roi_name == roi].sort_values('time')
            y = ymin + 0.04 * span * (len(rois) - k)
            label, n = ndimage.label(g.p.to_numpy() < 0.05)
            for i in range(1, n + 1):
                t = g.time.to_numpy()[label == i]
                ax.hlines(y, t.min(), t.max(), color=COLORS[ROIS.index(roi)], linewidth=1.5)
    ax.set_xlim([-200, 1000])
    ax.vlines([0, 500], ymin, ymax, linestyles='dashed', colors='grey', linewidth=1, zorder=0)
    ax.hlines(0, -200, 1000, colors='grey', linewidth=1, zorder=0)
    ax.set_ylim([ymin, ymax])
    ax.set_ylabel(ylabel)
    ax.spines[['right', 'top']].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in_dir', type=str, default='data/interim/EVCPatternSimilarity')
    parser.add_argument('--final_plot', '-p', type=str, default='reports/figures/FinalFigures')
    args = parser.parse_args()
    df = pd.read_csv(f'{args.in_dir}/evc_pattern_similarity_timecourse.csv')

    sns.set_context(context='paper')
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.5), sharex=True)
    plot_panel(axes[0], df[df.test == 'similarity'], ROIS, 'Similarity to EVC\n(cosine similarity)', False)
    plot_panel(axes[1], df[df.test == 'evc_minus_roi'], ROIS[1:], 'EVC–EVC minus ROI–EVC\n($\\Delta$ cosine similarity)', True)
    axes[1].set_xlabel('Time (ms)')
    axes[0].legend([Line2D([0], [0], color=c, lw=2) for c in COLORS], LABELS, loc='upper right',
                   fontsize=8, handlelength=1, handleheight=1, ncol=2)
    plt.tight_layout()
    for ax, letter in zip(axes, 'AB'):
        fig.text(0.01, ax.get_position().y1, letter, fontsize=12, va='top')
    out = Path(args.in_dir) / 'supplemental_evc_pattern_similarity.pdf'
    plt.savefig(out)
    plt.savefig(out.with_suffix('.png'), dpi=200)
    if Path(args.final_plot).is_dir():
        shutil.copyfile(out, Path(args.final_plot) / out.name)


if __name__ == '__main__':
    main()
