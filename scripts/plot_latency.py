"""Summarize and plot the ROI onset-latency bootstrap (scripts/latency_bootstrap.py).

Per ROI:
  onset     observed onset (full sample; equals the time-resolved plot)
  CI        2.5th-97.5th percentiles of the bootstrap onsets; samples with no
            significant cluster are left out, and their fraction is frac_none
Onset comparisons are tested by scripts/latency_permutation.py (the paired
bootstrap comparisons that were here were removed 2026-12-11).

    python scripts/plot_latency.py
    python scripts/plot_latency.py --analysis b2b --in_dir ... --out_dir ...
(--analysis b2b: labels are "feature|ROI" cells.)
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TITLES = {'EVC': 'EVC', 'MT': 'MT', 'LOC': 'LOC', 'EBA': 'EBA', 'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}
# back-to-back order, names and colours (as in plot_back2back.py)
B2B_ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
B2B_FEATURES = ['alexnet', 'moten', 'expanse', 'object', 'agent_distance', 'facingness',
                'joint_action', 'communication', 'valence', 'arousal']
B2B_FEATURE_TITLES = ['AlexNet-conv2', 'motion energy', 'spatial expanse', 'object directedness',
                      'agent distance', 'facingness', 'joint action', 'communication',
                      'valence', 'arousal']
B2B_COLORS = ['#fed395', '#fea973', '#fa7d5e', '#e95462', '#c83e73', '#a3307e', '#7e2482',
              '#59157e', '#331067', '#120d31']


def load_boot(in_dir, analysis='roi'):
    files = sorted(glob(f'{in_dir}/{analysis}_boot-*.npz'))
    if not files:
        raise FileNotFoundError(f'no {analysis}_boot-*.npz in {in_dir}')
    data = [np.load(f) for f in files]
    labels = list(data[0]['labels'])
    boots = np.concatenate([d['boots'] for d in data])
    onsets = np.concatenate([d['onsets'] for d in data])
    if len(np.unique(boots)) != len(boots):
        raise ValueError('duplicate bootstrap samples across files')
    if -1 not in boots:
        raise ValueError('the full sample (-1) is missing')
    full = onsets[boots == -1][0]
    return labels, full, onsets[boots >= 0]


def summarize(labels, full, boot):
    rows = []
    for j, lab in enumerate(labels):
        b = boot[:, j]
        ok = ~np.isnan(b)
        lo, hi = np.percentile(b[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        rows.append({'roi_name': lab, 'onset': full[j], 'low_ci': lo, 'high_ci': hi,
                     'n_boot': len(b), 'frac_none': 1 - ok.mean()})
    return pd.DataFrame(rows)


def plot(out_file, summary):
    fig, ax = plt.subplots(figsize=(3.5, max(2.6, 0.15 * len(summary) + 0.8)))
    y = np.arange(len(summary))[::-1]
    ax.hlines(y, summary['low_ci'], summary['high_ci'], color='black', lw=2)
    ax.scatter(summary['onset'], y, color='black', s=20, zorder=3)
    ax.set_yticks(y, [TITLES.get(r, r) for r in summary['roi_name']],
                  fontsize=None if len(summary) <= 12 else 6)
    ax.axvline(0, color='grey', ls='--', lw=1, zorder=0)
    ax.set_xlabel('Onset latency (ms)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out_file}.{ext}', dpi=200)


def plot_b2b(out_file, summary):
    """Back-to-back onsets: only cells with a significant cluster in the full-sample
    analysis (observed onset not NaN), grouped by ROI (name rotated, left of the feature
    labels; lines between ROIs), features in the plot_back2back.py order and colours."""
    df = summary.copy()
    df[['feature', 'roi']] = df['roi_name'].str.split('|', expand=True)
    df = df[df['onset'].notna()]
    rows, groups = [], []  # rows: (feature title, data row); groups: (ROI title, first, last)
    for roi in B2B_ROIS:
        g = df[df['roi'] == roi]
        if g.empty:
            continue
        start = len(rows)
        for feat, title in zip(B2B_FEATURES, B2B_FEATURE_TITLES):
            r = g[g['feature'] == feat]
            if len(r):
                rows.append((title, r.iloc[0]))
        groups.append((TITLES[roi], start, len(rows) - 1))
    fig, ax = plt.subplots(figsize=(4.8, 0.18 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    for yi, (title, r) in zip(y, rows):
        color = B2B_COLORS[B2B_FEATURES.index(r['feature'])]
        ax.hlines(yi, r['low_ci'], r['high_ci'], color=color, lw=2)
        ax.scatter(r['onset'], yi, color=color, edgecolor='black', linewidth=0.4, s=22, zorder=3)
    ax.set_yticks(y, [t for t, _ in rows], fontsize=7)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.axvline(0, color='grey', ls='--', lw=1, zorder=0)
    ax.set_xlabel('Onset latency (ms)')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.tight_layout()
    fig.canvas.draw()   # final layout, so the tick-label positions below are exact
    # ROI name centred on its rows, rotated, left of the feature labels
    label_left = min(t.get_window_extent().x0 for t in ax.get_yticklabels())
    x_roi = ax.transAxes.inverted().transform((label_left - 6, 0))[0]
    for i, (name, first, last) in enumerate(groups):
        yc = (y[first] + y[last]) / 2
        ax.text(x_roi, yc, name, transform=ax.get_yaxis_transform(), rotation=90,
                ha='right', va='center', fontweight='bold', fontsize=8)
        if i < len(groups) - 1:   # line between this ROI and the next, across labels and plot
            ax.axhline(y[last] - 0.5, xmin=x_roi - 0.08, xmax=1, color='0.6', lw=0.6,
                       clip_on=False)
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out_file}.{ext}', dpi=200, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--in_dir', default='data/interim/LatencyBootstrap')
    parser.add_argument('--out_dir', default='data/interim/PlotLatency')
    parser.add_argument('--analysis', choices=['roi', 'b2b'], default='roi')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    a = args.analysis
    labels, full, boot = load_boot(args.in_dir, a)
    summary = summarize(labels, full, boot)
    summary.to_csv(f'{args.out_dir}/{a}_onset_summary.csv', index=False)
    if a == 'b2b':
        plot_b2b(f'{args.out_dir}/{a}_onsets', summary)
    else:
        plot(f'{args.out_dir}/{a}_onsets', summary)
    print(f'{len(boot)} bootstrap samples')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
