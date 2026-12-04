"""Summarize and plot the ROI onset-latency bootstrap (scripts/latency_bootstrap.py).

Per ROI:
  onset     observed onset (full sample; equals the time-resolved plot)
  CI        2.5th-97.5th percentiles of the bootstrap onsets; samples with no
            significant cluster are left out, and their fraction is frac_none
Per pair of ROIs (A, B), paired: the same participants in every bootstrap sample
  diff      observed onset_A - onset_B
  CI        2.5th-97.5th percentiles of the bootstrap differences (samples where
            both onsets exist); the onsets differ if the CI excludes 0
            (Cichy et al., 2016; Isik et al., 2018)
  p         two-sided bootstrap p = 2 * min(P(d <= 0), P(d >= 0)), floored at 1/n
  p_fdr     Benjamini-Hochberg over all pairs

    python scripts/plot_latency.py
    python scripts/plot_latency.py --analysis b2b --no-pairs --in_dir ... --out_dir ...
(--analysis b2b: labels are "feature|ROI" cells; --no-pairs skips the comparisons.)
"""
import argparse
from glob import glob
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

TITLES = {'EVC': 'EVC', 'MT': 'MT', 'LOC': 'LOC', 'EBA': 'EBA', 'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}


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


def compare(labels, full, boot):
    rows = []
    for a, b in combinations(range(len(labels)), 2):
        d = boot[:, a] - boot[:, b]
        d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))
        rows.append({'roi_a': labels[a], 'roi_b': labels[b], 'diff': full[a] - full[b],
                     'low_ci': lo, 'high_ci': hi, 'ci_excludes_0': bool(lo > 0 or hi < 0),
                     'p': min(p, 1.0), 'n_boot': len(d)})
    df = pd.DataFrame(rows)
    df['p_fdr'] = multipletests(df['p'], method='fdr_bh')[1]
    return df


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--in_dir', default='data/interim/LatencyBootstrapTS')
    parser.add_argument('--out_dir', default='data/interim/PlotLatencyTS')
    parser.add_argument('--analysis', choices=['roi', 'b2b'], default='roi')
    parser.add_argument('--pairs', action=argparse.BooleanOptionalAction, default=True,
                        help='also the paired onset differences of every pair of labels')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    a = args.analysis
    labels, full, boot = load_boot(args.in_dir, a)
    summary = summarize(labels, full, boot)
    summary.to_csv(f'{args.out_dir}/{a}_onset_summary.csv', index=False)
    plot(f'{args.out_dir}/{a}_onsets', summary)
    print(f'{len(boot)} bootstrap samples')
    print(summary.to_string(index=False))
    if args.pairs:
        pairs = compare(labels, full, boot)
        pairs.to_csv(f'{args.out_dir}/{a}_onset_pairs.csv', index=False)
        print(pairs.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
