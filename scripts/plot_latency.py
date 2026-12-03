"""Summaries and plots of the bootstrap latencies (latency_bootstrap.py).
Method and references: reports/latency_methods.md.

For each analysis (feature, roi, stream, back2back per feature), label and measure
(onset, peak):
  observed  latency of the full sample
  CI        2.5th and 97.5th percentiles of the bootstrap latencies; resamples
            with no significant time point (onset NaN) are left out and counted
            in frac_none
Latencies and comparisons are only reported for effects significant in the full
sample (otherwise they rest on the few resamples with a chance cluster).
Paired comparisons (the same participants are drawn for every label in a
bootstrap sample): difference A - B, its 95% CI, and a two-sided bootstrap p,
2 * min(P(diff <= 0), P(diff >= 0)), over the samples in which both have an onset;
when no sample crosses 0, p is reported as 1 / n with p_bound = True (p < 1/n).
  feature, roi, stream  every pair of labels
  back2back    every pair of ROIs within a feature (column feature), and every
               pair of features within an ROI (column roi)
p_fdr: Benjamini-Hochberg over the pairs of one set (analysis, feature, roi) and
measure. Peak latencies are descriptive (much less stable than onsets; Isik et al.,
2018); the onset comparisons are the inferential result.
"""
import argparse
from glob import glob
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from plot_roi_decoding import ROIS, ROI_TITLES, ROI_COLORS, STREAMS, STREAM_TITLES, STREAM_COLORS
from plot_back2back import FEATURES, FEATURE_TITLES, COLORS as FEATURE_COLORS
import plot_feature_decoding as pfd


def load_boot(in_dir, name):
    files = sorted(glob(f'{in_dir}/{name}_boot-*.npz'))
    if not files:
        return None
    parts = [np.load(f) for f in files]
    boots = np.concatenate([p['boots'] for p in parts])
    if len(np.unique(boots)) != len(boots):
        raise ValueError(f'{name}: overlapping bootstrap chunks')
    order = np.argsort(boots)
    out = {'labels': list(parts[0]['labels']), 'boots': boots[order]}
    for m in ['onsets', 'peaks']:
        out[m] = np.concatenate([p[m] for p in parts])[order]
    if out['boots'][0] != -1:
        raise ValueError(f'{name}: the full sample (boot -1) is missing')
    return out


def summarize(data, analysis, feature=None):
    rows = []
    sig = ~np.isnan(data['onsets'][0])       # significant in the full sample
    for m, measure in [('onsets', 'onset'), ('peaks', 'peak')]:
        full, boot = np.where(sig, data[m][0], np.nan), data[m][1:]
        for j, lab in enumerate(data['labels']):
            b = boot[:, j]
            ok = ~np.isnan(b)
            # a latency (and its CI) only for effects significant in the full sample
            lo, hi = (np.percentile(b[ok], [2.5, 97.5]) if ok.any() and not np.isnan(full[j])
                      else (np.nan, np.nan))
            rows.append({'analysis': analysis, 'feature': feature, 'label': lab, 'measure': measure,
                         'observed': full[j], 'ci_low': lo, 'ci_high': hi,
                         'n_boot': len(b), 'frac_none': 1 - ok.mean()})
    return rows


def compare(a, b, full_a, full_b):
    """Paired bootstrap difference a - b. Only for two effects that are both
    significant in the full sample; p is floored at 1 / n (p_bound marks it)."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = a[ok] - b[ok]
    if np.isnan(full_a) or np.isnan(full_b) or not len(d):
        return dict(diff=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan, p_bound=False, n=len(d))
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    bound = p == 0
    return dict(diff=full_a - full_b, ci_low=lo, ci_high=hi, p=min(1.0, max(p, 1 / len(d))),
                p_bound=bound, n=len(d))


def pairs_within(data, analysis, feature=None):
    rows = []
    for m, measure in [('onsets', 'onset'), ('peaks', 'peak')]:
        full = np.where(np.isnan(data['onsets'][0]), np.nan, data[m][0])   # significant only
        for i, j in combinations(range(len(data['labels'])), 2):
            r = compare(data[m][1:, i], data[m][1:, j], full[i], full[j])
            rows.append({'analysis': analysis, 'feature': feature, 'measure': measure,
                         'a': data['labels'][i], 'b': data['labels'][j], **r})
    return rows


def pairs_across_features(b2b, rois):
    """Within each ROI, every pair of features (same bootstrap samples)."""
    rows = []
    feats = list(b2b)
    for m, measure in [('onsets', 'onset'), ('peaks', 'peak')]:
        for roi in rois:
            for fa, fb in combinations(feats, 2):
                ia, ib = b2b[fa]['labels'].index(roi), b2b[fb]['labels'].index(roi)
                n = min(len(b2b[fa]['boots']), len(b2b[fb]['boots']))
                if not np.array_equal(b2b[fa]['boots'][:n], b2b[fb]['boots'][:n]):
                    raise ValueError('bootstrap samples differ between features')
                fa0 = np.nan if np.isnan(b2b[fa]['onsets'][0, ia]) else b2b[fa][m][0, ia]
                fb0 = np.nan if np.isnan(b2b[fb]['onsets'][0, ib]) else b2b[fb][m][0, ib]
                r = compare(b2b[fa][m][1:n, ia], b2b[fb][m][1:n, ib], fa0, fb0)
                rows.append({'analysis': 'back2back', 'feature': None, 'roi': roi,
                             'measure': measure, 'a': fa, 'b': fb, **r})
    return rows


def add_fdr(pairs):
    """Benjamini-Hochberg within each set of comparisons (analysis, feature, roi)
    and measure, over the pairs with a p value."""
    if pairs.empty:
        return pairs
    for col in ['feature', 'roi']:
        if col not in pairs:
            pairs[col] = None
    pairs['p_fdr'] = np.nan
    keys = pairs[['analysis', 'feature', 'roi', 'measure']].astype(str).agg('|'.join, axis=1)
    for _, g in pairs[pairs.p.notna()].groupby(keys[pairs.p.notna()]):
        pairs.loc[g.index, 'p_fdr'] = multipletests(g.p, method='fdr_bh')[1]
    return pairs


def plot_intervals(ax, df, labels, titles, colors, measure):
    for y, (lab, title, color) in enumerate(zip(labels, titles, colors)):
        r = df[(df.label == lab) & (df.measure == measure)]
        if not len(r) or np.isnan(r.observed.iloc[0]):
            continue
        r = r.iloc[0]
        ax.hlines(y, r.ci_low, r.ci_high, color=color, linewidth=2)
        ax.plot(r.observed, y, 'o', color=color, markersize=5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(titles)
    ax.invert_yaxis()
    ax.set_xlabel(f'{measure.capitalize()} latency (ms)')
    ax.spines[['right', 'top']].set_visible(False)


def plot_labels(out_file, df, labels, titles, colors):
    fig, axes = plt.subplots(1, 2, figsize=(7, 0.35 * len(labels) + 1.2), sharey=True)
    for ax, measure in zip(axes, ['onset', 'peak']):
        plot_intervals(ax, df, labels, titles, colors, measure)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.savefig(out_file.replace('.pdf', '.png'), dpi=150)
    plt.close(fig)


def plot_b2b(out_file, df, feats):
    titles = [FEATURE_TITLES[FEATURES.index(f)] for f in feats]
    colors = [FEATURE_COLORS[FEATURES.index(f)] for f in feats]
    fig, axes = plt.subplots(2, len(ROIS), figsize=(2.4 * len(ROIS), 0.3 * len(feats) * 2 + 2),
                             sharey=True, sharex='row')
    for c, (roi, roi_title) in enumerate(zip(ROIS, ROI_TITLES)):
        rdf = df[df.label == roi].rename(columns={'label': 'roi'}).rename(columns={'feature': 'label'})
        for r, measure in enumerate(['onset', 'peak']):
            plot_intervals(axes[r, c], rdf, feats, titles, colors, measure)
            if r == 0:
                axes[r, c].set_title(roi_title)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.savefig(out_file.replace('.pdf', '.png'), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Summarize and plot bootstrap latencies')
    parser.add_argument('--in_dir', type=str, default='data/interim/LatencyBootstrap')
    parser.add_argument('--out_dir', type=str, default='data/interim/PlotLatency')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    summary, pairs = [], []
    for analysis, labels, titles, colors in [('feature', pfd.FEATURES, pfd.TITLES, pfd.COLORS),
                                             ('roi', ROIS, ROI_TITLES, ROI_COLORS),
                                             ('stream', STREAMS, STREAM_TITLES, STREAM_COLORS)]:
        data = load_boot(args.in_dir, analysis)
        if data is None:
            continue
        if data['labels'] != list(labels):
            raise ValueError(f'{analysis}: labels {data["labels"]} differ from {list(labels)}')
        rows = summarize(data, analysis)
        summary += rows
        pairs += pairs_within(data, analysis)
        plot_labels(f'{args.out_dir}/{analysis}_latency.pdf', pd.DataFrame(rows), labels, titles, colors)
        print(f'{analysis}: {len(data["boots"]) - 1} bootstrap samples')

    b2b = {f: d for f in FEATURES if (d := load_boot(args.in_dir, f'back2back_feature-{f}')) is not None}
    for f, data in b2b.items():
        summary += summarize(data, 'back2back', f)
        pairs += pairs_within(data, 'back2back', f)
    if b2b:
        pairs += pairs_across_features(b2b, ROIS)
        plot_b2b(f'{args.out_dir}/back2back_latency.pdf',
                 pd.DataFrame([r for r in summary if r['analysis'] == 'back2back']), list(b2b))
        print(f'back2back: {len(b2b)} features')

    pd.DataFrame(summary).to_csv(f'{args.out_dir}/latency_summary.csv', index=False)
    pairs = add_fdr(pd.DataFrame(pairs))
    pairs.to_csv(f'{args.out_dir}/latency_pairs.csv', index=False)
    print('finished')


if __name__ == '__main__':
    main()
