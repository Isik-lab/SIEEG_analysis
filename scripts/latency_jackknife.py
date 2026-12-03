"""Jackknife latency analysis (src/latency.py; Miller, Patterson & Ulrich, 1998;
Ulrich & Miller, 2001) for the ROI decoding, the stream decoding and the
back-to-back regression.

For every ROI/stream (and feature): the chance-corrected group time course
(each EEG participant's R^2 minus their mean refit null, averaged) and the 20
leave-one-EEG-participant-out time courses are scored for
  onset  first time the smoothed curve reaches 30% of its own peak (Miller et al.,
         1998, recommend 20-30% when amplitudes or shapes differ), the peak taken
         in 0-250 ms so the criterion refers to the early response and not to
         later, overlapping activity (Kiesel et al., 2008, restrict the window
         to exclude overlapping components); linear interpolation between samples
  peak   time of that peak, reported descriptively without SE or tests
         (jackknifed peak latency performs poorly; Kiesel et al., 2008)
Onset = full-sample value; SE = jackknife SE (Miller et al., 1998, Eq. 2);
95% CI = onset +- t(.975, n-1) SE.
Only effects that are significant in 0-250 ms in the full-sample time course
(the cluster test of the time-course plots) are scored.
Paired onset comparisons (same EEG participants; Miller et al., 1998):
t_J = D / s_D, D = full-sample difference, s_D = jackknife SE of the subsample
differences, df = n - 1, two-sided p; FDR (Benjamini-Hochberg) within each
set (ROI pairs, stream pairs, ROI pairs within each feature, feature pairs within
each ROI) and measure.
Outputs in --out_dir: jackknife_summary.csv, jackknife_pairs.csv,
{roi,stream,back2back}_jackknife.pdf/.png.
"""
import argparse
from glob import glob
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

from src.latency import (jackknife_latencies, jackknife_se, jackknife_paired_t,
                         group_timecourse, latencies)
from plot_roi_decoding import load_roi_arrays, ROIS, ROI_TITLES, ROI_COLORS, STREAMS, STREAM_TITLES, STREAM_COLORS
from plot_back2back import FEATURES
from plot_latency import plot_labels, plot_b2b

MEASURES = ['onset', 'peak']


def score(values, nulls, times, args):
    """Full-sample significance, latencies (F, 2) and subsample scores (S, F, 2)."""
    snm = nulls.mean(axis=-1)
    idx = np.arange(values.shape[0])
    # significant (cluster-corrected over the whole time course) at some time in 0-tmax:
    # the first significant time point after 0 ms must fall in the peak search window
    first_sig = np.array([latencies(*group_timecourse(values[:, f], nulls[:, f], snm[:, f], idx),
                                    times, tmin=0)[0] for f in range(values.shape[1])])
    sig = first_sig <= args.tmax                                   # NaN -> False
    full, sub = jackknife_latencies(values, nulls, times, frac=args.frac, tmin=0, tmax=args.tmax,
                                    smooth_window=args.smooth_window)
    full[~sig], sub[:, ~sig] = np.nan, np.nan
    return full, sub


def summary_rows(full, sub, labels, analysis, feature=None):
    """Onset: full-sample latency, jackknife SE and 95% CI. Peak: full-sample
    value only (descriptive; peak latency is not jackknifed, Kiesel et al., 2008)."""
    n = sub.shape[0]
    se = jackknife_se(sub)
    tcrit = st.t.ppf(0.975, n - 1)
    rows = []
    for j, lab in enumerate(labels):
        rows.append({'analysis': analysis, 'feature': feature, 'label': lab, 'measure': 'onset',
                     'observed': full[j, 0], 'se': se[j, 0],
                     'ci_low': full[j, 0] - tcrit * se[j, 0], 'ci_high': full[j, 0] + tcrit * se[j, 0]})
        rows.append({'analysis': analysis, 'feature': feature, 'label': lab, 'measure': 'peak',
                     'observed': full[j, 1], 'se': np.nan, 'ci_low': np.nan, 'ci_high': np.nan})
    return rows


def pair_rows(sub_by_label, full_by_label, analysis, feature=None, roi=None):
    """Onset differences only (Miller et al., 1998: t_J = D / s_D, df = N - 1)."""
    rows = []
    for a, b in combinations(list(sub_by_label), 2):
        if np.isnan(full_by_label[a][0]) or np.isnan(full_by_label[b][0]):
            continue
        d, s_d, t, df, p = jackknife_paired_t(full_by_label[a][0], full_by_label[b][0],
                                              sub_by_label[a][:, 0], sub_by_label[b][:, 0])
        tcrit = st.t.ppf(0.975, df)
        rows.append({'analysis': analysis, 'feature': feature, 'roi': roi, 'measure': 'onset',
                     'a': a, 'b': b, 'diff': d, 'se': s_d, 'ci_low': d - tcrit * s_d,
                     'ci_high': d + tcrit * s_d, 't': t, 'df': df, 'p': p})
    return rows


def main():
    parser = argparse.ArgumentParser(description='Jackknife onset/peak latencies')
    parser.add_argument('--frac', type=float, default=0.3,
                        help='onset criterion, fraction of each curve\'s own peak (30 percent: Miller et al., 1998, for '
                             'waveforms that differ in amplitude or shape)')
    parser.add_argument('--tmax', type=float, default=250,
                        help='end of the window (ms) for the reference peak and the significance check')
    parser.add_argument('--smooth_window', type=int, default=11)
    parser.add_argument('--fmri_dir', type=str, default='data/interim/fMRIRegression')
    parser.add_argument('--b2b_dir', type=str, default='data/interim/Back2Back')
    parser.add_argument('--out_dir', type=str, default='data/interim/PlotLatency')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    summary, pairs = [], []
    for analysis, pattern, labels, titles, colors in [
            ('roi', '*_rois.parquet', ROIS, ROI_TITLES, ROI_COLORS),
            ('stream', '*_streams.parquet', STREAMS, STREAM_TITLES, STREAM_COLORS)]:
        values, nulls, times = load_roi_arrays(glob(f'{args.fmri_dir}/{pattern}'), labels)
        full, sub = score(values, nulls, times, args)
        rows = summary_rows(full, sub, labels, analysis)
        summary += rows
        pairs += pair_rows({l: sub[:, j] for j, l in enumerate(labels)},
                           {l: full[j] for j, l in enumerate(labels)}, analysis)
        plot_labels(f'{args.out_dir}/{analysis}_jackknife.pdf', pd.DataFrame(rows), labels, titles, colors)

    b2b_sub, b2b_full = {}, {}
    for f in FEATURES:
        files = glob(f'{args.b2b_dir}/*_feature-{f}.parquet')
        if not files:
            continue
        values, nulls, times = load_roi_arrays(files, ROIS)
        full, sub = score(values, nulls, times, args)
        b2b_sub[f], b2b_full[f] = sub, full
        summary += summary_rows(full, sub, ROIS, 'back2back', f)
        pairs += pair_rows({r: sub[:, j] for j, r in enumerate(ROIS)},
                           {r: full[j] for j, r in enumerate(ROIS)}, 'back2back', feature=f)
    for j, roi in enumerate(ROIS):
        pairs += pair_rows({f: b2b_sub[f][:, j] for f in b2b_sub},
                           {f: b2b_full[f][j] for f in b2b_sub}, 'back2back', roi=roi)
    if b2b_sub:
        plot_b2b(f'{args.out_dir}/back2back_jackknife.pdf',
                 pd.DataFrame([r for r in summary if r['analysis'] == 'back2back']), list(b2b_sub))

    pairs = pd.DataFrame(pairs)
    pairs['set'] = np.where(pairs.roi.notna(), 'features_within_' + pairs.roi.astype(str),
                            pairs.analysis + np.where(pairs.feature.notna(),
                                                      '_rois_within_' + pairs.feature.astype(str), ''))
    pairs['p_fdr'] = np.nan
    for _, g in pairs.groupby(['set', 'measure']):
        pairs.loc[g.index, 'p_fdr'] = multipletests(g.p, method='fdr_bh')[1]
    pd.DataFrame(summary).to_csv(f'{args.out_dir}/jackknife_summary.csv', index=False)
    pairs.to_csv(f'{args.out_dir}/jackknife_pairs.csv', index=False)
    print('finished')


if __name__ == '__main__':
    main()
