"""Why do the touchstone ROI decoding results differ from the paper? (diagnosis Step 2)

Rescores ROI decoding outputs of the manuscript code (6d4e387, run on the current data
by ../SIEEG_analysis_paper/scripts/run_roi_decoding_paper.sbatch) with three sets of
group statistics, changing one thing at a time, and adds the touchstone result:

  paper     group mean (over EEG and fMRI participants) of the score and of each of the
            5,000 scoring-only permutations (fixed effects); point-wise p and cluster
            correction exactly as in 6d4e387 src/stats.py, bugs included (p without +1,
            permutations without a cluster dropped from the cluster null, cluster p
            1 - #(mass > null) / n)
  fixed     the same fixed-effects test with bugs 2-4 fixed (p = (#null >= x + 1) / (n + 1);
            a permutation without a cluster adds 0 to the cluster null)
  signflip  touchstone group test: per EEG participant, score and permutation-null mean
            averaged over fMRI participants; one-tailed sign-flip test of score - null mean
            (10,000 flips), cluster-corrected (src.stats.group_signflip_stats)

Onset = start of the first significant cluster (p < .05), as in the paper.
Outputs (in --out_dir): sig_timecourses.csv (p per condition, ROI, time),
onsets.csv (onset and all significant windows), roi_paper_diff.png/pdf.
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.stats import rankdata
from tqdm import tqdm

from src.stats import group_signflip_stats

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ROI_TITLES = {'EVC': 'EVC', 'MT': 'MT', 'LOC': 'LOC', 'EBA': 'EBA', 'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}
PUBLISHED_ONSET = {'EVC': 60, 'MT': 310, 'LOC': 130, 'EBA': 112, 'pSTS': 125, 'aSTS': 115}  # main.tex
ALPHA = 0.05


# ---------- point-wise and cluster statistics, paper (6d4e387) and fixed ----------
def pointwise_p(scores, null, paper):
    """scores (T,), null (T, n). paper: #(null >= x) / (n + 1); fixed: (#(null >= x) + 1) / (n + 1)."""
    n = null.shape[1]
    ge = (null >= scores[:, None]).sum(axis=1)
    return ge / (n + 1) if paper else (ge + 1) / (n + 1)


def cluster_null(null, paper):
    """Largest cluster mass of each permutation against the other permutations.
    paper: p of a permutation = #(others >= x) / n, permutations without a cluster dropped;
    fixed: p = (#(others >= x) + 1) / n, permutations without a cluster add 0."""
    n = null.shape[1]
    rank_min = rankdata(null, axis=1, method='min')          # 1 = smallest
    others_ge = n - rank_min                                   # others >= x (ties included)
    p_all = others_ge / n if paper else (others_ge + 1) / n
    out = []
    for i in range(n):
        label, k = ndimage.label(p_all[:, i] < ALPHA)
        if k == 0:
            if not paper:
                out.append(0.0)
            continue
        masses = ndimage.sum(null[:, i], label, index=np.arange(1, k + 1))
        out.append(max(0.0, float(np.max(masses))))
    return np.asarray(out)


def cluster_p(scores, p, cnull, paper):
    out = p.copy()
    label, k = ndimage.label(p < ALPHA)
    for c in range(1, k + 1):
        idx = label == c
        mass = scores[idx].sum()
        if paper:
            out[idx] = 1 - (mass > cnull).sum() / len(cnull) if len(cnull) else 0.0
        else:
            out[idx] = ((cnull >= mass).sum() + 1) / (len(cnull) + 1)
    return out


def fixed_effects(scores, null, paper):
    p = pointwise_p(scores, null, paper)
    return cluster_p(scores, p, cluster_null(null, paper), paper)


# ---------- loading ----------
def load(reg_dir):
    """Per EEG participant: score and null mean (S, R, T) averaged over fMRI participants;
    group-mean null (R, T, n) averaged over EEG and fMRI participants."""
    files = sorted(glob(f'{reg_dir}/sub-*_rois.parquet'))
    if not files:
        raise FileNotFoundError(f'no outputs in {reg_dir}')
    values, null_means, null_sum = [], [], None
    for f in tqdm(files, desc=Path(reg_dir).name):
        df = pd.read_parquet(f)
        null_cols = [c for c in df.columns if c.startswith('null_perm_')]
        df = df[['roi_name', 'time', 'value'] + null_cols]
        df = df[df.roi_name.isin(ROIS)]
        m = df.groupby(['roi_name', 'time']).mean().reindex(
            pd.MultiIndex.from_product([ROIS, np.sort(df.time.unique())]))
        times = m.index.get_level_values(1).unique().to_numpy()
        nl = m[null_cols].to_numpy(dtype=np.float64).reshape(len(ROIS), len(times), -1)
        values.append(m['value'].to_numpy().reshape(len(ROIS), len(times)))
        null_means.append(nl.mean(axis=2))
        null_sum = nl if null_sum is None else null_sum + nl
        del df, m, nl
    print(f'{reg_dir}: {len(files)} EEG participants, {len(null_cols)} permutations')
    return np.stack(values), np.stack(null_means), null_sum / len(files), times, len(files)


def onsets_and_windows(times, p):
    label, k = ndimage.label(p < ALPHA)
    wins = [(times[label == c].min(), times[label == c].max()) for c in range(1, k + 1)]
    return (wins[0][0] if wins else np.nan), wins


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paper_dir', default='data/interim/fMRIRegressionPaper')
    ap.add_argument('--alpha_dir', default='data/interim/fMRIRegressionPaperAlpha')
    ap.add_argument('--touchstone_csv', default='data/interim/PlotROIDecodingTS/roi_decoding_timecourse.csv')
    ap.add_argument('--out_dir', default='data/interim/DiagnoseROIPaperDiff')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []  # condition, roi, time, p
    conditions = []
    for code_label, reg_dir in [('paper code', args.paper_dir),
                                ('paper code, alpha 10^-1-10^7', args.alpha_dir)]:
        if not Path(reg_dir).exists():
            print(f'skipping {reg_dir} (missing)')
            continue
        values, null_means, null_group, times, n_subj = load(reg_dir)
        group = values.mean(axis=0)
        for stat in ['paper', 'fixed', 'signflip']:
            cond = f'{code_label} | {stat} stats'
            conditions.append(cond)
            for r, roi in enumerate(ROIS):
                if stat == 'signflip':
                    p = group_signflip_stats(values[:, r], null_means[:, r], cluster=True,
                                             subtract_chance=False)['p']
                else:
                    p = fixed_effects(group[r], null_group[r], paper=(stat == 'paper'))
                rows.append(pd.DataFrame({'condition': cond, 'roi_name': roi, 'time': times,
                                          'score': group[r], 'p': p}))
                print(f'{cond:55s} {roi:5s} onset {onsets_and_windows(times, p)[0]}')

    ts = pd.read_csv(args.touchstone_csv)
    cond = 'touchstone (refit null, alpha 10^-1-10^7, no PCA) | signflip stats'
    conditions.append(cond)
    for roi in ROIS:
        g = ts[ts.roi_name == roi].sort_values('time')
        rows.append(pd.DataFrame({'condition': cond, 'roi_name': roi, 'time': g.time.to_numpy(),
                                  'score': g.score.to_numpy(), 'p': g.p.to_numpy()}))
    sig = pd.concat(rows, ignore_index=True)
    sig.to_csv(out / 'sig_timecourses.csv', index=False)

    summary = []
    for (c, roi), g in sig.groupby(['condition', 'roi_name'], sort=False):
        onset, wins = onsets_and_windows(g.time.to_numpy(), g.p.to_numpy())
        summary.append({'condition': c, 'roi_name': roi, 'onset': onset,
                        'published_onset': PUBLISHED_ONSET[roi],
                        'windows': '; '.join(f'{a:g}-{b:g}' for a, b in wins)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'onsets.csv', index=False)
    print(summary.pivot(index='condition', columns='roi_name', values='onset')[ROIS].to_string())

    # figure: one panel per ROI, one row per condition, significant windows as bars,
    # the published onset as a dashed line
    fig, axes = plt.subplots(len(ROIS), 1, figsize=(9, 1.0 + 0.32 * len(conditions) * len(ROIS)),
                             sharex=True, constrained_layout=True)
    for ax, roi in zip(axes, ROIS):
        for i, c in enumerate(conditions):
            g = sig[(sig.condition == c) & (sig.roi_name == roi)]
            _, wins = onsets_and_windows(g.time.to_numpy(), g.p.to_numpy())
            for a, b in wins:
                ax.hlines(i, a, b + 2.5, color='0.15', linewidth=4)
        ax.axvline(PUBLISHED_ONSET[roi], color='#c0392b', linestyle='--', linewidth=1)
        for x in (0, 500):
            ax.axvline(x, color='0.6', linewidth=0.7)
        ax.set_yticks(range(len(conditions)))
        ax.set_yticklabels(conditions, fontsize=7)
        ax.set_ylim(len(conditions) - 0.5, -0.5)
        ax.set_title(f'{ROI_TITLES[roi]} (published onset {PUBLISHED_ONSET[roi]} ms, red dashed)',
                     fontsize=9, loc='left')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlim(-200, 1000)
    axes[-1].set_xlabel('Time (ms)')
    fig.savefig(out / 'roi_paper_diff.png', dpi=200)
    fig.savefig(out / 'roi_paper_diff.pdf')
    print('saved', out / 'roi_paper_diff.png')


if __name__ == '__main__':
    main()
