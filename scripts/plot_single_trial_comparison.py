"""Fixed split: decoder trained on 4-trial video averages (A, current) vs single trials (B1).

Both use the same 200 training and 50 test videos and score the same ~16-trial test
averages, each with its own refit permutation null (training targets shuffled, 5,000
shuffles):
  A   scripts/feature_regression.py            -> data/interim/FeatureRegression
  B1  scripts/cv_decoding.py --scheme fixed     -> data/interim/FeatureRegressionST
Group statistics come from plot_feature_decoding.py run on each (feature_decoding_
timecourse.csv in PlotFeatureDecoding and PlotFeatureDecodingST).

Plots per feature, chance-corrected R^2 (as everywhere in the report except the
fixed split vs. CV appendix plot):
  1) single_trial_vs_average     A and B1 overlaid: 95% bootstrap CI over participants,
                                 cluster-corrected significance bars (one row each)
  2) single_trial_minus_average  paired difference B1 - A of each participant's
                                 chance-corrected R^2, 95% bootstrap CI over
                                 participants (pointwise, descriptive)
Also checks that B1's raw R^2 reproduces the prototype (TrialPrototype method 2).

    python scripts/plot_single_trial_comparison.py
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from matplotlib.lines import Line2D

from plot_feature_decoding import FEATURES, TITLES, SMOOTH_WINDOW, Y_LABEL, draw_timecourse
from src.temporal import smooth

METHODS = {  # label: (per-participant dir, group time-course csv, colour)
    'A. 4-trial averages (current)': ('data/interim/FeatureRegression',
                                      'data/interim/PlotFeatureDecoding/feature_decoding_timecourse.csv',
                                      '#222222'),
    'B1. single trials': ('data/interim/FeatureRegressionST',
                          'data/interim/PlotFeatureDecodingST/feature_decoding_timecourse.csv', '#1b9e77'),
}
PROTO = 'data/interim/TrialPrototype'
PROTO_FEATURES = ['expanse', 'object', 'agent_distance', 'facingness', 'joint_action',
                  'communication', 'valence', 'arousal', 'communication_500ms']


def chance_corrected(reg_dir):
    """Per participant: chance-corrected R^2 (value - mean null) and raw R^2,
    as {subject: DataFrame(feature, time, corrected, value)}."""
    out = {}
    for f in sorted(glob(f'{reg_dir}/sub-*_features.parquet')):
        cols = [c for c in pq.read_schema(f).names if c.startswith('null_perm_')]
        d = pd.read_parquet(f, columns=['feature', 'time', 'value'] + cols)
        d = d[d.feature.isin(FEATURES)].sort_values(['feature', 'time'])
        null_mean = d[cols].to_numpy(dtype=np.float32).mean(axis=1)
        out[Path(f).name[:6]] = pd.DataFrame({'feature': d.feature.to_numpy(), 'time': d.time.to_numpy(),
                                              'corrected': d.value.to_numpy() - null_mean,
                                              'value': d.value.to_numpy()})
    return out


def boot_ci(x, n_boot=5000, seed=0):
    """95% bootstrap CI of the mean over axis 0 (participants)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(n_boot, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5], axis=0)


def finish(ax, ymin=None, ymax=None):
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    for x in (0, 500):
        ax.axvline(x, color='grey', linestyle='--', linewidth=0.8, zorder=0)
    ax.set_xlim(-200, 1000)
    if ymin is not None:
        ax.set_ylim(ymin, ymax)
    ax.spines[['right', 'top']].set_visible(False)


def grid(out_file, draw, ylabel, legend):
    sns.set_context('paper')
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 8), sharex=True, sharey=True)
    for ax, feature, title in zip(axes.ravel(), FEATURES, TITLES):
        draw(ax, feature)
        ax.set_title(title)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.legend(*legend, loc='upper center', ncol=len(legend[0]), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out_file}.{ext}', dpi=300)
    plt.close(fig)
    print(f'saved {out_file}.{{pdf,png}}')


def check_prototype(st):
    """B1's raw R^2 should match the prototype's method 2 (same split, same model)."""
    for sub, d in st.items():
        f = Path(f'{PROTO}/{sub}_m2_curves.npz')
        if not f.exists():
            continue
        r2 = np.load(f, allow_pickle=True)['r2'][0]                        # (T, F)
        diffs = [np.abs(d[d.feature == feat].value.to_numpy() - r2[:, PROTO_FEATURES.index(feat)]).max()
                 for feat in FEATURES]
        print(f'{sub}: max |B1 pipeline - prototype m2| raw R2 = {max(diffs):.2e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out_dir', '-o', default='data/interim/PlotProcedureComparison')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    group = {label: pd.read_csv(csv) for label, (_, csv, _) in METHODS.items()}
    subj = {label: chance_corrected(reg) for label, (reg, _, _) in METHODS.items()}
    a, b = (subj[k] for k in METHODS)
    if sorted(a) != sorted(b):
        raise ValueError(f'A and B1 have different participants: {sorted(set(a) ^ set(b))}')
    print(f'{len(a)} participants')
    check_prototype(b)

    # Paired difference of chance-corrected R^2, per participant
    subs = sorted(a)
    keys = a[subs[0]][['feature', 'time']].reset_index(drop=True)
    diff = np.stack([b[s].corrected.to_numpy() - a[s].corrected.to_numpy() for s in subs])
    lo, hi = boot_ci(diff)
    diff_df = keys.assign(diff=diff.mean(0), low_ci=lo, high_ci=hi)
    rows = [g[g.feature.isin(FEATURES)].assign(method=k) for k, g in group.items()]
    rows.append(diff_df.rename(columns={'diff': 'score'}).assign(method='B1 - A'))
    pd.concat(rows).to_csv(f'{args.out_dir}/single_trial_comparison.csv', index=False)

    both = pd.concat([g[g.feature.isin(FEATURES)] for g in group.values()])
    lo_all, hi_all = both.low_ci.min(), both.high_ci.max()
    rng = hi_all - lo_all
    ymin, ymax = lo_all - 0.18 * rng, hi_all + 0.05 * rng

    def draw_overlay(ax, feature):
        sig_y = ymin + 0.03 * rng
        for label, (_, _, color) in METHODS.items():
            d = group[label]
            draw_timecourse(ax, d[d.feature == feature].sort_values('time'), color, sig_y, sig_y,
                            band_alpha=0.15, onset_label=False)
            sig_y += 0.05 * rng
        finish(ax, ymin, ymax)

    def draw_diff(ax, feature):
        d = diff_df[diff_df.feature == feature].sort_values('time')
        s = [smooth(d[k].to_numpy(), window_size=SMOOTH_WINDOW) for k in ('diff', 'low_ci', 'high_ci')]
        ax.fill_between(d.time, s[1], s[2], color='#1b9e77', alpha=0.15, linewidth=0)
        ax.plot(d.time, s[0], color='#1b9e77', linewidth=1.3)
        finish(ax)

    legend = ([Line2D([0], [0], color=c, lw=2) for _, _, c in METHODS.values()], list(METHODS))
    grid(f'{args.out_dir}/single_trial_vs_average', draw_overlay, Y_LABEL, legend)
    grid(f'{args.out_dir}/single_trial_minus_average', draw_diff, r'$\Delta R^2$ (B1 $-$ A), chance-corr.',
         ([Line2D([0], [0], color='#1b9e77', lw=2)], ['single trials minus 4-trial averages']))

    # Onsets and peaks, for the report
    for label, g in group.items():
        for feature in FEATURES:
            d = g[g.feature == feature].sort_values('time')
            sig = d[(d.p < 0.05) & (d.time >= 0)]
            post = d[d.time >= 0]
            print(f'{label[:2]} {feature:15s} onset {sig.time.min() if len(sig) else float("nan"):6.1f}  '
                  f'peak {post.score.max():.4f} at {post.time[post.score.idxmax()]:.1f}')
    win = diff_df[(diff_df.time >= 100) & (diff_df.time <= 500)]
    print(win.groupby('feature')['diff'].mean().round(4))


if __name__ == '__main__':
    main()
