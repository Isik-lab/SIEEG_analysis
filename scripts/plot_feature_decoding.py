"""Group statistics and plots for the EEG feature decoding (feature_regression.py).

Plotted value: chance-corrected R^2 -- each participant's held-out R^2 minus the
mean of that participant's refit permutation null (training ratings shuffled
across training videos, whole model refit). With no information in the EEG it
is ~0 whatever the train/test difference in mean rating, which costs the real
and the shuffled fits alike.

Statistics:
  CI    95% bootstrap over participants (the same resamples at every time point)
  test  one-tailed: group-mean R^2 against the group-mean refit null (the same
        shuffles for every participant and time point); cluster-corrected over
        time for the time course, uncorrected for the 50 ms windows. The null's
        95th percentile is saved in the CSV (null_95) but not plotted.
"""
import argparse
import shutil
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import ndimage
from tqdm import tqdm

from src.stats import calculate_p, cluster_correction
from src.temporal import smooth

# Centered moving average for plotting (odd length, so no time shift; the edges
# average only the samples that exist instead of padding with zeros)
SMOOTH_WINDOW = 11
Y_LABEL = 'Chance-corrected $R^2$'
LATENCY_WINDOWS = [(lo, lo + 50) for lo in range(0, 350, 50)]


def load_subject_arrays(files):
    """Per-participant scores (S, F, T) and refit nulls (S, F, T, P)."""
    values, nulls, subjects = [], [], []
    features = times = None
    for file in tqdm(sorted(files), desc='loading files'):
        df = pd.read_parquet(file)
        null_cols = [c for c in df.columns if c.startswith('null_perm_')]
        df = df.sort_values(['feature', 'time'])
        f_names = df.feature.unique()
        t_vals = df.time.unique()
        if features is None:
            features, times = f_names, t_vals
        elif not (np.array_equal(features, f_names) and np.array_equal(times, t_vals)):
            raise ValueError(f'{file}: features or time points differ from the other files')
        shape = (len(features), len(times))
        values.append(df['value'].to_numpy().reshape(shape))
        nulls.append(df[null_cols].to_numpy(dtype=np.float32).reshape(shape + (len(null_cols),)))
        subjects.append(Path(file).name.split('_')[0])
    print(f'Loaded {len(subjects)} participants, {len(features)} features, '
          f'{len(times)} time points, {nulls[0].shape[-1]} permutations')
    return np.stack(values), np.stack(nulls), list(features), times, subjects


def group_stats(values, nulls, cluster, n_boot=5000, seed=0):
    """values (S, F, X), nulls (S, F, X, P) -> dict of (F, X) arrays."""
    n_subj = values.shape[0]
    subj_null_mean = nulls.mean(axis=-1)                       # (S, F, X)
    corrected = values - subj_null_mean                        # (S, F, X)
    score = corrected.mean(axis=0)                             # (F, X)
    group_null = nulls.mean(axis=0)                            # (F, X, P)
    null_corrected = group_null - subj_null_mean.mean(axis=0)[..., None]

    # Bootstrap over participants: resample counts -> weighted means
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, n_subj))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_subj),
                       rng.integers(n_subj, size=n_boot * n_subj)), 1)
    boot = np.einsum('bs,sfx->bfx', counts, corrected) / n_subj
    low_ci, high_ci = np.percentile(boot, [2.5, 97.5], axis=0)

    n_perm = nulls.shape[-1]
    p = np.zeros_like(score)
    for f in range(score.shape[0]):
        ps = calculate_p(null_corrected[f].T, score[f], n_perm, 'greater')
        if cluster:
            ps = cluster_correction(score[f], ps, null_corrected[f])
        p[f] = ps
    return {'score': score, 'raw_r2': values.mean(axis=0), 'low_ci': low_ci,
            'high_ci': high_ci, 'null_95': np.percentile(null_corrected, 95, axis=-1), 'p': p}


def stats_to_df(stats, features, x, x_name):
    n_f, n_x = stats['score'].shape
    out = pd.DataFrame({'feature': np.repeat(features, n_x), x_name: np.tile(x, n_f)})
    for key, arr in stats.items():
        out[key] = arr.ravel()
    return out


def load_timecourse(values, nulls, features, times):
    return stats_to_df(group_stats(values, nulls, cluster=True), features, times, 'time')


def load_latency(values, nulls, features, times):
    masks = [(times >= lo) & (times < hi) for lo, hi in LATENCY_WINDOWS]
    v = np.stack([values[..., m].mean(axis=-1) for m in masks], axis=-1)      # (S, F, W)
    n = np.stack([nulls[:, :, m].mean(axis=2) for m in masks], axis=2)        # (S, F, W, P)
    windows = np.array([lo for lo, _ in LATENCY_WINDOWS])
    return stats_to_df(group_stats(v, n, cluster=False), features, windows, 'time_window')


def draw_timecourse(ax, feature_df, color, sig_y, onset_y, band_alpha=0.2, onset_label=True):
    smoothed = {key: smooth(feature_df[key].to_numpy(), window_size=SMOOTH_WINDOW)
                for key in ['low_ci', 'high_ci', 'score']}
    t = feature_df['time'].to_numpy()
    ax.fill_between(t, smoothed['low_ci'], smoothed['high_ci'],
                    edgecolor=None, color=color, alpha=band_alpha, zorder=1)
    ax.plot(t, smoothed['score'], color=color, linewidth=1.5, zorder=3)
    label, n = ndimage.label(feature_df['p'].to_numpy() < 0.05)
    for icluster in range(1, n + 1):
        cluster_t = t[label == icluster]
        if icluster == 1 and onset_label:
            ax.text(cluster_t.min(), onset_y, f'{cluster_t.min():.0f} ms', fontsize=6)
        ax.hlines(y=sig_y, xmin=cluster_t.min(), xmax=cluster_t.max(),
                  color=color, zorder=0, linewidth=1.5)


def finish_time_axis(ax, ymin, ymax):
    ax.set_xlim([-200, 1000])
    ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax, linestyles='dashed', colors='grey',
              linewidth=1, zorder=0)
    ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey', linewidth=1, zorder=0)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim([ymin, ymax])


def y_limits(stats_df, n_sig_rows=1):
    lo = stats_df['low_ci'].min()
    hi = stats_df['high_ci'].max()
    rng = hi - lo
    return lo - (0.06 + 0.05 * n_sig_rows) * rng, hi + 0.05 * rng, rng


def plot_simple(out_file, stats_df, colors, title_names):
    sns.set_context(context='paper')
    _, ax = plt.subplots(1, 1, figsize=(7.5, 3))
    groups = list(stats_df.groupby('feature', observed=True))
    ymin, ymax, rng = y_limits(stats_df, n_sig_rows=len(groups))
    sig_y = ymin + 0.03 * rng
    for (_, feature_df), color in zip(groups, colors):
        draw_timecourse(ax, feature_df, color, sig_y, sig_y + 0.01 * rng)
        sig_y += 0.05 * rng
    ax.legend([Line2D([0], [0], color=c, lw=2) for c in colors], title_names,
              loc='upper right', fontsize=8, handlelength=1, handleheight=1)
    finish_time_axis(ax, ymin, ymax)
    ax.set_ylabel(Y_LABEL)
    ax.set_xlabel('Time (ms)')
    ax.tick_params(axis='x', labelsize=8)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_full_timecourse(out_file, stats_df, colors, title_names, suptitle=None):
    groups = list(stats_df.groupby('feature', observed=True))
    ncols = min(2, len(groups))
    nrows = int(np.ceil(len(groups) / ncols))
    _, axes = plt.subplots(nrows, ncols, figsize=(3.75 * ncols, 1.875 * nrows + 0.4 * (nrows == 1)),
                           sharex=True, sharey=True, squeeze=False)
    axes = axes.flatten()
    ymin, ymax, rng = y_limits(stats_df)
    for ifeature, (_, feature_df) in enumerate(groups):
        ax, color = axes[ifeature], colors[ifeature]
        band_alpha = 0.1 if color == 'black' else 0.2
        draw_timecourse(ax, feature_df, color, ymin + 0.05 * rng, ymin + 0.065 * rng, band_alpha)
        ax.set_title(title_names[ifeature])
        finish_time_axis(ax, ymin, ymax)
        if ifeature % 2 == 0:
            ax.set_ylabel(Y_LABEL)
        if ifeature >= len(groups) - 2:
            ax.set_xlabel('Time (ms)')
    for ax in axes[len(groups):]:
        ax.axis('off')
    if suptitle:
        plt.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)  # dpi only affects the png
    plt.close()


def plot_full_latency(out_file, stats_df, colors, title_names, suptitle=None):
    _, ax = plt.subplots(figsize=(7.5, 3))
    jitter = -17
    xmin, xmax = -25, 325
    star_offset = 0.03 * (stats_df['high_ci'].max() - stats_df['low_ci'].min())
    for i, ((_, feature_df), (label, color)) in enumerate(
            zip(stats_df.groupby('feature', observed=True), zip(title_names, colors))):
        x = feature_df['time_window'] + jitter
        ax.vlines(x=x, ymin=feature_df['low_ci'], ymax=feature_df['high_ci'], color=color, zorder=2 * i)
        ax.scatter(x, feature_df['score'], s=20, color=color, zorder=2 * i + 1, label=label)
        sig = feature_df['p'] < 0.05
        for y, xs in zip(feature_df['high_ci'][sig] + star_offset, x[sig] - 1.75):
            ax.text(xs, y, '*', fontsize='x-small')
        jitter += 5
    ax.legend(bbox_to_anchor=(1.05, .9), loc='upper left')
    ymin, ymax = ax.get_ylim()
    ax.set_xlim([xmin, xmax])
    ax.set_ylabel(Y_LABEL)
    ax.set_xlabel('Time bin (ms)')
    ax.set_xticks([lo for lo, _ in LATENCY_WINDOWS])
    ax.set_xticklabels([f'{lo}-{hi}' for lo, hi in LATENCY_WINDOWS])
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['right', 'top', 'bottom']].set_visible(False)
    ax.hlines(y=0, xmin=xmin, xmax=xmax, color='gray', zorder=0, linewidth=1)
    ax.hlines(y=ymin, xmin=xmin, xmax=xmax, color='black', zorder=0, linewidth=2)
    ax.set_ylim([ymin, ymax])
    ax.vlines(x=list(np.arange(25, 325, step=50)), ymin=ymin, ymax=ymax,
              color='gray', linewidth=.7, alpha=0.5)
    if suptitle:
        ax.set_title(suptitle)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


FEATURES = ['expanse', 'object', 'agent_distance', 'facingness',
            'joint_action', 'communication', 'valence', 'arousal']
TITLES = ['spatial expanse', 'object directedness', 'agent distance', 'facingness',
          'joint action', 'communication', 'valence', 'arousal']
COLORS = ['#fa7d5e', '#e95462', '#c83e73', '#a3307e', '#7e2482', '#59157e', '#331067', '#120d31']
SIMPLE = {'features': ['agent_distance', 'communication'],
          'titles': ['agent distance', 'communication'], 'colors': ['#c83e73', '#59157e']}
SEPARATE = {'features': ['communication_500ms'], 'titles': ['communication (500 ms ratings)'],
            'colors': ['#59157e']}


def select(df, features):
    df = df.loc[df['feature'].isin(features)].reset_index(drop=True)
    df['feature'] = pd.Categorical(df['feature'], categories=features, ordered=True)
    return df.sort_values(['feature', df.columns[1]]).reset_index(drop=True)


class PlotFeatureDecoding:
    def __init__(self, args):
        self.out_dir = args.out_dir
        self.out_csv = args.out_csv
        self.regression_dir = args.regression_dir
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        self.overwrite = args.overwrite
        self.final_plot = args.final_plot
        print(vars(self))

    def copy_final(self, name, final_name=None):
        if self.final_plot is None or Path(self.final_plot).resolve() == Path(self.out_dir).resolve():
            return
        Path(self.final_plot).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f'{self.out_dir}/{name}', f'{self.final_plot}/{final_name or name}')

    def run(self):
        time_csv = f'{self.out_dir}/{self.out_csv}'
        latency_csv = f'{self.out_dir}/feature_decoding_latency.csv'
        if self.overwrite or not Path(time_csv).is_file():
            values, nulls, features, times, _ = load_subject_arrays(
                glob(f'{self.regression_dir}/*_features.parquet'))
            load_timecourse(values, nulls, features, times).to_csv(time_csv, index=False)
            load_latency(values, nulls, features, times).to_csv(latency_csv, index=False)
        df_time = pd.read_csv(time_csv)
        df_latency = pd.read_csv(latency_csv)

        for ext in ['pdf', 'png']:  # png for the HTML report
            plot_full_timecourse(f'{self.out_dir}/supplement_features_timecourse.{ext}',
                                 select(df_time, FEATURES), COLORS, TITLES)
        plot_full_latency(f'{self.out_dir}/supplement_features_latency.pdf',
                          select(df_latency, FEATURES), COLORS, TITLES)
        plot_simple(f'{self.out_dir}/feature_plot.pdf',
                    select(df_time, SIMPLE['features']), SIMPLE['colors'], SIMPLE['titles'])
        if SEPARATE['features'][0] in set(df_time.feature):
            for ext in ['pdf', 'png']:
                plot_full_timecourse(f'{self.out_dir}/communication_500ms_timecourse.{ext}',
                                     select(df_time, SEPARATE['features']),
                                     SEPARATE['colors'], SEPARATE['titles'])
        self.copy_final('supplement_features_timecourse.pdf')
        self.copy_final('supplement_features_latency.pdf')
        self.copy_final('feature_plot.pdf', 'Figure2.pdf')


def main():
    parser = argparse.ArgumentParser(description='Plot the EEG feature decoding results')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--final_plot', '-p', type=str, default=None,
                        help='optional directory to copy the final figures to '
                             '(e.g. reports/figures/FinalFigures)')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/PlotFeatureDecoding')
    parser.add_argument('--out_csv', type=str, help='output csv',
                        default='feature_decoding_timecourse.csv')
    parser.add_argument('--regression_dir', '-r', type=str, help='directory for input',
                        default='data/interim/FeatureRegression')
    args = parser.parse_args()
    PlotFeatureDecoding(args).run()


if __name__ == '__main__':
    main()
