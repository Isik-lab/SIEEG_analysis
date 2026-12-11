import argparse
import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm 
from src.stats import group_signflip_stats
from scipy import ndimage
from pathlib import Path
from matplotlib.lines import Line2D
import shutil
from src.temporal import bin_time_windows_cut, smooth

# centered moving average for plotting only (statistics are on unsmoothed data)
SMOOTH_WINDOW = 11
# group statistics: sign-flip draws and bootstrap resamples over EEG participants
N_FLIP = 10000
N_BOOT = 10000
# y label per score (--metric). With r2, y ranges and offsets come from the data range;
# with r the published layout (fixed for the r scale) is kept.
YLABELS = {'r': 'Prediction ($r$)', 'r2': 'Prediction ($R^2$)'}


def load_roi_arrays(files):
    """Per EEG participant, each ROI's score and permutation-null mean, averaged
    over the fMRI participants. Returns values, null_means (S, R, T), rois, times."""
    values, null_means, rois, times = [], [], None, None
    for file in tqdm(sorted(files), desc='loading files'):
        df = pd.read_parquet(file)
        null_cols = [c for c in df.columns if c.startswith('null_perm_')]
        if not null_cols:
            raise ValueError(f'{file}: no permutation null (run fmri_regression.py with --n_perm > 0)')
        df['null_mean'] = df[null_cols].to_numpy(dtype=np.float64).mean(axis=1)
        mean = df.groupby(['roi_name', 'time'])[['value', 'null_mean']].mean()
        r = mean.index.get_level_values(0).unique().sort_values()
        t = mean.index.get_level_values(1).unique().sort_values()
        mean = mean.reindex(pd.MultiIndex.from_product([r, t]))
        if mean.isna().any().any():
            raise ValueError(f'{file}: missing ROIs or time points')
        if rois is None:
            rois, times = r, t
        elif not (r.equals(rois) and t.equals(times)):
            raise ValueError(f'{file}: ROIs or time points differ from the other files')
        values.append(mean['value'].to_numpy().reshape(len(r), len(t)))
        null_means.append(mean['null_mean'].to_numpy().reshape(len(r), len(t)))
    print(f'Loaded {len(values)} EEG participants, {len(rois)} ROIs, {len(times)} time points, '
          f'{len(null_cols)} permutations')
    return np.stack(values), np.stack(null_means), rois.to_numpy(), times.to_numpy()


def load_timecourse(values, null_means, rois, times):
    """Group statistics for each ROI (src.stats.group_signflip_stats): score = mean
    over EEG participants of the score (r or R^2, not chance-corrected); 95% bootstrap CI over EEG
    participants (N_BOOT resamples); one-tailed sign-flip test over EEG
    participants (N_FLIP random flips) of the score minus each participant's
    permutation-null mean, cluster-corrected over time."""
    out = []
    for i, roi in enumerate(rois):
        stats = group_signflip_stats(values[:, i], null_means[:, i], cluster=True,
                                     n_flip=N_FLIP, n_boot=N_BOOT, subtract_chance=False)
        out.append(pd.DataFrame({'roi_name': roi, 'time': times, **stats}))
    return pd.concat(out, ignore_index=True)


def load_latency(values, null_means, rois, times):
    """The same statistics on 50 ms windows (0-300 ms starts), each the mean over
    its time points; the sign-flip p-values are not corrected across windows."""
    windows = bin_time_windows_cut(pd.DataFrame({'time': times}), window_size=50, end_time=500)
    windows = np.asarray(windows, dtype=float)
    starts = [w for w in np.unique(windows[~np.isnan(windows)]) if 0 <= w < 350]
    v = np.stack([values[..., windows == w].mean(axis=-1) for w in starts], axis=-1)
    n = np.stack([null_means[..., windows == w].mean(axis=-1) for w in starts], axis=-1)
    out = []
    for i, roi in enumerate(rois):
        stats = group_signflip_stats(v[:, i], n[:, i], cluster=False,
                                     n_flip=N_FLIP, n_boot=N_BOOT, subtract_chance=False)
        out.append(pd.DataFrame({'roi_name': roi, 'time_window': np.array(starts, dtype=int), **stats}))
    return pd.concat(out, ignore_index=True)


# Plot the results
def plot_simple_timecourse(ax, stats_df, colors, title_names): 
    order_counter = 0
    stats_pos = -.12
    custom_lines = []
    for (_, roi_df), color in zip(stats_df.groupby('roi_name', observed=True), colors):
        order_counter +=1
        alpha = 0.1 if color == 'black' else 0.2
        smoothed_data = {}
        for key in ['low_ci', 'high_ci', 'score']:
            smoothed_data[key] = smooth(roi_df[key].to_numpy(), window_size=SMOOTH_WINDOW)

        ax.fill_between(x=roi_df['time'], 
                    y1=smoothed_data['low_ci'], y2=smoothed_data['high_ci'],
                    edgecolor=None, color=color, alpha=alpha, 
                    zorder=order_counter)
        order_counter +=1
        ax.plot(roi_df['time'], smoothed_data['score'],
                color=color, zorder=order_counter,
                linewidth=1.5)
        custom_lines.append(Line2D([0], [0], color=color, lw=2))

        label, n = ndimage.label(roi_df['p'] < 0.05)
        onset = None
        for icluster in range(1, n+1):
            time_cluster = roi_df['time'].to_numpy()[label == icluster]
            if onset is None:
                onset = time_cluster.min()
                ax.text(x=time_cluster.min(), 
                        y=stats_pos+0.008,
                        s=f'{onset:.0f} ms',
                        fontsize=6)
            ax.hlines(y=stats_pos, xmin=time_cluster.min(),
                    xmax=time_cluster.max(),
                    color=color, zorder=0, linewidth=1.5)
        stats_pos -= 0.05

    ax.legend(custom_lines, title_names,
              loc='upper right', fontsize=8,
              handlelength=1,  # Length of legend lines
              handleheight=1)  # Height of legend lines (for markers)
    ymin, ymax = ax.get_ylim()
    ax.set_xlim([-200, 1000])
    ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax,
              linestyles='dashed', colors='grey',
              linewidth=1, zorder=0)
    ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey',
              linewidth=1, zorder=0)
    ax.set_ylabel('Prediction ($r$)')
    ax.set_xlabel('Time (ms)')
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim([ymin, ymax])


def plot_simple_latency(ax, stats_df, colors, title_names, jitter_size=12,
                        xmin=0, xmax=300, x_padding=10):
    order_counter = -1
    jitter = -1 * jitter_size
    for (_, roi_df), (label, color) in zip(stats_df.groupby('roi_name', observed=True), zip(title_names, colors)):
        order_counter +=1
        ax.vlines(x=roi_df['time_window']+jitter, 
                    ymin=roi_df['low_ci'], ymax=roi_df['high_ci'],
                    color=color,
                    zorder=order_counter)
        order_counter +=1
        ax.scatter(roi_df['time_window']+jitter, roi_df['score'],
                   color=color, zorder=order_counter, s=15)
        
        sigs = roi_df['high_ci'][roi_df['p'] < 0.05] + 0.02
        sigs_time = roi_df['time_window'][roi_df['p'] < 0.05] + (jitter-2.5)
        for sig, sig_time in zip(sigs, sigs_time):
            ax.text(sig_time, sig, '*', fontsize='x-small')
        jitter += jitter_size

    ymin, ymax = ax.get_ylim()
    ax.set_xlim([xmin-jitter_size-x_padding, xmax+jitter_size+x_padding])
    ax.set_xlabel('Time bin (ms)')
    ax.set_xticks(list(np.arange(xmin, xmax+1, step=50)))
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['right', 'top', 'bottom']].set_visible(False)
    ax.hlines(y=0, xmin=xmin-jitter_size-x_padding, xmax=xmax+jitter_size+x_padding,
              color='grey', zorder=0, linewidth=1)
    ax.hlines(y=ymin, xmin=xmin-jitter_size-x_padding, xmax=xmax+jitter_size+x_padding,
              color='black', zorder=0, linewidth=2)
    ax.set_ylim([ymin, ymax])


# Plot the results
def plot_simple(out_file, df_time, df_latency, colors, title_names): 
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 3))
                            #  width_ratios=[7, 3],
                            #  sharey=True)
    plot_simple_timecourse(ax, df_time, colors, title_names)
    # plot_simple_latency(axes[1], df_latency, colors, title_names)
    plt.tight_layout()
    # plt.subplots_adjust(wspace=0.15)
    fig.text(0.01, .95, 'A', ha='center', fontsize=12)
    # fig.text(0.7, .95, 'B', ha='center', fontsize=12)
    plt.savefig(out_file)
    plt.savefig(Path(out_file).with_suffix('.png'), dpi=200)  # for viewing / the report

def plot_full_timecourse(out_file, stats_df, colors, title_names, metric='r'):
    _, axes = plt.subplots(3, 2, figsize=(7.5, 5.25), sharex=True, sharey=True)
    axes = axes.flatten()
    if metric == 'r':
        ymin, ymax = -0.15, 0.6
    else:
        lo = min(np.nanmin(smooth(g['low_ci'].to_numpy(), window_size=SMOOTH_WINDOW))
                 for _, g in stats_df.groupby('roi_name', observed=True))
        hi = max(np.nanmax(smooth(g['high_ci'].to_numpy(), window_size=SMOOTH_WINDOW))
                 for _, g in stats_df.groupby('roi_name', observed=True))
        ymin, ymax = lo - 0.12 * (hi - lo), hi + 0.05 * (hi - lo)

    order_counter = 0
    custom_lines = []
    for iroi, (_, roi_df) in enumerate(stats_df.groupby('roi_name', observed=True)):
        ax, color, roi = axes[iroi], colors[iroi], title_names[iroi]
        order_counter +=1
        alpha = 0.1 if color == 'black' else 0.2
        smoothed_data = {}
        for key in ['score', 'low_ci', 'high_ci']:
            smoothed_data[key] = smooth(roi_df[key].to_numpy(), window_size=SMOOTH_WINDOW)

        ax.fill_between(x=roi_df['time'], 
                    y1=smoothed_data['low_ci'], y2=smoothed_data['high_ci'],
                    edgecolor=None, color=color, alpha=alpha, 
                    zorder=order_counter)
        order_counter +=1
        ax.plot(roi_df['time'], smoothed_data['score'],
                color=color, zorder=order_counter,
                linewidth=1.5)
        custom_lines.append(Line2D([0], [0], color=color, lw=2))

        label, n = ndimage.label(roi_df['p'] < 0.05)
        onset = None
        for icluster in range(1, n+1):
            time_cluster = roi_df['time'].to_numpy()[label == icluster]
            if onset is None:
                onset = time_cluster.min()
                ax.text(x=time_cluster.min(), 
                        y=ymin+((ymax-ymin)*0.07),
                        s=f'{onset:.0f} ms',
                        fontsize=6)
            ax.hlines(y=ymin+((ymax-ymin)*0.05),
                      xmin=time_cluster.min(),
                      xmax=time_cluster.max(),
                      color=color, zorder=0, linewidth=1.5)

        ax.set_title(roi)
        ax.set_xlim([-200, 1000])
        ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax,
                    linestyles='dashed', colors='grey',
                    linewidth=1, zorder=0)
        ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey',
                    linewidth=1, zorder=0)
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylim([ymin, ymax])
        if iroi % 2 == 0:
            ax.set_ylabel(YLABELS[metric])

        if iroi >= 4:
            ax.set_xlabel('Time (ms)')

    plt.tight_layout()
    plt.savefig(out_file)
    plt.savefig(Path(out_file).with_suffix('.png'), dpi=200)  # for viewing / the report

def plot_full_latency(out_file, stats_df, colors, title_names, metric='r'):
    _, ax = plt.subplots(figsize=(7.5, 3))
    plt.subplots_adjust(right=0.85)
    order_counter = -1
    jitter = -15
    xmin, xmax = -25, 325
    for (_, roi_df), (label, color) in zip(stats_df.groupby('roi_name', observed=True), zip(title_names, colors)):
        order_counter +=1
        ax.vlines(x=roi_df['time_window']+jitter, 
                    ymin=roi_df['low_ci'], ymax=roi_df['high_ci'],
                    color=color,
                    zorder=order_counter)
        order_counter +=1
        ax.scatter(roi_df['time_window']+jitter, roi_df['score'], s=20,
                    color=color, zorder=order_counter, label=label)
        
        offset = 0.02 if metric == 'r' else 0.03 * (stats_df['high_ci'].max() - stats_df['low_ci'].min())
        sigs = roi_df['high_ci'][roi_df['p'] < 0.05] + offset
        sigs_time = roi_df['time_window'][roi_df['p'] < 0.05] + (jitter-1.75)
        for sig, sig_time in zip(sigs, sigs_time):
            ax.text(sig_time, sig, '*', fontsize='x-small')
        jitter += 6

    ax.legend(bbox_to_anchor=(1.05, .75), loc='upper left')
    ymin, ymax = ax.get_ylim()
    ax.set_xlim([xmin, xmax])
    ax.set_ylabel(YLABELS[metric])
    ax.set_xlabel('Time window (ms)')
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xticklabels(['0-50', '50-100', '100-150', '150-200', '200-250', '250-300', '300-350'])
    ax.tick_params(axis='x', labelsize=8)
    ax.vlines(x=list(np.arange(25, 325, step=50)), 
              ymin=ymin, ymax=ymax,
              color='gray', linewidth=.7, alpha=0.5)
    ax.tick_params(axis='x', labelsize=10)
    ax.spines[['right', 'top', 'bottom']].set_visible(False)
    ax.hlines(y=0, xmin=xmin, xmax=xmax,
              color='grey', zorder=0, linewidth=1)
    ax.hlines(y=ymin, xmin=xmin, xmax=xmax,
              color='black', zorder=0, linewidth=2)
    ax.set_ylim([ymin, ymax])

    plt.tight_layout()
    plt.savefig(out_file)
    plt.savefig(Path(out_file).with_suffix('.png'), dpi=200)  # for viewing / the report


class PlotROIDecoding:
    def __init__(self, args):
        self.out_dir = args.out_dir 
        self.out_csv = args.out_csv
        self.regression_dir = args.regression_dir 
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        self.simplified_plotting = args.simplified_plotting
        self.overwrite = args.overwrite 
        self.final_plot = args.final_plot
        self.metric = args.metric
        print(vars(self))

    def run(self):
        if self.simplified_plotting:
            rois = ['EVC', 'LOC', 'aSTS']
            title_names = ['EVC', 'LOC', 'aSTS-SI']
            colors = ['#8bd9b2', '#338ea7', '#2e1e3a']
            out_plot = 'roi_plot.pdf'
        else:
            rois = ['EVC', 'MT',
                    'LOC', 'EBA', 
                    'pSTS', 'aSTS']
            title_names = ['EVC', 'MT', 
                           'LOC', 'EBA',
                           'pSTS-SI', 'aSTS-SI']
            colors = ['#8bd9b2', '#40b7ad', 
                      '#338ea7', '#37659d',
                      '#403c7b', '#2e1e3a']
            out_plot = 'supplement_rois'

        if self.overwrite or not Path(f'{self.out_dir}/{self.out_csv}').is_file():
            files = glob(f'{self.regression_dir}/*rois.parquet')
            arrays = load_roi_arrays(files)
            df_time = load_timecourse(*arrays)
            df_time.to_csv(f'{self.out_dir}/{self.out_csv}', index=False)

            df_latency = load_latency(*arrays)
            df_latency.to_csv(f'{self.out_dir}/roi_decoding_latency.csv', index=False)
        else:
            df_time = pd.read_csv(f'{self.out_dir}/{self.out_csv}')
            df_latency = pd.read_csv(f'{self.out_dir}/roi_decoding_latency.csv')
       
        # Make categorical for plotting
        df_time = df_time.loc[df_time['roi_name'].isin(rois)].reset_index(drop=True)
        df_time['roi_name'] = pd.Categorical(df_time['roi_name'], categories=rois, ordered=True)
        df_latency = df_latency.loc[df_latency['roi_name'].isin(rois)].reset_index(drop=True)
        df_latency['roi_name'] = pd.Categorical(df_latency['roi_name'], categories=rois, ordered=True)

        sns.set_context(context='paper')
        if self.simplified_plotting:
            plot_simple(f'{self.out_dir}/{out_plot}', df_time, df_latency, colors, title_names)
        else: 
            plot_full_timecourse(f'{self.out_dir}/{out_plot}_timecourse.pdf',
                                  df_time, colors, title_names, metric=self.metric)
            plot_full_latency(f'{self.out_dir}/{out_plot}_latency.pdf', df_latency,
                              colors, title_names, metric=self.metric)
            if Path(self.final_plot).resolve() != Path(self.out_dir).resolve():
                for kind in ['timecourse', 'latency']:
                    shutil.copyfile(f'{self.out_dir}/{out_plot}_{kind}.pdf',
                                    f'{self.final_plot}/{out_plot}_{kind}.pdf')


def main():
    parser = argparse.ArgumentParser(description='Plot the ROI regression results')
    parser.add_argument('--simplified_plotting', action=argparse.BooleanOptionalAction, default=False,
                        help='plot all or only select ROIs')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--final_plot', '-p', type=str,
                        default='reports/figures/FinalFigures')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/PlotROIDecoding')
    parser.add_argument('--metric', type=str, default='r', choices=['r', 'r2'],
                        help='score in the input files: r (Pearson) or r2 (R^2); sets the y label and layout')
    parser.add_argument('--out_csv', type=str, help='output csv',
                        default='roi_decoding_timecourse.csv')
    parser.add_argument('--regression_dir', '-r', type=str, help='directory for input',
                        default='data/interim/fMRIRegression')
    args = parser.parse_args()
    PlotROIDecoding(args).run()


if __name__ == '__main__':
    main()