import argparse
import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path
from tqdm import tqdm
from src.stats import spearman_brown
from plot_feature_decoding import group_stats
from src.temporal import smooth

# Centered moving average for plotting (odd length, so no time shift; the edges
# average only the samples that exist instead of padding with zeros)
SMOOTH_WINDOW = 11
from scipy import ndimage
from matplotlib import gridspec
from shutil import copyfile


def load_timecourse(files):
    """Group statistics on the channel-averaged split-half r, with the same procedure
    as the feature decoding (plot_feature_decoding.group_stats):
      score  r minus each participant's permutation-null mean, averaged over
             participants (the null of a Pearson r is centered on ~0, so this
             changes r by < 0.001)
      CI     95% bootstrap over participants
      test   one-tailed group-mean r against the group-mean null (the same video
             shuffles for every participant and time point), cluster-corrected
      null_95  the null's 95th percentile (saved in the CSV, not plotted)
    Spearman-Brown is then applied to the group values (score, CI, null_95);
    it is monotonic, so the p-values are unchanged.
    """
    values, nulls, times = [], [], None
    for file in tqdm(sorted(files), desc='loading files'):
        subj_df = pd.read_parquet(file).sort_values('time')
        null_cols = [col for col in subj_df.columns if col.startswith('null_perm_')]
        if times is None:
            times = subj_df['time'].to_numpy()
        elif not np.array_equal(times, subj_df['time'].to_numpy()):
            raise ValueError(f'{file}: time points differ from the other files')
        values.append(subj_df['r'].to_numpy()[None])                          # (1, T)
        nulls.append(subj_df[null_cols].to_numpy(dtype=np.float32)[None])      # (1, T, P)
    values, nulls = np.stack(values), np.stack(nulls)                         # (S,1,T), (S,1,T,P)
    print(f'Loaded {values.shape[0]} participants, {nulls.shape[-1]} permutations')

    stats = group_stats(values, nulls, cluster=True)
    mean_df = pd.DataFrame({'time': times, 'r': stats['score'][0], 'raw_r': stats['raw_r2'][0],
                            'low_ci': stats['low_ci'][0], 'high_ci': stats['high_ci'][0],
                            'null_95': stats['null_95'][0], 'p': stats['p'][0]})
    for col in ['r', 'low_ci', 'high_ci', 'null_95']:
        mean_df[f'{col}_sb'] = spearman_brown(mean_df[col])
    return mean_df


# Plot the results
def plot_reliability(out_file, df): 
    sns.set_context(context='paper')
    
    # Set up the plot
    _, ax = plt.subplots(figsize=(5, 3), dpi=600)

    smoothed_data = {}
    for key in ['low_ci', 'high_ci', 'r']:
        smoothed_data[key] = smooth(df[f'{key}_sb'].to_numpy(), window_size=SMOOTH_WINDOW)

    ax.fill_between(x=df['time'], 
                y1=smoothed_data['low_ci'], y2=smoothed_data['high_ci'],
                edgecolor=None, color='black', alpha=0.1, 
                zorder=0)
    ax.plot(df['time'], smoothed_data['r'],
            color='black', zorder=2,
            linewidth=1.5)
    
    ymin, ymax = ax.get_ylim()

    label, n = ndimage.label(df['p'] < 0.05)
    for icluster in range(1, n+1):
        time_cluster = df['time'].to_numpy()[label == icluster]
        print(f'{time_cluster.min():.0f} to {time_cluster.max():.0f}')
        ax.hlines(y=ymin+((ymax-ymin)*0.07),
                  xmin=time_cluster.min(),
                  xmax=time_cluster.max(),
                color='black', zorder=0, linewidth=1.5)

    ax.set_xlim([-200, 1000])
    ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax,
                linestyles='dashed', colors='grey',
                linewidth=1, zorder=0)
    ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey',
                linewidth=1, zorder=0)
    ax.set_ylabel('Reliability (Spearman-Brown $r$)')
    ax.set_xlabel('Time (ms)')
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim([ymin, ymax])
    
    plt.tight_layout()
    plt.savefig(out_file)
    plt.savefig(Path(out_file).with_suffix('.png'), dpi=300)  # for the HTML report


class PlotReliability:
    def __init__(self, args):
        self.out_dir = args.out_dir 
        self.out_csv = args.out_csv
        self.reliability_dir = args.reliability_dir 
        self.out_plot = f'{self.reliability_dir}/supplemental_reliability.pdf'
        self.final_plot = f'{args.final_plot}/supplemental_reliability.pdf'
        Path(f'{self.out_dir}/PlotReliability').mkdir(exist_ok=True, parents=True)
        self.overwrite = args.overwrite 
        print(vars(self))

    def run(self):
        if self.overwrite or not Path(f'{self.out_dir}/PlotReliability/{self.out_csv}').is_file():
            files = glob(f'{self.reliability_dir}/*.parquet')
            df = load_timecourse(files)
            df.to_csv(f'{self.out_dir}/PlotReliability/{self.out_csv}', index=False)
        else:
            df = pd.read_csv(f'{self.out_dir}/PlotReliability/{self.out_csv}')

        plot_reliability(self.out_plot, df)
        copyfile(self.out_plot, self.final_plot)


def main():
    parser = argparse.ArgumentParser(description='Plot the ROI regression results')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--final_plot', '-p', type=str,
                        default='/home/emcmaho7/scratch4-lisik3/emcmaho7/SIEEG_analysis/reports/figures/FinalFigures')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='/home/emcmaho7/scratch4-lisik3/emcmaho7/SIEEG_analysis/data/interim')
    parser.add_argument('--out_csv', type=str, help='output csv',
                        default='reliability.csv')
    parser.add_argument('--reliability_dir', '-r', type=str, help='directory for input',
                        default='/home/emcmaho7/scratch4-lisik3/emcmaho7/SIEEG_analysis/data/interim/eegReliability')
    args = parser.parse_args()
    PlotReliability(args).run()


if __name__ == '__main__':
    main()