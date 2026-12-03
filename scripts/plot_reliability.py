import argparse
import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path
from tqdm import tqdm
from src.stats import spearman_brown, sign_flip_test
from src.temporal import smooth

# Centered moving average for plotting (odd length, so no time shift; the edges
# average only the samples that exist instead of padding with zeros)
SMOOTH_WINDOW = 11
from scipy import ndimage
from matplotlib import gridspec
from shutil import copyfile


def load_timecourse(files, n_flip=10000, n_boot=5000, seed=0):
    """Group statistics on the channel-averaged split-half r:
      chance  each participant's permutation-null mean (5,000 video shuffles in
              eeg_reliability.py), per time point
      score   r minus the participant's chance level, averaged over participants
      CI      95% bootstrap over participants (n_boot resamples)
      test    one-tailed sign-flip permutation test over participants (random
              effects; src.stats.sign_flip_test): n_flip random sign assignments
              (10,000, including the identity, so p >= 1e-4), cluster-corrected
              over time with the max cluster mass
    Spearman-Brown is then applied to the group values (score, CI); it is
    monotonic, so the p-values are unchanged.
    """
    values, null_means, times = [], [], None
    for file in tqdm(sorted(files), desc='loading files'):
        subj_df = pd.read_parquet(file).sort_values('time')
        null_cols = [col for col in subj_df.columns if col.startswith('null_perm_')]
        if times is None:
            times = subj_df['time'].to_numpy()
        elif not np.array_equal(times, subj_df['time'].to_numpy()):
            raise ValueError(f'{file}: time points differ from the other files')
        values.append(subj_df['r'].to_numpy())                                    # (T,)
        null_means.append(subj_df[null_cols].to_numpy(dtype=np.float64).mean(axis=1))
    values, null_means = np.stack(values), np.stack(null_means)                   # (S, T)
    print(f'Loaded {values.shape[0]} participants, {len(null_cols)} permutations each')

    corrected = values - null_means                                               # (S, T)
    score, p, _ = sign_flip_test(corrected, n_flip=n_flip, seed=seed, cluster=True)

    # Bootstrap over participants: resample counts -> weighted means
    n_subj = corrected.shape[0]
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, n_subj))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_subj),
                       rng.integers(n_subj, size=n_boot * n_subj)), 1)
    low_ci, high_ci = np.percentile(counts @ corrected / n_subj, [2.5, 97.5], axis=0)

    mean_df = pd.DataFrame({'time': times, 'r': score, 'raw_r': values.mean(axis=0),
                            'chance': null_means.mean(axis=0),
                            'low_ci': low_ci, 'high_ci': high_ci, 'p': p})
    for col in ['r', 'low_ci', 'high_ci']:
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