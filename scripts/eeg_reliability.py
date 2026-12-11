#/Applications/anaconda3/envs/nibabel/bin/python
from pathlib import Path
import argparse
import pandas as pd
from src.stats import spearman_brown, resample_indices, batched_pearsonr
from tqdm import tqdm
import numpy as np


class eegReliability:
    def __init__(self, args):
        self.process = 'eegReliability'
        self.data_split = args.data_split
        self.n_splits = args.n_splits
        self.seed = args.seed
        self.drop_unsplittable = args.drop_unsplittable
        if 'u' not in args.sid:
            self.sid = f'sub-{str(int(args.sid)).zfill(2)}'
        else:
            self.sid = args.sid
        print(vars(self))
        self.eeg_file = args.eeg_file
        self.out_dir = args.out_dir
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)

    def load_trials(self):
        """Single-trial EEG of the data split as a (trial, time, channel) array,
        with the video of each trial."""
        eeg = pd.read_parquet(self.eeg_file, filters=[('stimulus_set', '==', self.data_split)],
                              columns=['trial', 'time', 'channel', 'video_name', 'signal'])
        trials = eeg.groupby('trial')['video_name'].first().sort_index()
        times = np.sort(eeg.time.unique())
        channels = np.sort(eeg.channel.unique())
        X = (eeg.set_index(['trial', 'time', 'channel'])['signal']
             .unstack('channel')[channels]
             .unstack('time'))
        X = X.loc[trials.index]
        if X.isna().any().any():
            raise ValueError('missing values in the single-trial EEG')
        X = X.to_numpy().reshape(len(trials), len(channels), len(times)).transpose(0, 2, 1)
        return X, trials.to_numpy(), times, channels

    def split_weights(self, video_of_trial, videos):
        """Averaging weights for random split halves: (n_splits, 2, n_videos, n_trials).
        Each split shuffles every video's trials and puts the first half (floor) in
        half A and the rest in half B."""
        rng = np.random.default_rng(self.seed)
        n_trials = len(video_of_trial)
        W = np.zeros((self.n_splits, 2, len(videos), n_trials))
        trial_inds = [np.flatnonzero(video_of_trial == v) for v in videos]
        for s in range(self.n_splits):
            for iv, inds in enumerate(trial_inds):
                if len(inds) < 2:
                    raise ValueError(f'{videos[iv]} has {len(inds)} trial(s)')
                inds = rng.permutation(inds)
                a, b = inds[:len(inds) // 2], inds[len(inds) // 2:]
                W[s, 0, iv, a] = 1 / len(a)
                W[s, 1, iv, b] = 1 / len(b)
        return W

    def reliability(self, X, video_of_trial, times, channels):
        """Split-half r per channel and time, averaged over n_splits random splits of
        each video's trials. Permutation draw i uses split i % n_splits, so the null
        also covers the choice of split. (The group CI is a bootstrap over
        participants in plot_reliability.py; no per-participant video bootstrap.)"""
        videos = np.unique(video_of_trial)
        n_videos, n_time, n_chan = len(videos), len(times), len(channels)
        W = self.split_weights(video_of_trial, videos)
        # Half means: (n_splits, 2, n_videos, time * channel)
        H = np.einsum('shvn,nk->shvk', W, X.reshape(X.shape[0], -1))
        H = H.reshape(self.n_splits, 2, n_videos, n_time, n_chan)

        # Same seeds as perm_gpu; they only depend on n_videos
        perm_inds = resample_indices(n_videos, kind='perm')
        split_of_draw = np.arange(len(perm_inds)) % self.n_splits

        results, channel_results = [], []
        for it, time in enumerate(tqdm(times, desc='Calculating reliability')):
            A, B = H[:, 0, :, it], H[:, 1, :, it]  # (n_splits, n_videos, channels)
            r_splits = batched_pearsonr(A, B)       # (n_splits, channels)
            r = r_splits.mean(axis=0)
            null = batched_pearsonr(A[split_of_draw],
                                    B[split_of_draw[:, None], perm_inds])

            # Channel-averaged split-half r (as in the manuscript); Spearman-Brown is
            # applied at the group level in plot_reliability.py
            time_dict = {'time': time, 'n_videos': n_videos, 'n_channels': n_chan,
                         'n_splits': self.n_splits, 'r': r.mean(),
                         'r_split_sd': r_splits.mean(axis=1).std()}
            time_dict.update({f'null_perm_{i}': val for i, val in enumerate(null.mean(axis=1))})
            results.append(time_dict)
            channel_results.append(pd.DataFrame({'time': time, 'channel': channels,
                                                 'r': r, 'r_sb': spearman_brown(r),
                                                 'r_split_sd': r_splits.std(axis=0)}))
        return pd.DataFrame(results), pd.concat(channel_results, ignore_index=True)

    def save(self, df, channel_df):
        df.to_parquet(f'{self.out_dir}/{self.sid}_set-{self.data_split}.parquet')
        Path(f'{self.out_dir}/channels').mkdir(exist_ok=True)
        channel_df.to_parquet(f'{self.out_dir}/channels/{self.sid}_set-{self.data_split}_channels.parquet')

    def run(self):
        X, video_of_trial, times, channels = self.load_trials()
        if self.drop_unsplittable:
            # A video with a single trial left after preprocessing cannot be split
            # into two halves; leave it out (only with --drop_unsplittable)
            videos, counts = np.unique(video_of_trial, return_counts=True)
            drop = videos[counts < 2]
            if len(drop):
                print(f'Dropping {len(drop)} video(s) with fewer than 2 trials: {list(drop)}')
                keep = ~np.isin(video_of_trial, drop)
                X, video_of_trial = X[keep], video_of_trial[keep]
        print(f'{X.shape[0]} trials, {len(np.unique(video_of_trial))} videos, '
              f'{len(times)} time points, {len(channels)} channels, {self.n_splits} random splits')
        results, channel_results = self.reliability(X, video_of_trial, times, channels)
        print(results[['time', 'n_videos', 'n_channels', 'r']].head())
        self.save(results, channel_results)
        print('finished')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sid', '-s', type=str, default='1')
    parser.add_argument('--data_split', '-d', type=str, default='test')
    parser.add_argument('--n_splits', type=int, default=100,
                        help='random split halves of each video\'s trials to average over')
    parser.add_argument('--seed', type=int, default=0, help='seed for the random splits')
    parser.add_argument('--drop_unsplittable', action='store_true',
                        help='leave out videos with fewer than 2 trials instead of raising an error '
                             '(needed for the training set: 4 repetitions per video)')
    parser.add_argument('--out_dir', '-o', type=str, help='output directory',
                        default='data/interim/eegReliability')
    parser.add_argument('--eeg_file', '-e', type=str, help='preprocessed EEG file',
                        default='data/interim/eegPreprocessing/all_trials/sub-01.parquet')
    args = parser.parse_args()
    eegReliability(args).run()


if __name__ == '__main__':
    main()
