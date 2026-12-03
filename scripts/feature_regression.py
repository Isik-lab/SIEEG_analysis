"""Decode the rated stimulus features from the EEG at each time point.

One fit per participant on the training videos (ridge, alpha per feature by
leave-one-out squared error) gives:
  - the decoding weights and activation patterns, saved first to
    --betas_dir/<sub>_feature_betas.parquet:
      beta     the weight on z-scored EEG (train mean/SD per channel and time
               point) predicting the z-scored rating
      pattern  the activation pattern for a unit-variance decoded signal
               (src.regression.activation_patterns): each channel's correlation
               with the decoded signal on the training videos
  - the held-out scores and a refit permutation null, saved to
    --out_dir/<sub>_features.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import loading
from src.decoding import load_eeg_array, standardize, align_stimuli
from src.regression import ridge_gcv_batched, ridge_gcv_permuted, activation_patterns
from src.stats import (BATCHED_SCORES, batched_pearsonr, batched_r2,
                       resample_indices)


class FeatureRegression:
    def __init__(self, args):
        self.process = 'FeatureRegression'
        self.alpha_start = args.alpha_start
        self.alpha_stop = args.alpha_stop
        self.n_alphas = args.n_alphas
        self.scoring = args.scoring
        self.n_perm = args.n_perm
        self.out_dir = args.out_dir
        self.eeg_file = args.eeg_file
        stem = self.eeg_file.split('/')[-1].split('.parquet')[0]
        self.out_name = f"{self.out_dir}/{stem}_features.parquet"
        self.betas_dir = args.betas_dir
        self.betas_name = f"{self.betas_dir}/{stem}_feature_betas.parquet"
        print(vars(self))
        self.fmri_dir = args.fmri_dir
        self.ratings_500ms = args.ratings_500ms
        self.behavior_categories = {'expanse': 'rating-expanse', 'object': 'rating-object',
                                    'agent_distance': 'rating-agent_distance', 'facingness': 'rating-facingness',
                                    'joint_action': 'rating-joint_action', 'communication': 'rating-communication',
                                    'valence': 'rating-valence', 'arousal': 'rating-arousal',
                                    # communication rated on the 500 ms clips shown in the EEG
                                    # experiment (source file still to be verified, see TODO.md)
                                    'communication_500ms': 'communication_500ms'}

    def load_data(self):
        """EEG averaged over repetitions as a (time, video, channel) array, and the
        feature ratings for the same videos in the same order (matched by name)."""
        X, times, videos, channels, eeg_split = load_eeg_array(self.eeg_file)
        self.channels = channels

        behavior = loading.load_behavior(self.fmri_dir).set_index('video_name')
        ratings_500ms = pd.read_csv(self.ratings_500ms).set_index('video_name')['communication_500ms']
        behavior = behavior.join(ratings_500ms, how='left')
        if behavior['communication_500ms'].isna().any():
            raise ValueError('some videos have no 500 ms communication rating')
        behavior = align_stimuli(behavior, videos, eeg_split)  # same order as X
        y = behavior[list(self.behavior_categories.values())].to_numpy(dtype=float)
        is_train = (behavior['stimulus_set'] == 'train').to_numpy()
        print(f'{len(times)} time points, {len(videos)} videos '
              f'({is_train.sum()} train / {(~is_train).sum()} test), {len(channels)} channels')
        return X, y, is_train, times

    standardize = staticmethod(standardize)

    def save_betas(self, times, coef, pattern, best_alpha):
        features = list(self.behavior_categories.keys())
        n_time, n_chan, n_feat = coef.shape
        out = pd.DataFrame({
            'time': np.repeat(times, n_chan * n_feat),
            'channel': np.tile(np.repeat(self.channels, n_feat), n_time),
            'feature': np.tile(features, n_time * n_chan),
            'beta': coef.ravel(),
            'pattern': pattern.ravel(),
            'alpha': np.repeat(best_alpha[:, None, :], n_chan, axis=1).ravel(),
        })
        Path(self.betas_dir).mkdir(exist_ok=True, parents=True)
        out.to_parquet(self.betas_name, index=False)
        print(f'Saved weights and patterns to {self.betas_name}')

    def regression(self, X, y, is_train, times):
        X_train, X_test = self.standardize(X[:, is_train], X[:, ~is_train], axis=1)  # per time & channel
        y_train, y_test = self.standardize(y[is_train], y[~is_train], axis=0)
        alphas = np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)

        print('Fitting ridge at all time points...')
        yhat, best_alpha, coef = ridge_gcv_batched(X_train, y_train, X_test, alphas,
                                                   scoring=self.scoring, return_coef=True)
        self.save_betas(times, coef, activation_patterns(X_train, coef), best_alpha)
        # The largest alpha means "predict the training mean" (nothing decodable), which
        # is expected; the smallest would mean the grid may be cutting off a better fit.
        if (best_alpha == alphas[0]).any():
            print(f'Warning: {(best_alpha == alphas[0]).sum()} time/feature fits chose '
                  'the smallest alpha in the grid')

        score = BATCHED_SCORES[self.scoring]
        n_time, n_feat = yhat.shape[0], y_test.shape[1]
        scores = score(np.broadcast_to(y_test, yhat.shape), yhat)       # (time, feature)
        r2 = batched_r2(np.broadcast_to(y_test, yhat.shape), yhat)
        r = batched_pearsonr(np.broadcast_to(y_test, yhat.shape), yhat)

        # Confidence intervals come from bootstrapping participants at the group level
        # (plot_feature_decoding.py), so no per-participant bootstrap is saved here.

        # Permutation null: shuffle the training ratings across training videos and
        # refit the whole procedure (alpha choice included); the same shuffles at
        # every time point and for every participant
        perm_inds = resample_indices(y_train.shape[0], n_perm=self.n_perm, kind='perm')
        null = np.zeros((n_time, n_feat, self.n_perm), dtype=np.float32)
        for t in tqdm(range(n_time), desc='Permutation (refit)'):
            null[t] = ridge_gcv_permuted(X_train[[t]], y_train, X_test[[t]], y_test,
                                         alphas, perm_inds, score=self.scoring)[0]
        return scores, r2, r, best_alpha, null

    def reorganize_results(self, times, scores, r2, r, best_alpha, null):
        features = list(self.behavior_categories.keys())
        n_time, n_feat = scores.shape
        results = pd.DataFrame({'feature': np.tile(features, n_time),
                                'time': np.repeat(times, n_feat),
                                'value': scores.ravel(),
                                'r2': r2.ravel(), 'r': r.ravel(),
                                'alpha': best_alpha.ravel()})
        null_df = pd.DataFrame(null.reshape(n_time * n_feat, -1),
                               columns=[f'null_perm_{i}' for i in range(self.n_perm)])
        return pd.concat([results, null_df], axis=1)

    def run(self):
        X, y, is_train, times = self.load_data()
        scores, r2, r, best_alpha, null = self.regression(X, y, is_train, times)
        results = self.reorganize_results(times, scores, r2, r, best_alpha, null)
        print(results[['feature', 'time', 'value', 'r', 'alpha']].head())
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        results.to_parquet(self.out_name, index=False)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Decoding behavior or fMRI from EEG responses')
    parser.add_argument('--fmri_dir', '-f', type=str, help='fMRI benchmarks directory',
                        default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--ratings_500ms', type=str,
                        default='data/raw/annotations/annotations_w_500ms_ratings.csv',
                        help='file with the 500 ms communication ratings (column communication_500ms)')
    parser.add_argument('--eeg_file', '-e', type=str, help='preprocessed EEG file',
                        default='data/interim/eegPreprocessing/all_trials/sub-06.parquet')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/FeatureRegression')
    parser.add_argument('--betas_dir', type=str, help='directory for the weights and activation patterns',
                        default='data/interim/FeatureBetas')
    parser.add_argument('--alpha_start', type=int, default=-1,
                        help='starting value in log space for the ridge alpha penalty')
    parser.add_argument('--alpha_stop', type=int, default=7,
                        help='stopping value in log space for the ridge alpha penalty')
    parser.add_argument('--n_alphas', type=int, default=33,
                        help='number of alphas in the grid (0.25-decade steps by default)')
    parser.add_argument('--scoring', type=str, default='r2', choices=['r2', 'pearsonr'],
                        help='metric used both to choose alpha (leave-one-out) and to score '
                             'the test set: r2 (coefficient of determination) or pearsonr')
    parser.add_argument('--n_perm', type=int, default=5000,
                        help='the number of permutations for stats')
    args = parser.parse_args()
    FeatureRegression(args).run()


if __name__ == '__main__':
    main()
