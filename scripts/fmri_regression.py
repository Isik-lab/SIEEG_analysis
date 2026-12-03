"""Predict fMRI responses from the EEG at each time point (EEG -> fMRI decoding).

Same methods as feature_regression.py:
  - EEG averaged over repetitions, z-scored per channel and time point, and fMRI
    responses z-scored per target, both with the training videos' mean and SD
  - ridge with an unpenalized intercept, alpha chosen per target by leave-one-out
    squared error (= sklearn RidgeCV) over np.logspace(-1, 7, 33)
  - held-out score: R^2 (coefficient of determination); Pearson r also saved
  - permutation null: the training fMRI responses are shuffled across training
    videos and the whole procedure is refit (same shuffles at every time point
    and for every EEG participant)

With ROI (or stream) targets, the same fit also gives the decoding weights and
activation patterns, saved before the permutations to
--betas_dir/<sub>_roi_betas.parquet (<sub>_stream_betas.parquet with --label
stream_name):
  beta     the decoding weight (z-scored EEG -> z-scored ROI response)
  pattern  the activation pattern for a unit-variance decoded signal
           (src.regression.activation_patterns): each channel's correlation with
           the decoded signal on the training videos

Targets: the mean response of each fMRI participant's ROIs (--roi_mean, default;
--label stream_name averages over the visual streams instead),
or every voxel (--no-roi_mean; no permutations, one file per time point).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.decoding import load_eeg_array, standardize, align_stimuli, load_fmri_rois
from src.regression import ridge_gcv_batched, ridge_gcv_permuted, activation_patterns
from src.stats import BATCHED_SCORES, batched_pearsonr, batched_r2, resample_indices


class fMRIRegression:
    def __init__(self, args):
        self.process = 'fMRIRegression'
        self.roi_mean = args.roi_mean
        self.label = args.label
        self.smoothing = args.smoothing
        self.alpha_start = args.alpha_start
        self.alpha_stop = args.alpha_stop
        self.n_alphas = args.n_alphas
        self.scoring = args.scoring
        self.n_perm = args.n_perm
        self.out_dir = args.out_dir
        self.eeg_file = args.eeg_file
        self.fmri_dir = args.fmri_dir
        stem = self.eeg_file.split('/')[-1].split('.parquet')[0]
        suffix = 'rois' if self.label == 'roi_name' else 'streams'
        self.out_name = (f'{self.out_dir}/{stem}_{suffix}.parquet' if self.roi_mean
                         else f'{self.out_dir}/{stem}_full-brain')
        self.betas_dir = args.betas_dir
        self.betas_name = f"{self.betas_dir}/{stem}_{'roi' if self.label == 'roi_name' else 'stream'}_betas.parquet"
        print(vars(self))

    def load_data(self):
        X, times, videos, channels, eeg_split = load_eeg_array(self.eeg_file)
        self.channels = channels
        stimuli = align_stimuli(pd.read_csv(f'{self.fmri_dir}/stimulus_data.csv').set_index('video_name'),
                                videos, eeg_split)
        is_train = (stimuli['stimulus_set'] == 'train').to_numpy()
        if self.roi_mean:
            Y, targets = load_fmri_rois(self.fmri_dir, videos, label=self.label)
        else:
            name = 'response_data_smoothed' if self.smoothing else 'response_data'
            response = pd.read_csv(f'{self.fmri_dir}/{name}.csv.gz')
            stim_videos = pd.read_csv(f'{self.fmri_dir}/stimulus_data.csv')['video_name'].to_numpy()
            Y = pd.DataFrame(response.to_numpy().T, index=stim_videos).loc[videos].to_numpy()
            targets = pd.read_csv(f'{self.fmri_dir}/metadata.csv')[['voxel_id']]
        print(f'{len(times)} time points, {len(videos)} videos ({is_train.sum()} train / '
              f'{(~is_train).sum()} test), {len(channels)} channels, {Y.shape[1]} fMRI targets')
        return X, Y, is_train, times, targets

    def save_betas(self, times, targets, coef, pattern, best_alpha):
        n_time, n_chan, n_target = coef.shape
        out = pd.DataFrame({
            'time': np.repeat(times, n_chan * n_target),
            'channel': np.tile(np.repeat(self.channels, n_target), n_time),
            'fmri_subj_id': np.tile(targets.fmri_subj_id.to_numpy(), n_time * n_chan),
            'roi_name': np.tile(targets.roi_name.to_numpy(), n_time * n_chan),
            'beta': coef.ravel(),
            'pattern': pattern.ravel(),
            'alpha': np.repeat(best_alpha[:, None, :], n_chan, axis=1).ravel(),
        })
        Path(self.betas_dir).mkdir(exist_ok=True, parents=True)
        out.to_parquet(self.betas_name, index=False)
        print(f'Saved weights and patterns to {self.betas_name}')

    def regression(self, X, Y, is_train, times, targets):
        X_train, X_test = standardize(X[:, is_train], X[:, ~is_train], axis=1)
        Y_train, Y_test = standardize(Y[is_train], Y[~is_train], axis=0)
        alphas = np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)

        print('Fitting ridge at all time points...')
        yhat, best_alpha, coef = ridge_gcv_batched(X_train, Y_train, X_test, alphas,
                                                   scoring=self.scoring, return_coef=True)
        self.save_betas(times, targets, coef, activation_patterns(X_train, coef), best_alpha)
        if (best_alpha == alphas[0]).any():
            print(f'Warning: {(best_alpha == alphas[0]).sum()} time/target fits chose '
                  'the smallest alpha in the grid')
        Yb = np.broadcast_to(Y_test, yhat.shape)
        scores = BATCHED_SCORES[self.scoring](Yb, yhat)       # (time, target)
        r2, r = batched_r2(Yb, yhat), batched_pearsonr(Yb, yhat)

        # Permutation null: shuffle the training fMRI across training videos and refit
        perm_inds = resample_indices(Y_train.shape[0], n_perm=self.n_perm, kind='perm')
        null = np.zeros(scores.shape + (self.n_perm,), dtype=np.float32)
        for t in tqdm(range(len(scores)), desc='Permutation (refit)'):
            null[t] = ridge_gcv_permuted(X_train[[t]], Y_train, X_test[[t]], Y_test,
                                         alphas, perm_inds, score=self.scoring)[0]
        return scores, r2, r, best_alpha, null

    def regression_voxelwise(self, X, Y, is_train, times):
        """Whole brain: held-out R^2 per voxel and time point, no permutations."""
        X_train, X_test = standardize(X[:, is_train], X[:, ~is_train], axis=1)
        Y_train, Y_test = standardize(Y[is_train], Y[~is_train], axis=0)
        alphas = np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)
        for t in tqdm(range(len(times)), desc='Voxelwise ridge'):
            yhat, best_alpha = ridge_gcv_batched(X_train[[t]], Y_train, X_test[[t]], alphas,
                                                 scoring=self.scoring)
            out = pd.DataFrame({'value': BATCHED_SCORES[self.scoring](Y_test, yhat[0]),
                                'alpha': best_alpha[0]})
            out.to_parquet(f'{self.out_name}_time-{str(t).zfill(3)}.parquet')

    def reorganize_results(self, times, targets, scores, r2, r, best_alpha, null):
        n_time, n_target = scores.shape
        results = pd.DataFrame({'time': np.repeat(times, n_target),
                                'fmri_subj_id': np.tile(targets.fmri_subj_id.to_numpy(), n_time),
                                'roi_name': np.tile(targets.roi_name.to_numpy(), n_time),
                                'value': scores.ravel(), 'r2': r2.ravel(), 'r': r.ravel(),
                                'alpha': best_alpha.ravel()})
        null_df = pd.DataFrame(null.reshape(n_time * n_target, -1),
                               columns=[f'null_perm_{i}' for i in range(self.n_perm)])
        return pd.concat([results, null_df], axis=1)

    def run(self):
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        X, Y, is_train, times, targets = self.load_data()
        if self.roi_mean:
            scores, r2, r, best_alpha, null = self.regression(X, Y, is_train, times, targets)
            results = self.reorganize_results(times, targets, scores, r2, r, best_alpha, null)
            print(results[['time', 'fmri_subj_id', 'roi_name', 'value', 'r', 'alpha']].head())
            results.to_parquet(self.out_name, index=False)
        else:
            self.regression_voxelwise(X, Y, is_train, times)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Decoding fMRI responses from EEG responses')
    parser.add_argument('--fmri_dir', '-f', type=str, help='fMRI benchmarks directory',
                        default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--eeg_file', '-e', type=str, help='preprocessed EEG file',
                        default='data/interim/eegPreprocessing/all_trials/sub-06.parquet')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/fMRIRegression')
    parser.add_argument('--betas_dir', type=str, help='roi_mean only: directory for the weights and '
                        'activation patterns', default='data/interim/ROIBetas')
    parser.add_argument('--roi_mean', action=argparse.BooleanOptionalAction, default=True,
                        help='predict the roi mean response instead of voxelwise responses')
    parser.add_argument('--label', type=str, default='roi_name', choices=['roi_name', 'stream_name'],
                        help='roi_mean only: average over localizer ROIs (roi_name -> *_rois.parquet) '
                             'or visual streams (stream_name -> *_streams.parquet)')
    parser.add_argument('--smoothing', action=argparse.BooleanOptionalAction, default=False,
                        help='voxelwise only: use the smoothed voxel responses')
    parser.add_argument('--alpha_start', type=int, default=-1,
                        help='starting value in log space for the ridge alpha penalty')
    parser.add_argument('--alpha_stop', type=int, default=7,
                        help='stopping value in log space for the ridge alpha penalty')
    parser.add_argument('--n_alphas', type=int, default=33,
                        help='number of alphas in the grid (0.25-decade steps by default)')
    parser.add_argument('--scoring', type=str, default='r2', choices=['r2', 'pearsonr'],
                        help='metric used both to choose alpha (leave-one-out) and to score the test set')
    parser.add_argument('--n_perm', type=int, default=5000,
                        help='the number of permutations for stats')
    args = parser.parse_args()
    fMRIRegression(args).run()


if __name__ == '__main__':
    main()
