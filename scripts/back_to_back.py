"""Back-to-back (joint) regression: how much of the fMRI response that the EEG
predicts at each time point is explained by a stimulus feature.

  stage 1  within the training videos, 5-fold cross-validation predicts the fMRI
           (ROI means) from the EEG, giving out-of-fold EEG-based predictions for
           every training video
  stage 2  the feature predicts those EEG-based predictions on the training
           videos; the fitted model is applied to the test videos' feature values
           and scored against the real test fMRI

Same methods as feature_regression.py: z-scoring with training statistics (within
each fold for stage 1), ridge with an unpenalized intercept and alpha chosen per
target by leave-one-out squared error over np.logspace(-1, 7, 33) in both stages
(also for one-dimensional features, which were fit by OLS before), held-out R^2.

EEG channel patterns, saved before the permutations to
--betas_dir/<sub>_feature-<feature>_b2b_betas.parquet: the stage-2 fitted values
on the training videos (z) are the part of the EEG-based fMRI prediction that
the feature explains, and `pattern` is each channel's correlation with z across
training videos (EEG z-scored per channel and time point on the training
videos), per time point, fMRI participant and ROI. This is the activation pattern
(Haufe et al., 2014) of a unit-variance z, the same quantity as `pattern` from
feature_regression.py and fmri_regression.py. For a one-dimensional feature (a
rating) z is the rating times the stage-2 weight, so the pattern is the
channel's correlation with the rating, signed by whether the rating predicts
more or less of the EEG-based ROI prediction; only for AlexNet and motion energy
does the map itself differ by ROI.

Permutation null: the feature values are shuffled across training videos and
stage 2 is refit (stage 1 is unchanged), with the same shuffles at every time
point and for every EEG participant. This tests whether the feature explains the
EEG-predicted fMRI beyond chance.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from tqdm import tqdm

from src import regression
from src.decoding import load_eeg_array, standardize, align_stimuli, load_fmri_rois
from src.regression import ridge_gcv_batched, ridge_gcv_permuted, feature_scaler, channel_correlation
from src.stats import BATCHED_SCORES, batched_pearsonr, batched_r2, resample_indices

RATED = {'expanse': 'rating-expanse', 'object': 'rating-object',
         'agent_distance': 'rating-agent_distance', 'facingness': 'rating-facingness',
         'joint_action': 'rating-joint_action', 'communication': 'rating-communication',
         'valence': 'rating-valence', 'arousal': 'rating-arousal'}
MODELS = ['alexnet', 'moten']


class Back2Back:
    def __init__(self, args):
        self.process = 'Back2Back'
        self.feature = json.loads(args.feature)
        self.alpha_start = args.alpha_start
        self.alpha_stop = args.alpha_stop
        self.n_alphas = args.n_alphas
        self.scoring = args.scoring
        self.n_perm = args.n_perm
        self.n_folds = args.n_folds
        self.out_dir = args.out_dir
        self.eeg_file = args.eeg_file
        self.fmri_dir = args.fmri_dir
        self.model_files = {'alexnet': args.alexnet, 'moten': args.motion_energy}
        stem = self.eeg_file.split('/')[-1].split('.parquet')[0]
        self.out_name = f"{self.out_dir}/{stem}_feature-{'-'.join(self.feature)}.parquet"
        self.betas_dir = args.betas_dir
        self.betas_name = f"{self.betas_dir}/{stem}_feature-{'-'.join(self.feature)}_b2b_betas.parquet"
        unknown = set(self.feature) - set(RATED) - set(MODELS)
        if unknown:
            raise ValueError(f'unknown features: {unknown}')
        print(vars(self))

    def load_data(self):
        X, times, videos, channels, eeg_split = load_eeg_array(self.eeg_file)
        self.channels = channels
        stimuli = pd.read_csv(f'{self.fmri_dir}/stimulus_data.csv')
        stim_order = stimuli['video_name'].to_numpy()
        stimuli = align_stimuli(stimuli.set_index('video_name'), videos, eeg_split)
        is_train = (stimuli['stimulus_set'] == 'train').to_numpy()
        Y, targets = load_fmri_rois(self.fmri_dir, videos)

        features = {}
        for name in self.feature:
            if name in RATED:
                features[name] = stimuli[[RATED[name]]].to_numpy(dtype=float)
            else:
                # model activations: one row per video in stimulus_data.csv order
                act = np.load(self.model_files[name])
                if act.shape[0] != len(stim_order):
                    raise ValueError(f'{name}: {act.shape[0]} rows, expected {len(stim_order)}')
                features[name] = pd.DataFrame(act, index=stim_order).loc[videos].to_numpy(dtype=float)
        print(f'{len(times)} time points, {len(videos)} videos ({is_train.sum()} train / '
              f'{(~is_train).sum()} test), {len(channels)} channels, {Y.shape[1]} fMRI targets, '
              + ', '.join(f'{k}: {v.shape[1]} dims' for k, v in features.items()))
        return X, Y, features, is_train, times, targets

    def prepare_features(self, features, is_train):
        """z-score each feature on the training videos; model activations are also
        reduced with PCA fit on the training videos (as before)."""
        train, test = [], []
        for name, F in features.items():
            Ftr, Fte = feature_scaler(F[is_train], F[~is_train])
            if name in MODELS:
                Ftr, Fte, _ = regression.pca_rotation(Ftr, Fte)
                print(f'{name} PCs: {Ftr.size()[1]}')
            # feature_scaler drops the column axis of a one-column feature
            train.append(Ftr.cpu().numpy().reshape(Ftr.shape[0], -1))
            test.append(Fte.cpu().numpy().reshape(Fte.shape[0], -1))
        return np.hstack(train), np.hstack(test)

    def stage1(self, X_train, Y_train, alphas):
        """Out-of-fold EEG -> fMRI predictions for every training video
        (time, n_train, target) and the mean cross-validated R^2 (time, target)."""
        n_time, n_train = X_train.shape[:2]
        yhat_train = np.zeros((n_time, n_train, Y_train.shape[1]))
        fold_scores = []
        for tr, te in KFold(n_splits=self.n_folds).split(np.arange(n_train)):
            Xa, Xb = standardize(X_train[:, tr], X_train[:, te], axis=1)
            Ya, Yb = standardize(Y_train[tr], Y_train[te], axis=0)
            yhat, _ = ridge_gcv_batched(Xa, Ya, Xb, alphas, scoring=self.scoring)
            yhat_train[:, te] = yhat
            fold_scores.append(batched_r2(np.broadcast_to(Yb, yhat.shape), yhat))
        return yhat_train, np.mean(fold_scores, axis=0)

    def save_patterns(self, times, targets, pattern, best_alpha):
        n_time, n_chan, n_target = pattern.shape
        out = pd.DataFrame({
            'time': np.repeat(times, n_chan * n_target),
            'channel': np.tile(np.repeat(self.channels, n_target), n_time),
            'fmri_subj_id': np.tile(targets.fmri_subj_id.to_numpy(), n_time * n_chan),
            'roi_name': np.tile(targets.roi_name.to_numpy(), n_time * n_chan),
            'feature': '-'.join(self.feature),
            'pattern': pattern.ravel(),
            'alpha': np.repeat(best_alpha.reshape(n_time, 1, n_target), n_chan, axis=1).ravel(),
        })
        Path(self.betas_dir).mkdir(exist_ok=True, parents=True)
        out.to_parquet(self.betas_name, index=False)
        print(f'Saved channel patterns to {self.betas_name}')

    def regression(self, X, Y, features, is_train, times, targets):
        alphas = np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)
        X_train = X[:, is_train]
        _, Y_test = standardize(Y[is_train], Y[~is_train], axis=0)
        F_train, F_test = self.prepare_features(features, is_train)

        print('Stage 1: EEG -> fMRI, cross-validated within the training videos...')
        yhat_train, cv_score = self.stage1(X_train, Y[is_train], alphas)

        # Stage 2 for all time points and targets at once: the feature model is the
        # same for every column, so each (time, target) pair is one column
        n_time, n_train, n_target = yhat_train.shape
        y2 = yhat_train.transpose(1, 0, 2).reshape(n_train, n_time * n_target)
        y_test2 = np.tile(Y_test, (1, n_time))
        print('Stage 2: feature -> EEG-predicted fMRI...')
        yhat, best_alpha, coef = ridge_gcv_batched(F_train[None], y2, F_test[None], alphas,
                                                   scoring=self.scoring, return_coef=True)
        yhat = yhat[0]

        # Channel patterns of the feature-explained part of the EEG-based prediction:
        # z = stage-2 fitted values on the training videos (the intercept does not
        # change a correlation)
        z = (F_train - F_train.mean(axis=0)) @ coef[0]
        z = z.reshape(n_train, n_time, n_target).transpose(1, 0, 2)
        Xz, _ = standardize(X_train, X[:, ~is_train], axis=1)
        self.save_patterns(times, targets, channel_correlation(Xz, z), best_alpha[0])
        scores = BATCHED_SCORES[self.scoring](y_test2, yhat).reshape(n_time, n_target)
        r2 = batched_r2(y_test2, yhat).reshape(n_time, n_target)
        r = batched_pearsonr(y_test2, yhat).reshape(n_time, n_target)

        # Null: shuffle the feature across training videos and refit stage 2.
        # Reordering the feature rows by a permutation is the same fit as reordering
        # the targets by its inverse, which is what ridge_gcv_permuted does.
        print('Permutation (refit stage 2)...')
        perm_inds = resample_indices(n_train, n_perm=self.n_perm, kind='perm')
        null = ridge_gcv_permuted(F_train[None], y2, F_test[None], y_test2, alphas, perm_inds,
                                  score=self.scoring, chunk=25)[0]
        null = null.reshape(n_time, n_target, self.n_perm)
        return (scores, r2, r, cv_score, best_alpha[0].reshape(n_time, n_target), null)

    def reorganize_results(self, times, targets, scores, r2, r, cv_score, best_alpha, null):
        n_time, n_target = scores.shape
        results = pd.DataFrame({'time': np.repeat(times, n_target),
                                'fmri_subj_id': np.tile(targets.fmri_subj_id.to_numpy(), n_time),
                                'roi_name': np.tile(targets.roi_name.to_numpy(), n_time),
                                'value': scores.ravel(), 'r2': r2.ravel(), 'r': r.ravel(),
                                'cv_score': cv_score.ravel(), 'alpha': best_alpha.ravel()})
        null_df = pd.DataFrame(null.reshape(n_time * n_target, -1),
                               columns=[f'null_perm_{i}' for i in range(self.n_perm)])
        return pd.concat([results, null_df], axis=1)

    def run(self):
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        X, Y, features, is_train, times, targets = self.load_data()
        out = self.regression(X, Y, features, is_train, times, targets)
        results = self.reorganize_results(times, targets, *out)
        print(results[['time', 'fmri_subj_id', 'roi_name', 'value', 'cv_score', 'alpha']].head())
        results.to_parquet(self.out_name, index=False)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Back-to-back regression: EEG -> fMRI, then feature -> EEG-predicted fMRI')
    parser.add_argument('--fmri_dir', '-f', type=str, help='fMRI benchmarks directory',
                        default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--eeg_file', '-e', type=str, help='preprocessed EEG file',
                        default='data/interim/eegPreprocessing/all_trials/sub-06.parquet')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/Back2Back')
    parser.add_argument('--betas_dir', type=str, help='directory for the EEG channel patterns',
                        default='data/interim/B2BBetas')
    parser.add_argument('--alexnet', '-a', type=str, help='AlexNet activation file',
                        default='data/interim/AlexNetActivations/alexnet_conv2.npy')
    parser.add_argument('--motion_energy', '-m', type=str, help='Motion energy activation file',
                        default='data/interim/MotionEnergyActivations/motion_energy.npy')
    parser.add_argument('--feature', '-x', type=str, default='["alexnet"]',
                        help='JSON list of features for the second regression')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='cross-validation folds for stage 1 (within the training videos)')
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
    Back2Back(args).run()


if __name__ == '__main__':
    main()
