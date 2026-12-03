"""Decoding weights and activation patterns of the EEG -> fMRI ROI decoding
(touchstone fit, scripts/fmri_regression.py), per EEG participant.

The fit is the one in fMRIRegression.standard_regression (Pearson path), without
the permutation columns: fMRIRegression.load_and_validate / split_and_norm for the
data (EEG averaged over repetitions, train/test split, feature_scaler z-scoring
with the training videos' mean and SD), original fracridge ROIs
(data/interim/ReorganizefMRI), targets = the ROI means of each fMRI participant,
and src.regression.ridge (deepjuice TorchRidgeGCV, no intercept, alpha per target
by leave-one-out Pearson over logspace(-1, 7, 33), no PCA rotation). The weights are
that fit's coef_ (ridge(..., return_betas=True)); its test predictions are
X_test @ beta, and the held-out Pearson r is saved for checking against
data/interim/fMRIRegressionTS.

Saved to --betas_dir/<sub>_roi_betas.parquet, one row per time x channel x target:
  beta     ridge weight (z-scored EEG -> z-scored ROI response)
  pattern  activation pattern (Haufe et al., 2014) for a unit-variance decoded
           signal: cov(X_train) @ beta / sd(X_train @ beta), i.e. on the z-scored
           EEG each channel's correlation with the decoded signal (training videos)
  alpha    chosen ridge penalty; r  held-out Pearson r of that fit

Ported from the elife-revisions version (there inside fmri_regression.py), which
used GLMsingle ROIs, an intercept, alpha by leave-one-out squared error and R^2.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from fmri_regression import fMRIRegression
from src.regression import ridge
from src.stats import compute_score
from src.tools import dict_to_tensor


def activation_patterns(X_train, coef):
    """cov(X) @ coef / sd(X @ coef) on the training data: (n, p) data and (p, t)
    weights -> (p, t). Same as elife src.regression.activation_patterns for one time point."""
    Xc = X_train - X_train.mean(axis=0, keepdims=True)
    n = Xc.shape[0]
    cov = Xc.T @ Xc / (n - 1)
    sd_hat = (Xc @ coef).std(axis=0, ddof=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return cov @ coef / sd_hat[None, :]


def fit_betas(args):
    reg = fMRIRegression(SimpleNamespace(
        roi_mean=True, alpha_start=args.alpha_start, alpha_stop=args.alpha_stop,
        n_alphas=args.n_alphas, scoring='pearsonr', n_perm=0, out_dir=args.betas_dir,
        eeg_file=args.eeg_file, smoothing=False, fmri_dir=args.fmri_dir, rois=None))
    behavior, data, fmri_meta, time_map = reg.load_and_validate()
    first = next(iter(data['eeg']))
    channels = data['eeg'][first].columns.to_numpy()   # strip_eeg pivot: column order of X
    train, test = reg.split_and_norm(behavior, data)
    y_train, y_true, _ = dict_to_tensor(train, test, ['fmri'])

    out = []
    for time_ind in tqdm(train['eeg'].keys(), total=len(train['eeg']), desc='ROI betas'):
        X_train, X_test = train['eeg'][time_ind], test['eeg'][time_ind]
        assert X_train.shape[1] == len(channels), 'feature_scaler dropped a constant channel'
        fit = ridge(X_train, y_train, X_test, alpha_start=args.alpha_start, alpha_stop=args.alpha_stop,
                    n_alphas=args.n_alphas, device='cpu', rotate_x=False,
                    return_alpha=True, return_betas=True)
        beta = fit['betas']                                         # (channel, target)
        assert torch.equal(fit['yhat'], X_test.matmul(beta)), 'predictions are not X_test @ beta'
        r = compute_score(y_true, fit['yhat'], score_type='pearsonr').cpu().numpy()
        beta = beta.cpu().numpy()
        pattern = activation_patterns(X_train.cpu().numpy(), beta)
        n_chan, n_target = beta.shape
        out.append(pd.DataFrame({
            'time': time_map[time_ind],
            'channel': np.repeat(channels, n_target),
            'fmri_subj_id': np.tile(fmri_meta.subj_id.to_numpy(), n_chan),
            'roi_name': np.tile(fmri_meta.roi_name.to_numpy(), n_chan),
            'beta': beta.ravel(), 'pattern': pattern.ravel(),
            'alpha': np.tile(fit['alpha'].cpu().numpy(), n_chan),
            'r': np.tile(r, n_chan)}))
    return pd.concat(out, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description='Weights and activation patterns of the EEG -> fMRI ROI decoding')
    parser.add_argument('--eeg_file', '-e', type=str,
                        default='data/interim/eegPreprocessing/all_trials/sub-01.parquet')
    parser.add_argument('--fmri_dir', '-f', type=str, default='data/interim/ReorganizefMRI')
    parser.add_argument('--betas_dir', '-o', type=str, default='data/interim/ROIBetasTS')
    parser.add_argument('--alpha_start', type=int, default=-1)
    parser.add_argument('--alpha_stop', type=int, default=7)
    parser.add_argument('--n_alphas', type=int, default=33)
    args = parser.parse_args()
    Path(args.betas_dir).mkdir(exist_ok=True, parents=True)
    df = fit_betas(args)
    stem = Path(args.eeg_file).name.split('.parquet')[0]
    out_file = f'{args.betas_dir}/{stem}_roi_betas.parquet'
    df.to_parquet(out_file, index=False)
    print(df.head())
    print(f'Saved {out_file}\nfinished')


if __name__ == '__main__':
    main()
