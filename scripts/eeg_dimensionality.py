"""Spatial dimensionality of the EEG used as the predictor of fMRI ROI responses.

For each EEG participant and time point, the EEG of the training videos (averaged over
repetitions and z-scored per channel exactly as for the EEG -> fMRI regression, via
fMRIRegression.load_and_validate / split_and_norm) is decomposed with PCA across videos.
Reported: the number of components needed to explain 90/95/99% of the variance across
the 64 channels, and the participation ratio (sum(lambda)^2 / sum(lambda^2)).

Output: --out_dir/<sub>_eeg_dimensionality.csv (one row per time point).
Used only for the response to reviewers (Reviewer 1, recommendation 11).
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from fmri_regression import fMRIRegression


def dimensionality(X):
    """X: (videos, channels). Eigenvalues of the channel covariance across videos."""
    Xc = X - X.mean(axis=0, keepdims=True)
    lam = np.linalg.svd(Xc, compute_uv=False) ** 2
    frac = np.cumsum(lam) / lam.sum()
    out = {f'n_pc_{int(q * 100)}': int(np.searchsorted(frac, q) + 1) for q in (0.90, 0.95, 0.99)}
    out['participation_ratio'] = lam.sum() ** 2 / (lam ** 2).sum()
    out['n_channels'] = X.shape[1]
    out['n_videos'] = X.shape[0]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eeg_file', '-e', type=str,
                        default='data/interim/eegPreprocessing/all_trials/sub-01.parquet')
    parser.add_argument('--fmri_dir', '-f', type=str, default='data/interim/ReorganizefMRI')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/EEGDimensionality')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    reg = fMRIRegression(SimpleNamespace(
        roi_mean=True, alpha_start=-1, alpha_stop=7, n_alphas=33, scoring='pearsonr', n_perm=0,
        out_dir=args.out_dir, eeg_file=args.eeg_file, smoothing=False, fmri_dir=args.fmri_dir,
        rois=None))
    behavior, data, fmri_meta, time_map = reg.load_and_validate()
    train, _ = reg.split_and_norm(behavior, data)

    rows = []
    for time_ind, X in train['eeg'].items():
        X = X.cpu().numpy() if hasattr(X, 'cpu') else np.asarray(X)
        rows.append({'time_ind': time_ind, 'time': time_map[time_ind] if time_map is not None else time_ind,
                     **dimensionality(X)})
    stem = Path(args.eeg_file).name.split('.parquet')[0]
    df = pd.DataFrame(rows)
    df.insert(0, 'sub', stem)
    df.to_csv(f'{args.out_dir}/{stem}_eeg_dimensionality.csv', index=False)


if __name__ == '__main__':
    main()
