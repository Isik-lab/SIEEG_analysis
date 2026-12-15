"""Effective dimensionality of the voxelwise EEG -> fMRI regression weights (response to
reviewers, R1 rec. 11). Refits the whole-brain regression (as run_whole_brain.sbatch:
voxelwise, 12 mm smoothed betas, ridge with alpha by leave-one-out Pearson over
logspace(-1, 7, 33), no PCA) for one EEG participant with the weights returned. At each time
point, each voxel's 64-channel weight vector is scaled to unit length and multiplied by its
test-set prediction r (negative r set to 0), and the participation ratio
(sum(lambda)^2 / sum(lambda^2)) of the voxel x channel matrix is computed separately for each
fMRI participant (as in the other analyses, fMRI participants are not pooled; average over them
downstream). Maximum = 64 (channels). Only the summary is saved, not the weights.
Output: --out_dir/<sub>_voxel_beta_dimensionality.csv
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


def participation_ratio(V):
    lam = np.linalg.eigvalsh(V.T @ V)
    lam = np.clip(lam, 0, None)
    return lam.sum() ** 2 / (lam ** 2).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eeg_file', '-e', type=str,
                        default='data/interim/eegPreprocessing/all_trials/sub-01.parquet')
    parser.add_argument('--fmri_dir', '-f', type=str, default='data/interim/ReorganizefMRI')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/EEGDimensionality')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    reg = fMRIRegression(SimpleNamespace(
        roi_mean=False, alpha_start=-1, alpha_stop=7, n_alphas=33, scoring='pearsonr', n_perm=0,
        out_dir=args.out_dir, eeg_file=args.eeg_file, smoothing=True, fmri_dir=args.fmri_dir,
        rois=None))
    behavior, data, fmri_meta, time_map = reg.load_and_validate()
    train, test = reg.split_and_norm(behavior, data)
    y_train, y_true, _ = dict_to_tensor(train, test, ['fmri'])

    fmri_subj = fmri_meta.subj_id.to_numpy()   # column order of data['fmri'] / y_train
    rows = []
    for time_ind in tqdm(train['eeg'].keys(), total=len(train['eeg']), desc='voxel betas'):
        X_train, X_test = train['eeg'][time_ind], test['eeg'][time_ind]
        fit = ridge(X_train, y_train, X_test, alpha_start=-1, alpha_stop=7, n_alphas=33,
                    device='cpu', rotate_x=False, return_alpha=True, return_betas=True)
        beta = fit['betas'].cpu().numpy().T                       # (voxel, channel)
        r = np.asarray(compute_score(y_true, fit['yhat'], score_type='pearsonr').cpu().numpy())
        norm = np.linalg.norm(beta, axis=1, keepdims=True)
        for subj in sorted(np.unique(fmri_subj)):
            ok = (fmri_subj == subj) & (norm[:, 0] > 0) & np.isfinite(r)
            w = np.clip(r[ok], 0, None)
            V = beta[ok] / norm[ok] * w[:, None]
            rows.append({'time': time_map[time_ind], 'fmri_subj_id': subj,
                         'ed_r_weighted': participation_ratio(V),
                         'ed_unweighted': participation_ratio(beta[ok] / norm[ok]),
                         'n_voxels': int(ok.sum()), 'n_voxels_r_pos': int((w > 0).sum()),
                         'mean_r': float(np.nanmean(r[fmri_subj == subj])),
                         'n_channels': beta.shape[1]})
    stem = Path(args.eeg_file).name.split('.parquet')[0]
    df = pd.DataFrame(rows); df.insert(0, 'sub', stem)
    df.to_csv(f'{args.out_dir}/{stem}_voxel_beta_dimensionality.csv', index=False)


if __name__ == '__main__':
    main()
