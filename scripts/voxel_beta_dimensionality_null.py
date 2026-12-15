"""Chance level for the r-weighted effective dimensionality of the voxelwise EEG -> fMRI weights
(response to reviewers, R1 rec. 11), as for the paper's statistics: the regression is refit
after shuffling the training fMRI across training videos (resample_indices, the same shuffles
for every participant and time point), and the null weights are r-weighted with the null
predictions scored against the real test fMRI. To keep the cost close to one whole-brain fit,
a fixed random subset of --n_vox_per_subj voxels per fMRI participant (seed 0) is used, for the
real fit (perm = -1) and the --n_perm shuffles alike. Settings otherwise as
voxel_beta_dimensionality.py (12 mm smoothed betas, alpha by LOO Pearson over logspace(-1, 7, 33)).
As there, the ED is computed separately for each fMRI participant (not pooled).
Output: --out_dir/<sub>_voxel_beta_dimensionality_null.csv (time, perm, fmri_subj_id, ed_r_weighted).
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
from src.stats import compute_score, resample_indices
from src.tools import dict_to_tensor


def weighted_ed(beta, r):
    """beta: (voxel, channel); r: (voxel,). Unit-length rows scaled by max(r, 0)."""
    norm = np.linalg.norm(beta, axis=1, keepdims=True)
    ok = (norm[:, 0] > 0) & np.isfinite(r)
    V = beta[ok] / norm[ok] * np.clip(r[ok], 0, None)[:, None]
    lam = np.clip(np.linalg.eigvalsh(V.T @ V), 0, None)
    return lam.sum() ** 2 / (lam ** 2).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eeg_file', '-e', type=str,
                        default='data/interim/eegPreprocessing/all_trials/sub-01.parquet')
    parser.add_argument('--fmri_dir', '-f', type=str, default='data/interim/ReorganizefMRI')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/EEGDimensionality')
    parser.add_argument('--n_vox_per_subj', type=int, default=2500)
    parser.add_argument('--n_perm', type=int, default=20)
    args = parser.parse_args()
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)

    reg = fMRIRegression(SimpleNamespace(
        roi_mean=False, alpha_start=-1, alpha_stop=7, n_alphas=33, scoring='pearsonr', n_perm=0,
        out_dir=args.out_dir, eeg_file=args.eeg_file, smoothing=True, fmri_dir=args.fmri_dir,
        rois=None))
    behavior, data, fmri_meta, time_map = reg.load_and_validate()
    rng = np.random.default_rng(0)
    cols = np.sort(np.concatenate([
        rng.choice(np.where(fmri_meta.subj_id.to_numpy() == s)[0], args.n_vox_per_subj, replace=False)
        for s in sorted(fmri_meta.subj_id.unique())]))
    data['fmri'] = data['fmri'].iloc[:, cols]
    fmri_subj = fmri_meta.subj_id.to_numpy()[cols]
    train, test = reg.split_and_norm(behavior, data)
    y_train, y_true, _ = dict_to_tensor(train, test, ['fmri'])
    n_vox = y_train.shape[1]
    perm_inds = resample_indices(y_train.shape[0], n_perm=args.n_perm, kind='perm')
    y_fit = torch.cat([y_train] + [y_train[torch.from_numpy(p)] for p in perm_inds], dim=1)
    y_eval = y_true.repeat(1, 1 + args.n_perm)

    rows = []
    for time_ind in tqdm(train['eeg'].keys(), total=len(train['eeg']), desc='voxel betas null'):
        X_train, X_test = train['eeg'][time_ind], test['eeg'][time_ind]
        fit = ridge(X_train, y_fit, X_test, alpha_start=-1, alpha_stop=7, n_alphas=33,
                    device='cpu', rotate_x=False, return_alpha=True, return_betas=True)
        beta = fit['betas'].cpu().numpy().T                          # (target, channel)
        r = np.asarray(compute_score(y_eval, fit['yhat'], score_type='pearsonr').cpu().numpy())
        for k in range(1 + args.n_perm):
            b, rk = beta[k * n_vox:(k + 1) * n_vox], r[k * n_vox:(k + 1) * n_vox]
            for subj in sorted(np.unique(fmri_subj)):
                m = fmri_subj == subj
                rows.append({'time': time_map[time_ind], 'perm': k - 1, 'fmri_subj_id': subj,
                             'ed_r_weighted': weighted_ed(b[m], rk[m])})
    stem = Path(args.eeg_file).name.split('.parquet')[0]
    df = pd.DataFrame(rows); df.insert(0, 'sub', stem)
    df.to_csv(f'{args.out_dir}/{stem}_voxel_beta_dimensionality_null.csv', index=False)


if __name__ == '__main__':
    main()
