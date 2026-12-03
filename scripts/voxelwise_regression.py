"""Whole-brain (voxelwise) EEG -> fMRI decoding and back-to-back regression in
time windows, with cluster correction over space within each fMRI participant.

The EEG is averaged within a time window [start, start + length) ms (after the
average over repetitions), and one model is fit per window. Everything else
matches the ROI analyses:

  decoding    fmri_regression.py: EEG (64 channels) -> each voxel, ridge with an
              unpenalized intercept, alpha per voxel by leave-one-out squared
              error over np.logspace(-1, 7, 33), z-scoring with the training
              videos' statistics, held-out R^2
  back2back   back_to_back.py: stage 1 is 5-fold EEG -> fMRI within the training
              videos (out-of-fold EEG-predicted fMRI for every training video);
              stage 2 fits the feature to that and is scored against the real
              test fMRI

Permutation null (same shuffles for every EEG participant and window):
  decoding    the training fMRI is shuffled across training videos and refit
  back2back   the feature is shuffled across training videos and stage 2 refit

Statistics, separately for each fMRI participant (inference over stimuli, as in
the ROI analyses, with clusters over space instead of time):
  - chance-corrected R^2: each EEG participant's R^2 minus their mean null,
    averaged over EEG participants; the null for each shuffle is the average
    over EEG participants of that shuffle's R^2, corrected the same way
  - voxelwise one-tailed p against that null
  - cluster mass correction: voxels with p < .01 (--cluster_alpha) are grouped into connected
    clusters in the participant's volume (26-connectivity); a cluster's mass is
    the sum of its chance-corrected R^2, compared with the largest cluster mass
    of every shuffle (src/stats.compute_null_clusters, in 3D)

Outputs, in --out_dir, named <analysis>[_feature-<f>]_win-<start>:
  .parquet      one row per voxel: voxel_id, fmri_subj_id, i/j/k_index, score
                (chance-corrected R^2), raw_r2, p, cluster_p, significant
  _subjects.npz per EEG participant: r2, r, alpha and mean null per voxel
  _null.npy     chance-corrected group null (voxel, perm), float16 (--save_null)
  _sub-0X_stat-{score,sig}.nii.gz  maps for plotting, in each participant's
                T1w space (affine of the reliability statmap)

Run `--cache_eeg` once first: it saves each EEG participant's window means for
every 50 ms window from -200 to 1000 ms (loading the full EEG is slow).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import torch
from scipy import ndimage
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from tqdm import tqdm

from src.decoding import load_eeg_array, standardize, align_stimuli
from src.loading import fmri_reference
from src.regression import ridge_gcv_torch, ridge_gcv_permuted
from src.stats import batched_pearsonr, batched_r2, calculate_p, resample_indices
from back_to_back import Back2Back, RATED, MODELS  # prepare_features, feature lists

EEG_SUBS = [s for s in range(1, 22) if s != 7]


def cache_eeg_windows(eeg_file, out_file, edges):
    """Window means of the EEG: X (n_window, n_video, n_channel) with window
    starts edges[:-1], plus the video names and train/test split."""
    X, times, videos, channels, split = load_eeg_array(eeg_file)
    Xw = np.stack([X[(times >= lo) & (times < hi)].mean(axis=0)
                   for lo, hi in zip(edges[:-1], edges[1:])])
    tmp = f'{out_file}.tmp.npz'
    np.savez(tmp, X=Xw, starts=edges[:-1], videos=np.asarray(videos), channels=channels,
             split=split.loc[videos].to_numpy())
    os.replace(tmp, out_file)


def cluster_masses(stat, mask, volume_index, shape, structure):
    """Label the voxels in `mask` in 3D and return (labels per voxel, mass per
    cluster), where the mass is the sum of `stat` over the cluster."""
    vol = np.zeros(shape, dtype=bool)
    vol[volume_index] = mask
    labels, n = ndimage.label(vol, structure=structure)
    vox_labels = labels[volume_index]
    if n == 0:
        return vox_labels, np.zeros(0)
    return vox_labels, ndimage.sum(stat, vox_labels, index=np.arange(1, n + 1))


def spatial_cluster_correction(score, p, null, volume_index, shape, alpha=0.05):
    """3D cluster mass correction, the spatial version of src/stats.cluster_correction.

    score (vox,), p (vox,), null (vox, perm) for one fMRI participant.
    Returns the cluster p of each voxel's cluster (1 where p >= alpha) and the size of
    the largest null cluster mass at the 95th percentile (for logging)."""
    structure = ndimage.generate_binary_structure(3, 3)        # 26-connectivity
    n_perm = null.shape[1]
    # p of each shuffle against all shuffles, from ranks (as compute_null_clusters)
    p_all = (n_perm - rankdata(null, axis=1, method='min') + 1) / n_perm
    null_max = np.zeros(n_perm)
    for i in range(n_perm):
        _, masses = cluster_masses(null[:, i], p_all[:, i] < alpha, volume_index, shape, structure)
        null_max[i] = masses.max() if len(masses) else 0
    labels, masses = cluster_masses(score, p < alpha, volume_index, shape, structure)
    # 1 outside clusters: with a cluster-forming threshold below .05, keeping the
    # voxel p there (as src/stats.cluster_correction does) would mark
    # uncorrected voxels with alpha <= p < .05 as significant
    cluster_p = np.ones_like(p)
    for c, mass in enumerate(masses, start=1):
        cluster_p[labels == c] = ((null_max >= mass).sum() + 1) / (n_perm + 1)
    return cluster_p, np.percentile(null_max, 95)


class VoxelwiseRegression:
    def __init__(self, args):
        self.args = args
        self.analysis = args.analysis
        self.feature = args.feature
        self.start, self.length = args.window_start, args.window_len
        self.alphas = np.logspace(args.alpha_start, args.alpha_stop, args.n_alphas)
        self.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.out_dir = args.out_dir
        self.cache_dir = args.cache_dir
        name = self.analysis if self.analysis == 'decoding' else f'back2back_feature-{self.feature}'
        self.stem = f'{self.out_dir}/{name}_win-{str(self.start).zfill(3)}'
        if self.analysis == 'back2back' and self.feature not in set(RATED) | set(MODELS):
            raise ValueError(f'unknown feature: {self.feature}')
        print({k: v for k, v in vars(self).items() if k != 'args'})

    # ---------------------------------------------------------------- data
    def load_fmri(self):
        d = self.args.fmri_dir
        name = 'response_data_smoothed' if self.args.smoothing else 'response_data'
        print(f'Loading {name}...', flush=True)
        response = pd.read_csv(f'{d}/{name}.csv.gz').to_numpy()
        stimuli = pd.read_csv(f'{d}/stimulus_data.csv')
        metadata = pd.read_csv(f'{d}/metadata.csv')
        if response.shape != (len(metadata), len(stimuli)):
            raise ValueError(f'{name} shape {response.shape} does not match metadata/stimulus_data')
        return pd.DataFrame(response.T, index=stimuli.video_name.to_numpy()), stimuli, metadata

    def load_eeg(self, sub):
        f = np.load(f'{self.cache_dir}/sub-{str(sub).zfill(2)}.npz', allow_pickle=True)
        w = np.flatnonzero(f['starts'] == self.start)
        if len(w) != 1 or self.length != self.args.cache_step:
            raise ValueError(f'window {self.start}+{self.length} ms is not in the EEG cache')
        videos = pd.Index(f['videos'])
        return f['X'][w[0]], videos, pd.Series(f['split'], index=videos)

    def load_feature(self, stimuli, videos, is_train):
        if self.feature in RATED:
            F = stimuli.set_index('video_name').loc[videos, [RATED[self.feature]]].to_numpy(dtype=float)
        else:
            path = {'alexnet': self.args.alexnet, 'moten': self.args.motion_energy}[self.feature]
            act = np.load(path)
            F = pd.DataFrame(act, index=stimuli.video_name.to_numpy()).loc[videos].to_numpy(dtype=float)
        # same z-scoring (and PCA for model activations) as back_to_back.py
        return Back2Back.prepare_features(None, {self.feature: F}, is_train)

    # ------------------------------------------------------------ fitting
    def permuted(self, X_train, y_train, X_test, y_test, perms):
        """ridge_gcv_permuted in chunks of voxels -> (vox, perm) float32."""
        n_vox, step = y_train.shape[1], self.args.vox_chunk
        null = np.zeros((n_vox, len(perms)), dtype=np.float32)
        for a in range(0, n_vox, step):
            null[a:a + step] = ridge_gcv_permuted(X_train[None], y_train[:, a:a + step], X_test[None],
                                                  y_test[:, a:a + step], self.alphas, perms,
                                                  device=self.device, chunk=self.args.perm_chunk,
                                                  dtype=self.args.perm_dtype)[0]
        return null

    def fit(self, X_train, y_train, X_test):
        """ridge_gcv_batched on the GPU (src/regression.ridge_gcv_torch, same model)."""
        return ridge_gcv_torch(X_train, y_train, X_test, self.alphas, device=self.device,
                               chunk=self.args.vox_chunk)

    def stage1(self, X_train, Y_train):
        """back_to_back.Back2Back.stage1 for one window: out-of-fold EEG-predicted
        fMRI for every training video (k-fold, standardized within each fold)."""
        yhat_train = np.zeros(Y_train.shape)
        for tr, te in KFold(n_splits=self.args.n_folds).split(np.arange(len(Y_train))):
            Xa, Xb = standardize(X_train[tr], X_train[te], axis=0)
            Ya, _ = standardize(Y_train[tr], Y_train[te], axis=0)
            yhat_train[te] = self.fit(Xa, Ya, Xb)[0]
        return yhat_train

    def fit_subject(self, Xw, Y, is_train, F, perms):
        if self.analysis == 'decoding':
            X_train, X_test = standardize(Xw[is_train], Xw[~is_train], axis=0)
            Y_train, Y_test = standardize(Y[is_train], Y[~is_train], axis=0)
            yhat, alpha = self.fit(X_train, Y_train, X_test)
            null = self.permuted(X_train, Y_train, X_test, Y_test, perms)
        else:
            _, Y_test = standardize(Y[is_train], Y[~is_train], axis=0)
            yhat_train = self.stage1(Xw[is_train], Y[is_train])
            F_train, F_test = F
            yhat, alpha = self.fit(F_train, yhat_train, F_test)
            # shuffling the feature rows = shuffling the stage 2 targets (inverse order)
            null = self.permuted(F_train, yhat_train, F_test, Y_test, perms)
        return batched_r2(Y_test, yhat), batched_pearsonr(Y_test, yhat), alpha, null

    # -------------------------------------------------------------- stats
    def stats(self, r2, null_sum, subj_null_mean, metadata):
        n_subj, n_perm = r2.shape[0], null_sum.shape[1]
        score = (r2 - subj_null_mean).mean(axis=0)
        null = null_sum / n_subj - subj_null_mean.mean(axis=0)[:, None]      # (vox, perm)
        p = calculate_p(null.T, score, n_perm, 'greater')
        cluster_p = np.ones_like(p)
        for subj, meta in metadata.groupby('subj_id'):
            v = meta.voxel_id.to_numpy()
            shape = self.statmap(subj).shape
            index = tuple(meta[f'{x}_index'].to_numpy() for x in 'ijk')
            cluster_p[v], thresh = spatial_cluster_correction(score[v], p[v], null[v], index, shape,
                                                              alpha=self.args.cluster_alpha)
            print(f'fMRI sub-{str(subj).zfill(2)}: {(p[v] < self.args.cluster_alpha).sum()} voxels '
                  f'p < {self.args.cluster_alpha}, {(cluster_p[v] < 0.05).sum()} in significant '
                  f'clusters (95th pct null cluster mass {thresh:.3g})', flush=True)
        return score, p, cluster_p, null

    def statmap(self, subj):
        return fmri_reference(self.args.fmri_dir, subj, self.args.raw_dir)

    def save_nifti(self, results):
        for subj, df in results.groupby('fmri_subj_id'):
            ref = self.statmap(subj)
            index = tuple(df[f'{x}_index'].to_numpy() for x in 'ijk')
            for stat, values in [('score', df.score.to_numpy()), ('sig', df.significant.to_numpy())]:
                vol = np.zeros(ref.shape, dtype=np.float32)
                vol[index] = values
                nib.save(nib.Nifti1Image(vol, ref.affine, ref.header),
                         f'{self.stem}_sub-{str(subj).zfill(2)}_stat-{stat}.nii.gz')

    # ---------------------------------------------------------------- run
    def run(self):
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        response, stimuli, metadata = self.load_fmri()
        subs = self.args.eeg_subs
        n_vox = response.shape[1]
        r2 = np.zeros((len(subs), n_vox), dtype=np.float32)
        r, alpha, subj_null_mean = np.zeros_like(r2), np.zeros_like(r2), np.zeros_like(r2)
        null_sum, perms = None, None
        for i, sub in enumerate(tqdm(subs, desc='EEG participants')):
            Xw, videos, split = self.load_eeg(sub)
            stim = align_stimuli(stimuli.set_index('video_name'), videos, split)
            is_train = (stim['stimulus_set'] == 'train').to_numpy()
            if perms is None:
                perms = resample_indices(is_train.sum(), n_perm=self.args.n_perm, kind='perm')
                null_sum = np.zeros((n_vox, self.args.n_perm), dtype=np.float64)
            Y = response.loc[videos].to_numpy()
            F = self.load_feature(stimuli, videos, is_train) if self.analysis == 'back2back' else None
            r2[i], r[i], alpha[i], null = self.fit_subject(Xw, Y, is_train, F, perms)
            subj_null_mean[i] = null.mean(axis=1)
            null_sum += null
            print(f'sub-{str(sub).zfill(2)}: mean R2 {r2[i].mean():.4f}, '
                  f'max {r2[i].max():.4f}, mean null {subj_null_mean[i].mean():.4f}', flush=True)

        score, p, cluster_p, null = self.stats(r2, null_sum, subj_null_mean, metadata)
        results = pd.DataFrame({'voxel_id': metadata.voxel_id, 'fmri_subj_id': metadata.subj_id,
                                'roi_name': metadata.roi_name, 'stream_name': metadata.stream_name,
                                'i_index': metadata.i_index, 'j_index': metadata.j_index,
                                'k_index': metadata.k_index, 'window_start': self.start,
                                'window_len': self.length, 'score': score,
                                'raw_r2': r2.mean(axis=0), 'p': p, 'cluster_p': cluster_p,
                                'significant': cluster_p < 0.05})
        results.to_parquet(f'{self.stem}.parquet', index=False)
        np.savez(f'{self.stem}_subjects.npz', eeg_subs=np.array(subs), r2=r2, r=r, alpha=alpha,
                 null_mean=subj_null_mean)
        if self.args.save_null:
            np.save(f'{self.stem}_null.npy', null.astype(np.float16))
        self.save_nifti(results)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Voxelwise EEG -> fMRI decoding / back-to-back in time windows')
    parser.add_argument('--analysis', type=str, default='decoding', choices=['decoding', 'back2back'])
    parser.add_argument('--feature', '-x', type=str, default=None, help='back2back: one feature')
    parser.add_argument('--window_start', type=int, default=0, help='window start (ms)')
    parser.add_argument('--window_len', type=int, default=50, help='window length (ms)')
    parser.add_argument('--eeg_subs', type=json.loads, default=EEG_SUBS, help='JSON list of EEG participants')
    parser.add_argument('--eeg_dir', type=str, default='data/interim/eegPreprocessing/all_trials')
    parser.add_argument('--fmri_dir', '-f', type=str, default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--raw_dir', type=str, default='data/raw')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/VoxelwiseRegression')
    parser.add_argument('--smoothing', action=argparse.BooleanOptionalAction, default=True,
                        help='use the 12 mm FWHM smoothed voxel responses')
    parser.add_argument('--alexnet', '-a', type=str, default='data/interim/AlexNetActivations/alexnet_conv2.npy')
    parser.add_argument('--motion_energy', '-m', type=str,
                        default='data/interim/MotionEnergyActivations/motion_energy.npy')
    parser.add_argument('--n_folds', type=int, default=5, help='back2back stage 1 folds')
    parser.add_argument('--alpha_start', type=int, default=-1)
    parser.add_argument('--alpha_stop', type=int, default=7)
    parser.add_argument('--n_alphas', type=int, default=33)
    parser.add_argument('--n_perm', type=int, default=1000)
    parser.add_argument('--cluster_alpha', type=float, default=0.01,
                        help='voxelwise p threshold that forms clusters (0.01, a common fMRI '
                             'cluster-forming threshold; the ROI time clusters use 0.05)')
    parser.add_argument('--save_null', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--vox_chunk', type=int, default=20000)
    parser.add_argument('--perm_chunk', type=int, default=100)
    parser.add_argument('--perm_dtype', type=str, default='float64', choices=['float64', 'float32'],
                        help='precision of the permutation refits (the observed fit is float64)')
    parser.add_argument('--cache_eeg', action='store_true',
                        help='only cache the EEG window means of --eeg_subs, then exit')
    parser.add_argument('--cache_dir', type=str, default='data/interim/VoxelwiseRegression/eeg_windows',
                        help='EEG window means (written by --cache_eeg)')
    parser.add_argument('--cache_step', type=int, default=50, help='window length of the EEG cache (ms)')
    args = parser.parse_args()
    if args.cache_eeg:
        out = args.cache_dir
        Path(out).mkdir(parents=True, exist_ok=True)
        edges = np.arange(-200, 1000 + args.cache_step, args.cache_step)
        for sub in args.eeg_subs:
            s = str(sub).zfill(2)
            cache_eeg_windows(f'{args.eeg_dir}/sub-{s}.parquet', f'{out}/sub-{s}.npz', edges)
            print(f'cached sub-{s}', flush=True)
        return
    VoxelwiseRegression(args).run()


if __name__ == '__main__':
    main()
