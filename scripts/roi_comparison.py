"""ROI comparison for one EEG participant: the four fmri_regression.py --n_perm 0
runs ({fracridge, glmsingle} ROIs x {pearsonr, r2_score}) in one process, with the
same results, written to the same files:
    <out_dir>/<roi_set>_<scoring>/<sub>_rois.parquet

Same results as four separate runs because:
  - the EEG is loaded, averaged and split once (it does not depend on the ROI set)
  - both ROI sets are fit together as one target matrix: alpha is chosen per
    target, the PCA rotation depends only on the EEG, and the fMRI z-scoring is per
    target, so each ROI's fit is unchanged
  - R^2: ridge_gcv_batched gets all time points as one batch; each batch entry is
    solved independently
Pearson fits use deepjuice TorchRidgeGCV per time point, as in fmri_regression.py.

    python scripts/roi_comparison.py -e data/interim/eegPreprocessing/all_trials/sub-01.parquet
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from fmri_regression import fMRIRegression
from src import loading
from src.regression import ridge, ridge_gcv_batched
from src.stats import compute_score
from src.tools import dict_to_tensor

DATA = '/orcd/data/ngk/001/users/emaliem/SIEEG_analysis/data/interim'
ROI_SETS = {'fracridge': f'{DATA}/ReorganizefMRI', 'glmsingle': f'{DATA}/ReorganizefMRI_glmsingle'}
SCORINGS = ['pearsonr', 'r2_score']


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--eeg_file', '-e', required=True)
    parser.add_argument('--out_dir', '-o', default=f'{DATA}/ROIComparison/touchstone')
    parser.add_argument('--alpha_start', type=int, default=-1)
    parser.add_argument('--alpha_stop', type=int, default=7)
    parser.add_argument('--n_alphas', type=int, default=33)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    stem = args.eeg_file.split('/')[-1].split('.parquet')[0]
    out_files = {(r, s): f'{args.out_dir}/{r}_{s}/{stem}_rois.parquet' for r in ROI_SETS for s in SCORINGS}
    if not args.overwrite and all(Path(f).exists() for f in out_files.values()):
        print('all outputs exist; nothing to do')
        return

    # fMRIRegression's own loading/splitting, run once per ROI set on the fMRI side
    regs, fmris, metas, behavior = {}, [], {}, None
    for roi_set, fmri_dir in ROI_SETS.items():
        reg = fMRIRegression(SimpleNamespace(
            roi_mean=True, alpha_start=args.alpha_start, alpha_stop=args.alpha_stop,
            n_alphas=args.n_alphas, scoring='pearsonr', n_perm=0, out_dir=args.out_dir,
            eeg_file=args.eeg_file, smoothing=False, fmri_dir=fmri_dir))
        # Always CPU: fMRIRegression picks cuda when a GPU is visible, which changes
        # numerics and breaks writing the outputs (some CPU nodes expose a GPU)
        reg.device = 'cpu'
        regs[roi_set] = reg
        b = loading.load_behavior(fmri_dir)
        fmri, meta = loading.load_fmri(fmri_dir, roi_mean=True)
        if behavior is None:
            eeg_raw = loading.load_eeg(args.eeg_file)
            eeg_raw = eeg_raw.groupby(['channel', 'time', 'video_name']).mean(numeric_only=True)
            eeg_raw = eeg_raw.reset_index().drop(columns=['trial', 'repitition', 'even'])
        eeg_filtered, b, [fmri] = loading.check_videos(eeg_raw, b, [fmri])
        if behavior is None:
            behavior = b
        elif not (b['video_name'].equals(behavior['video_name'])
                  and b['stimulus_set'].equals(behavior['stimulus_set'])):
            raise ValueError(f'{roi_set}: videos or train/test split differ between the ROI sets')
        fmris.append(fmri)
        metas[roi_set] = meta
    n_targets = [f.shape[1] for f in fmris]
    fmri = pd.concat(fmris, axis=1, ignore_index=True)

    eeg_filtered['time_ind'] = eeg_filtered['time_ind'].astype('int')
    eeg, time_map = {}, {}
    for time_ind, time_df in tqdm(eeg_filtered.groupby('time_ind'), total=eeg_filtered.time_ind.nunique(),
                                  desc='EEG to numpy'):
        eeg[time_ind] = loading.strip_eeg(time_df)
        time_map[time_ind] = time_df.time.unique()[0]

    reg = regs['fracridge']
    train, test = reg.split_and_norm(behavior, {'eeg': eeg, 'fmri': fmri})
    y_train, y_true, _ = dict_to_tensor(train, test, ['fmri'])
    if y_train.shape[1] != sum(n_targets):
        raise ValueError('feature_scaler dropped a constant fMRI target; the target mapping would break')
    times = list(train['eeg'].keys())

    # Pearson: deepjuice per time point, as in fmri_regression.py
    yhat = {}
    for t in tqdm(times, desc='Pearson fits (deepjuice)'):
        yhat[('pearsonr', t)] = ridge(train['eeg'][t], y_train, test['eeg'][t],
                                      alpha_start=args.alpha_start, alpha_stop=args.alpha_stop,
                                      n_alphas=args.n_alphas, device=reg.device, rotate_x=True)['yhat']
    # R^2: corrected ridge, all time points in one batch
    print('R^2 fits (corrected ridge, all time points)...')
    X_tr = np.stack([train['eeg'][t].cpu().numpy() for t in times])
    X_te = np.stack([test['eeg'][t].cpu().numpy() for t in times])
    yh, _ = ridge_gcv_batched(X_tr, y_train.cpu().numpy(), X_te,
                              np.logspace(args.alpha_start, args.alpha_stop, args.n_alphas), scoring='r2')
    for i, t in enumerate(times):
        yhat[('r2_score', t)] = torch.from_numpy(yh[i]).to(y_true.device, y_true.dtype)

    bounds = np.cumsum([0] + n_targets)
    for scoring in SCORINGS:
        scores = {t: compute_score(y_true, yhat[(scoring, t)], score_type=scoring) for t in times}
        for i, roi_set in enumerate(ROI_SETS):
            cols = slice(bounds[i], bounds[i + 1])
            results = regs[roi_set].reorganize_results({t: s[cols] for t, s in scores.items()},
                                                       metas[roi_set], time_map, [], [])
            Path(out_files[(roi_set, scoring)]).parent.mkdir(parents=True, exist_ok=True)
            results.to_parquet(out_files[(roi_set, scoring)], index=False)
            print(f'saved {out_files[(roi_set, scoring)]}')
    print('finished')


if __name__ == '__main__':
    main()
