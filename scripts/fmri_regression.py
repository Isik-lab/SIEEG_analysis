import argparse
import pandas as pd
import matplotlib.pyplot as plt
from src import loading, regression, tools, stats
import torch
from pathlib import Path
import numpy as np
from src.stats import resample_indices
from src.regression import ridge, feature_scaler, ols, ridge_gcv_batched
import json
from tqdm import tqdm
from src.stats import compute_score
from src.tools import dict_to_tensor


class fMRIRegression:
    def __init__(self, args):
        self.process = 'fMRIRegression'
        self.roi_mean = args.roi_mean
        self.alpha_start = args.alpha_start
        self.alpha_stop = args.alpha_stop
        self.n_alphas = args.n_alphas
        self.scoring = args.scoring
        self.n_perm = args.n_perm
        self.device = 'cpu'  # always CPU: a visible GPU changed numerics and broke writing results
        self.out_dir = args.out_dir
        self.eeg_file = args.eeg_file
        self.smoothing = args.smoothing
        if self.roi_mean:
            self.out_name = f'{self.out_dir}/{self.eeg_file.split("/")[-1].split(".parquet")[0]}_rois.parquet'
        elif not self.roi_mean:
            self.out_name = f'{self.out_dir}/{self.eeg_file.split("/")[-1].split(".parquet")[0]}_full-brain'
        print(vars(self)) 
        self.fmri_dir = args.fmri_dir
        self.rois = getattr(args, 'rois', None)  # roi_mean only: subset of ROIs to fit
        self.behavior_categories = {'expanse': 'rating-expanse', 'object': 'rating-object',
                                    'agent_distance': 'rating-agent_distance', 'facingness': 'rating-facingness',
                                    'joint_action': 'rating-joint_action', 'communication': 'rating-communication',
                                    'valence': 'rating-valence', 'arousal': 'rating-arousal'}

    def load_and_validate(self):
        behavior = loading.load_behavior(self.fmri_dir)
        fmri, fmri_meta = loading.load_fmri(self.fmri_dir, roi_mean=self.roi_mean, smoothing=self.smoothing)
        if self.roi_mean and self.rois:
            # columns of fmri are in the row order of fmri_meta (both sorted by subject, then ROI)
            keep = fmri_meta['roi_name'].isin(self.rois).to_numpy()
            if set(self.rois) - set(fmri_meta['roi_name']):
                raise ValueError(f'ROIs not found: {set(self.rois) - set(fmri_meta.roi_name)}')
            fmri, fmri_meta = fmri.loc[:, keep], fmri_meta[keep].reset_index(drop=True)
            print(f'Fitting {keep.sum()} targets: {sorted(self.rois)}')
        
        # Check EEG trials 
        eeg_raw = loading.load_eeg(self.eeg_file)
        eeg_raw = eeg_raw.groupby(['channel', 'time', 'video_name']).mean(numeric_only=True)
        eeg_raw = eeg_raw.reset_index().drop(columns=['trial', 'repitition', 'even'])
        eeg_filtered, behavior, [fmri] = loading.check_videos(eeg_raw, behavior, [fmri])
        eeg_filtered['time_ind'] = eeg_filtered['time_ind'].astype('int')
        
        # Transform EEG to dict 
        eeg = {}
        iterator = tqdm(eeg_filtered.groupby('time_ind'), total=eeg_filtered.time_ind.nunique(), desc='EEG to numpy')
        time_map = {}
        for time_ind, time_df in iterator:
            eeg[time_ind] = loading.strip_eeg(time_df)
            time_map[time_ind] = time_df.time.unique()[0]
        return behavior, {'eeg': eeg, 'fmri': fmri}, fmri_meta, time_map

    def split_and_norm(self, behavior, data):
        def apply_feature_scaler(train_dict, test_dict, device):
            def recursive_apply(train_subdict, test_subdict):
                for key in train_subdict.keys():
                    if isinstance(train_subdict[key], dict):
                        # Recursively apply to sub-dictionaries
                        recursive_apply(train_subdict[key], test_subdict[key])
                    else:
                        # Apply feature_scaler to the current value
                        train_subdict[key], test_subdict[key] = feature_scaler(train_subdict[key], test_subdict[key], device=device)
            recursive_apply(train_dict, test_dict)
        
        train, test = regression.train_test_split(behavior, data, behavior_categories=self.behavior_categories)
        apply_feature_scaler(train, test, device=self.device)
        return train, test

    def reorganize_results(self, scores, fmri_meta, time_map, scores_null=None, scores_var=None):
        results = pd.DataFrame(scores).transpose()
        temp_cols = [f'col{i}' for i in range(len(results.columns))]
        results.columns = temp_cols
        results = results.rename(index=time_map).reset_index()
        results = pd.melt(results, id_vars='index')
        results['fmri_subj_id'] = results.variable.replace({temp_col: subj_id for subj_id, temp_col in zip(fmri_meta.subj_id, temp_cols)})
        results['roi_name'] = results.variable.replace({temp_col: roi_name for roi_name, temp_col in zip(fmri_meta.roi_name, temp_cols)})
        results = results.rename(columns={'index': 'time'}).drop(columns='variable')

        if type(scores_null) != list: 
            scores_null_df = pd.DataFrame(scores_null.reshape(self.n_perm, -1).transpose(),
                                    columns=[f'null_perm_{i}' for i in range(self.n_perm)])
            scores_null_df[['fmri_subj_id', 'roi_name', 'time']] = results[['fmri_subj_id', 'roi_name', 'time']]
            scores_null_df.set_index(['fmri_subj_id', 'roi_name', 'time'], inplace=True)
            results = results.set_index(['fmri_subj_id', 'roi_name', 'time']).join(scores_null_df).reset_index()

        return results
    
    def standard_regression(self, train, test):
        """Fit at every time point. With roi_mean and n_perm > 0, also the refit
        permutation null: the training fMRI is shuffled across training videos
        (resample_indices, the same shuffles for every participant and time point)
        and the whole fit is redone. Each shuffle is fit as extra target columns:
        alpha is chosen per target and the fit has no other coupling between
        targets, so this equals refitting each shuffle on its own.

        Returns scores {time: (n_target,)} and, with roi_mean, the null
        (n_perm, n_target, n_time) ([] without permutations)."""
        y_train, y_true, _ = dict_to_tensor(train, test, ['fmri'])
        n_target = y_train.shape[1]
        n_perm = self.n_perm if self.roi_mean else 0
        y_fit = y_train
        if n_perm > 0:
            perm_inds = resample_indices(y_train.shape[0], n_perm=n_perm, kind='perm')
            y_fit = torch.cat([y_train] + [y_train[torch.from_numpy(p)] for p in perm_inds], dim=1)
        y_eval = y_true.repeat(1, 1 + n_perm)
        alphas = np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)

        scores, scores_null = {}, []
        for time_ind in tqdm(train['eeg'].keys(), total=len(train['eeg']),
                             desc='Predict fMRI from EEG', leave=True):
            X_train, X_test = train['eeg'][time_ind], test['eeg'][time_ind]
            if self.scoring == 'r2_score':
                # deepjuice's TorchRidgeGCV cannot choose alpha by R^2 (its scorer swaps
                # target and prediction and averages over targets), so R^2 fits use the
                # corrected ridge: intercept, alpha per target by LOO squared error
                # (= sklearn RidgeCV), as in the revision code.
                yhat, _ = ridge_gcv_batched(X_train.cpu().numpy()[None], y_fit.cpu().numpy(),
                                            X_test.cpu().numpy()[None], alphas, scoring='r2')
                y_pred = torch.from_numpy(yhat[0]).to(y_eval.device, y_eval.dtype)
            else:
                # No PCA rotation: with all components kept it is an orthogonal
                # rotation, which leaves ridge unchanged (checked: same alphas,
                # predictions within 1e-13)
                y_pred = ridge(X_train, y_fit, X_test,
                               alpha_start=self.alpha_start, alpha_stop=self.alpha_stop,
                               n_alphas=self.n_alphas, device=self.device,
                               rotate_x=False)['yhat']
            score = compute_score(y_eval, y_pred, score_type=self.scoring,
                                  adjusted=X_train.size()[1])
            scores[time_ind] = score[:n_target]
            if n_perm > 0:
                scores_null.append(score[n_target:].reshape(n_perm, n_target).cpu().numpy())
        if not self.roi_mean:
            return scores
        if n_perm > 0:
            scores_null = np.stack(scores_null, axis=2)            # (n_perm, n_target, n_time)
        return scores, scores_null

    def save_df(self, results):
        results.to_parquet(self.out_name, index=False)

    def mk_out_dir(self):
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)

    def save_indiv_times(self, scores, fmri_meta):
        for time_ind, score in scores.items():
            results = pd.DataFrame(score.cpu().detach().numpy(),
                                   index=fmri_meta['voxel_id'],
                                   columns=['value'])
            if time_ind == 0:
                print(results.head())
            results.to_parquet(f'{self.out_name}_time-{str(time_ind).zfill(3)}.parquet')

    def run(self):
        behavior, other_data, fmri_meta, time_map = self.load_and_validate()
        train, test = self.split_and_norm(behavior, other_data)
        self.mk_out_dir()
        if self.roi_mean:
            scores, scores_null = self.standard_regression(train, test)
            results = self.reorganize_results(scores, fmri_meta, time_map, scores_null)
            print(results.head())
            self.save_df(results)
        else:
            scores = self.standard_regression(train, test)
            results = self.save_indiv_times(scores, fmri_meta)
        print('finished')


def main():
    parser = argparse.ArgumentParser(description='Decoding behavior or fMRI from EEG responses')
    parser.add_argument('--fmri_dir', '-f', type=str, help='fMRI benchmarks directory',
                        default='data/interim/ReorganizefMRI')  # original (fracridge) ROIs
    parser.add_argument('--eeg_file', '-e', type=str, help='preprocessed EEG file',
                        default='data/interim/eegPreprocessing/all_trials/sub-06.parquet')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/fMRIRegression')
    parser.add_argument('--roi_mean', action=argparse.BooleanOptionalAction, default=True,
                        help='predict the roi mean response instead of voxelwise responses')
    parser.add_argument('--smoothing', action=argparse.BooleanOptionalAction, default=False,
                        help='smooth the voxelwise response')
    parser.add_argument('--alpha_start', type=int, default=-1,
                        help='starting value in log space for the ridge alpha penalty')
    parser.add_argument('--alpha_stop', type=int, default=7,
                        help='stopping value in log space for the ridge alpha penalty')      
    parser.add_argument('--n_alphas', type=int, default=33,
                        help='number of log-spaced alphas (0.25-decade steps for -1 to 7)')
    parser.add_argument('--scoring', type=str, default='pearsonr',
                        help='scoring function. Options are pearsonr, r2_score, r2_adj, or explained_variance')     
    parser.add_argument('--rois', type=str, nargs='+', default=None,
                        help='roi_mean only: fit only these ROIs (default: all)')
    parser.add_argument('--n_perm', type=int, default=1000,
                        help='number of refit permutations (training fMRI shuffled); only their mean, the chance level, is used')
    args = parser.parse_args()
    fMRIRegression(args).run()


if __name__ == '__main__':
    main()