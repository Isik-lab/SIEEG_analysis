"""Feature and ROI decoding from single-trial EEG, with permutation nulls, on the GPU.

Two schemes (src/cv_decoding.py has the model):
  --scheme cv     repeated cross-validation over all 250 videos: 5 folds x 10 repeats;
                  folds hold out whole videos with all their trials; the partitions
                  depend only on the repeat (same for every participant)
  --scheme fixed  the fixed 200/50 train/test split of the current pipeline
  --scheme cv_avg4  repeated CV, 5 folds x 12 repeats, on video averages (one sample per
                  video, as the current pipeline). Every video averages 4 trials: train-set
                  videos all theirs (~4); each test-set video's trials are shuffled once per
                  participant and cut into 4 blocks of 4, repeat r using block r % 4 (each
                  block used 3 times). Not by presentation order: first/last presentations
                  identify the test set in the EEG (TrialPrototype/set_decoding.py).
cv and fixed: every training trial is a sample, weighted 1/(trials of its video); alpha per
time point and target by 5-fold leave-video-out CV inside the training videos; test
videos scored on the average of all their trials.

Scores (value, r2, null_perm_*): fixed: R^2 of the 50 test videos. cv: R^2 pooled over
all 250 held-out predictions of each repeat (every video is held out once per repeat),
averaged over the 10 repeats. Per-fold R^2 is kept as r2_fold (mean over the 50 folds,
with its null mean): it is hurt by chance differences between a fold's mean rating and
the training mean, which are the same for every participant. r: Pearson r, mean over
the splits.

Permutation null, 5000 shuffles, whole procedure refit (alpha choice included):
  cv     each shuffle relabels all 250 videos once (resample_indices(250, 5000)); the
         same relabeled dataset is used in every fold and repeat, and held-out videos
         are scored against their relabeled targets (Ojala & Garriga 2010). A shuffle
         applied separately inside each fold gives a null that is too narrow.
  fixed  as in the pipeline (ridge_gcv_permuted): the training targets shuffled across
         the 200 training videos (resample_indices(200, 5000)), the test videos scored
         against their real targets.
The shuffles are the same for every time point and participant (cluster correction).

Weights and activation patterns of the real fit, averaged over the splits (SD kept).
Targets, fit together: 9 feature ratings and the mean response of 8 ROIs x 4 fMRI
participants.

Group statistics (chance correction, bootstrap CIs over EEG participants, cluster-
corrected tests) come from plot_feature_decoding.py / plot_roi_decoding.py, which read
the merged files unchanged.

Modes:
  prep  SUB            parquet -> float32 trial cache (CPU), shared by both schemes
  fit   SUB [REPEAT]   cv: one repeat (all its folds); fixed: the single split (GPU)
  merge SUB            pipeline-format parquet files (CPU)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import loading
from src.decoding import load_eeg_trials, align_stimuli, load_fmri_rois

FEATURES = {'expanse': 'rating-expanse', 'object': 'rating-object',
            'agent_distance': 'rating-agent_distance', 'facingness': 'rating-facingness',
            'joint_action': 'rating-joint_action', 'communication': 'rating-communication',
            'valence': 'rating-valence', 'arousal': 'rating-arousal',
            'communication_500ms': 'communication_500ms'}
ALPHAS = np.logspace(-1, 7, 33)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def paths(args, sub):
    base, cache = Path(args.work_dir), Path(args.cache_dir)
    return {'X': cache / f'{sub}_trials.npy', 'meta': cache / f'{sub}_meta.npz',
            'fit': lambda r: base / 'fits' / f'{sub}_rep-{r:02d}.npz'}


def prep(args, sub):
    p = paths(args, sub)
    p['X'].parent.mkdir(parents=True, exist_ok=True)
    log(f'loading {args.eeg_dir}/{sub}.parquet')
    X, video, times, channels, split = load_eeg_trials(f'{args.eeg_dir}/{sub}.parquet')
    np.save(p['X'], X)
    np.savez(p['meta'], video=video, times=times, channels=channels,
             split_video=split.index.to_numpy(), split_label=split.to_numpy())
    log(f'saved {X.shape} to {p["X"]}')


def load_targets(args, videos, split):
    """(V, 9 + n_roi) targets in the order of `videos`, and their labels."""
    behavior = loading.load_behavior(args.fmri_dir).set_index('video_name')
    r500 = pd.read_csv(args.ratings_500ms).set_index('video_name')['communication_500ms']
    behavior = align_stimuli(behavior.join(r500, how='left'), videos, split)
    Yf = behavior[list(FEATURES.values())].to_numpy(dtype=np.float64)
    Yr, roi_targets = load_fmri_rois(args.fmri_dir, videos, label='roi_name')
    Y = np.concatenate([Yf, Yr], axis=1)
    if np.isnan(Y).any():
        raise ValueError('missing target values')
    return Y, roi_targets


def avg4_trials(video, videos, is_test, sub, repeat, n_quarters=4, k=4):
    """Trial indices for the 4-trial-average scheme: train-set videos keep all their
    trials; each test-set video uses k of its trials. Its trials are shuffled once per
    participant (seeded by participant number, never by presentation order) and cut into
    n_quarters blocks of k, taken around the shuffled list (so with 13-15 trials every
    trial is used about equally); repeat r uses block r % n_quarters."""
    rng = np.random.default_rng([int(sub.split('-')[1]), 4242])
    q = repeat % n_quarters
    keep = []
    for v, test in zip(videos, is_test):
        idx = np.flatnonzero(video == v)
        if test and len(idx) > k:
            idx = np.sort(rng.permutation(idx)[(k * q + np.arange(k)) % len(idx)])
        elif test:
            rng.permutation(idx)                    # keep the generator in step
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def fit(args, sub, repeat):
    import torch
    from src import cv_decoding as E
    p = paths(args, sub)
    out_file = p['fit'](repeat)
    if out_file.exists():
        log(f'{out_file} already exists; nothing to do')
        return
    out_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out_file.with_name(out_file.stem + '_checkpoint.npz')
    X = np.load(p['X'])
    meta = np.load(p['meta'], allow_pickle=True)
    videos = pd.Index(np.unique(meta['video']))
    split = pd.Series(meta['split_label'], index=meta['split_video'])
    Y, _ = load_targets(args, videos, split)
    V = len(videos)
    video = meta['video']
    if args.scheme == 'cv_avg4':
        is_test = (split.loc[videos] == 'test').to_numpy()
        rows = avg4_trials(video, videos, is_test, sub, repeat)
        X, video = X[:, rows], video[rows]
        log(f'4-trial averages: quarter {repeat % 4} of the test-set videos\' trials, '
            f'{len(rows)} trials kept')
    if args.scheme in ('cv', 'cv_avg4'):
        if V % args.n_folds:
            raise ValueError('the videos do not split into equal folds')
        splits = E.cv_splits(V, repeat, args.n_folds)
        perms = E.cv_perms(V, args.n_perm)
    else:
        is_train = (split.loc[videos] == 'train').to_numpy()
        train, test = np.flatnonzero(is_train), np.flatnonzero(~is_train)
        splits = [(train, test, 0)]
        perms = E.fixed_split_perms(V, train, args.n_perm)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f'{sub} {args.scheme} repeat {repeat}: {X.shape} trials, {V} videos, {Y.shape[1]} targets, '
        f'{len(splits)} split(s), {args.n_perm} shuffles, device {device}'
        + (f' ({torch.cuda.get_device_name()})' if device == 'cuda' else ''))
    data = E.TrialData(X, np.searchsorted(videos, video), V, device)
    del X
    t0 = time.time()
    out = E.run_splits(data, Y, splits, ALPHAS, perms, n_inner=args.n_inner, chunk=args.chunk,
                       log=log, checkpoint=str(checkpoint), pooled=args.scheme != 'fixed',
                       model='average' if args.scheme == 'cv_avg4' else 'single')
    log(f'took {time.time() - t0:.0f} s (this run)')
    tmp = out_file.with_name(out_file.stem + '.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(out_file)                       # atomic: merge never sees a partial file
    checkpoint.unlink(missing_ok=True)
    log(f'saved {out_file}')


def merge(args, sub):
    p = paths(args, sub)
    meta = np.load(p['meta'], allow_pickle=True)
    times, channels = meta['times'], meta['channels']
    videos = pd.Index(np.unique(meta['video']))
    split = pd.Series(meta['split_label'], index=meta['split_video'])
    _, roi_targets = load_targets(args, videos, split)
    n_rep = 1 if args.scheme == 'fixed' else args.n_repeats
    files = [p['fit'](r) for r in range(n_rep)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f'missing repeats: {missing}')
    acc, log_alpha = {}, []
    for f in files:
        d = np.load(f)
        for k in ('r2', 'r', 'coef', 'coef_sq', 'pattern', 'pattern_sq', 'r2_pooled'):
            if k in d.files:
                acc[k] = acc.get(k, 0) + d[k].astype(np.float64)
        log_alpha.append(d['log_alpha_folds'])
    n = sum(len(la) for la in log_alpha)                                  # number of splits
    m = {k: v / (n_rep if k == 'r2_pooled' else n) for k, v in acc.items()}
    alpha = 10 ** np.median(np.concatenate(log_alpha), axis=0)          # (T, K)
    sd = {k: (np.sqrt(np.clip(m[k + '_sq'] - m[k] ** 2, 0, None) * n / (n - 1)) if n > 1
              else np.full_like(m[k], np.nan)) for k in ('coef', 'pattern')}
    T, K = m['r'].shape
    nf = len(FEATURES)
    n_perm = m['r2'].shape[-1] - 1
    null_names = [f'null_perm_{i}' for i in range(n_perm)]

    def scores(cols, labels):
        # main score (value, r2, null_perm_*): fixed split: the test-set R^2; repeated CV:
        # R^2 pooled over each repeat's 250 held-out predictions, averaged over repeats.
        # Repeated CV also keeps the per-fold R^2 (mean over the 50 folds) and its null mean.
        main = m['r2_pooled'] if 'r2_pooled' in m else m['r2']
        r2 = main[:, cols]                                               # (T, k, 1 + P)
        df = pd.DataFrame({'time': np.repeat(times, len(cols))})
        for name, vals in labels.items():
            df[name] = np.tile(vals, T)
        df['value'] = r2[..., 0].ravel()
        df['r2'] = r2[..., 0].ravel()
        df['r'] = m['r'][:, cols].ravel()                                # mean over splits
        df['alpha'] = alpha[:, cols].ravel()
        if 'r2_pooled' in m:
            rf = m['r2'][:, cols]
            df['r2_fold'] = rf[..., 0].ravel()
            df['r2_fold_null_mean'] = rf[..., 1:].mean(-1).ravel()
        null = pd.DataFrame(r2[..., 1:].reshape(-1, n_perm).astype(np.float32), columns=null_names)
        return pd.concat([df, null], axis=1)

    def betas(cols, labels):
        n_ch = len(channels)
        df = pd.DataFrame({'time': np.repeat(times, n_ch * len(cols)),
                           'channel': np.tile(np.repeat(channels, len(cols)), T)})
        for name, vals in labels.items():
            df[name] = np.tile(vals, T * n_ch)
        for k in ('coef', 'pattern'):
            name = 'beta' if k == 'coef' else 'pattern'
            df[name] = m[k][:, :, cols].ravel()
            df[name + '_sd'] = sd[k][:, :, cols].ravel()
        df['alpha'] = np.repeat(alpha[:, None, cols], n_ch, axis=1).ravel()
        return df

    feat_cols = np.arange(nf)
    roi_cols = np.arange(nf, K)
    feat_labels = {'feature': list(FEATURES)}
    roi_labels = {'fmri_subj_id': roi_targets.fmri_subj_id.to_numpy(),
                  'roi_name': roi_targets.roi_name.to_numpy()}
    outputs = {f'{args.feature_dir}/{sub}_features.parquet': scores(feat_cols, feat_labels),
               f'{args.roi_dir}/{sub}_rois.parquet': scores(roi_cols, roi_labels),
               f'{args.feature_betas_dir}/{sub}_feature_betas.parquet': betas(feat_cols, feat_labels),
               f'{args.roi_betas_dir}/{sub}_roi_betas.parquet': betas(roi_cols, roi_labels)}
    for name, df in outputs.items():
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(name, index=False)
        log(f'saved {name} {df.shape}')
    if args.cleanup:
        for f in files:
            f.unlink()
        log('removed the per-repeat fits')


SCHEME_DEFAULTS = {
    'cv': {'work_dir': 'data/interim/CVDecoding', 'feature_dir': 'data/interim/FeatureRegressionCV',
           'roi_dir': 'data/interim/fMRIRegressionCV', 'feature_betas_dir': 'data/interim/FeatureBetasCV',
           'roi_betas_dir': 'data/interim/ROIBetasCV'},
    'fixed': {'work_dir': 'data/interim/SingleTrialDecoding',
              'feature_dir': 'data/interim/FeatureRegressionST', 'roi_dir': 'data/interim/fMRIRegressionST',
              'feature_betas_dir': 'data/interim/FeatureBetasST', 'roi_betas_dir': 'data/interim/ROIBetasST'},
    'cv_avg4': {'work_dir': 'data/interim/CVAvg4Decoding',
                'feature_dir': 'data/interim/FeatureRegressionCVA4', 'roi_dir': 'data/interim/fMRIRegressionCVA4',
                'feature_betas_dir': 'data/interim/FeatureBetasCVA4', 'roi_betas_dir': 'data/interim/ROIBetasCVA4'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('mode', choices=['prep', 'fit', 'merge'])
    parser.add_argument('sub', help='EEG participant, e.g. sub-06')
    parser.add_argument('repeat', nargs='?', type=int, help='fit only: repeat index')
    parser.add_argument('--eeg_dir', default='data/interim/eegPreprocessing/all_trials')
    parser.add_argument('--fmri_dir', default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--ratings_500ms', default='data/raw/annotations/annotations_w_500ms_ratings.csv')
    parser.add_argument('--scheme', choices=['cv', 'fixed', 'cv_avg4'], default='cv',
                        help='cv: repeated CV over all videos, single-trial training; fixed: the '
                             'fixed 200/50 split (single-trial training, pipeline-style null); '
                             'cv_avg4: repeated CV on video averages, test-set videos cut to 4 trials')
    parser.add_argument('--cache_dir', default='data/interim/CVDecoding/cache',
                        help='trial caches (shared by both schemes)')
    for key in SCHEME_DEFAULTS['cv']:
        parser.add_argument(f'--{key}', default=None, help='default depends on --scheme')
    parser.add_argument('--n_perm', type=int, default=5000)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--n_inner', type=int, default=5)
    parser.add_argument('--n_repeats', type=int, default=None, help='default: cv 10, cv_avg4 12')
    parser.add_argument('--chunk', type=int, default=200, help='shuffles per GPU batch')
    parser.add_argument('--cleanup', action=argparse.BooleanOptionalAction, default=True,
                        help='merge: delete the per-repeat fits (the trial cache is kept)')
    args = parser.parse_args()
    if args.n_repeats is None:
        args.n_repeats = 12 if args.scheme == 'cv_avg4' else 10
    for key, val in SCHEME_DEFAULTS[args.scheme].items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    if args.mode == 'prep':
        prep(args, args.sub)
    elif args.mode == 'fit':
        if args.repeat is None:
            if args.scheme != 'fixed':
                parser.error(f'fit with --scheme {args.scheme} needs a repeat index')
            args.repeat = 0
        fit(args, args.sub, args.repeat)
    else:
        merge(args, args.sub)


if __name__ == '__main__':
    main()
