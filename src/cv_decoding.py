"""Repeated cross-validation over videos with single-trial ridge, on the GPU.

Model (for one set S of training videos, all time points at once):
  every trial r of video v is a sample with weight w_r = 1 / n_v, so each video
  counts once. With these weights, the weighted ridge needs only
    xm  = mean over videos of the video means x_v                     (T, p)
    G   = sum_r w_r (x_r - xm)(x_r - xm)^T                            (T, p, p)
        = sum_v [(x_v - xm)(x_v - xm)^T + within-video scatter / n_v]
    C   = sum_v (x_v - xm)(y_v - ym)^T,  ym = mean over videos of y_v  (T, p, K)
  and coef(alpha) = (G + alpha I)^-1 C. G is the video-average covariance plus the
  trial-to-trial noise covariance, which is what single-trial training adds.
  With G = V diag(lam) V^T and Q = V^T C:
    prediction for video means X_E = ((X_E - xm) V / (lam + alpha)) Q + ym

  Identical (in exact arithmetic) to a weighted ridge on the trials, e.g.
  sklearn Ridge(alpha).fit(trials, y_of_trial, sample_weight=1/n_v).

Alpha: per time point and target, by K-fold leave-video-out CV inside the
training videos (held-out videos scored on the mean of all their trials, sum of
squared errors). Shuffles (permutation null) are extra target columns: G, V and
the projections do not depend on y, so they are computed once per fit.

Everything in float32; TF32 is turned off so float32 matmuls keep full precision.
"""
import os

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DTYPE = torch.float32   # everything in float32; set to torch.float64 only for checks


class TrialData:
    """Single trials on the device, with per-video bookkeeping.

    X (T, n_trial, p) float32, video_idx (n_trial,) index into the sorted video list.
    """

    def __init__(self, X, video_idx, n_video, device):
        self.device = device
        self.X = torch.as_tensor(X, dtype=DTYPE, device=device)
        self.video_idx = torch.as_tensor(video_idx, device=device)
        self.n_video = n_video
        counts = torch.bincount(self.video_idx, minlength=n_video).to(DTYPE)
        if (counts == 0).any():
            raise ValueError('a video has no trials')
        self.counts = counts
        self.w = 1.0 / counts[self.video_idx]                      # (n_trial,)

    def zscored(self, train_videos):
        """Copy of X z-scored per time point and channel with the mean and SD
        (ddof=1) over the training videos' trials."""
        rows = torch.isin(self.video_idx, train_videos)
        Xt = self.X[:, rows]
        mean = Xt.mean(1, keepdim=True)
        std = Xt.std(1, keepdim=True, unbiased=True)
        return (self.X - mean) / std

    def zscored_video_means(self, train_videos):
        """Video means of the raw trials, z-scored per time point and channel with the
        mean and SD (ddof=1) over the training videos' means (as feature_regression.py
        does for the video-average model)."""
        Xbar = self.video_means(self.X)
        Xt = Xbar[:, train_videos]
        return (Xbar - Xt.mean(1, keepdim=True)) / Xt.std(1, keepdim=True, unbiased=True)

    def video_means(self, Xz):
        """(T, n_video, p) mean of each video's trials."""
        T, _, p = Xz.shape
        out = torch.zeros((T, self.n_video, p), dtype=Xz.dtype, device=self.device)
        out.index_add_(1, self.video_idx, Xz)
        return out / self.counts[None, :, None]


class Fit:
    """The y-independent part of a ridge fit on training videos S.

    Single-trial model (Xz given): every trial a sample, weighted 1/(its video's trial
    count): G = sum_r w_r (x_r - xm)(x_r - xm)^T, the video-mean covariance plus the
    trial-to-trial noise covariance.
    Video-average model (Xz None): one sample per video, G = sum_v (x_v - xm)(x_v - xm)^T.
    """

    def __init__(self, data, Xz, Xbar, S):
        # data: TrialData (weights, video index); Xz (T, n_trial, p) z-scored trials or
        # None; Xbar (T, V, p) video means; S (|S|,) video indices
        Xs = Xbar[:, S]                                             # (T, s, p)
        self.xm = Xs.mean(1, keepdim=True)                          # (T, 1, p)
        self.Xc_T = (Xs - self.xm).transpose(1, 2)                  # (T, p, s)
        if Xz is None:
            G = self.Xc_T @ self.Xc_T.transpose(1, 2)
        else:
            rows = torch.isin(data.video_idx, S)
            Xr = Xz[:, rows]                                        # (T, n_rows, p)
            G = (Xr * data.w[rows][None, :, None]).transpose(1, 2) @ Xr
            G = G - len(S) * self.xm.transpose(1, 2) @ self.xm      # sum_r w_r (x_r - xm)(x_r - xm)^T
        G = 0.5 * (G + G.transpose(1, 2))
        lam, V = torch.linalg.eigh(G)
        self.lam = lam.clamp_min(0)                                 # (T, p)
        self.V = V
        self.S = S

    def Q(self, Y):
        """Y (|S|, K) targets of the training videos (in S order) -> (T, p, K), ym (1, K)."""
        ym = Y.mean(0, keepdim=True)
        return self.V.transpose(1, 2) @ (self.Xc_T @ (Y - ym)), ym

    def project(self, X_eval):
        """(T, m, p) video means to evaluate -> (T, m, p) in the eigenbasis."""
        return (X_eval - self.xm) @ self.V


def score_r2(y, pred):
    """R^2 over axis -2: y (m, K), pred (T, m, K) -> (T, K)."""
    ss_res = ((pred - y) ** 2).sum(-2)
    ss_tot = ((y - y.mean(0, keepdim=True)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


def score_r(y, pred):
    yc = y - y.mean(0, keepdim=True)
    pc = pred - pred.mean(-2, keepdim=True)
    return (yc * pc).sum(-2) / torch.sqrt((yc ** 2).sum(0) * (pc ** 2).sum(-2))


def fit_split(data, Xz, Xbar, Y, train, test, inner_fold, alphas, perms, chunk):
    """One train/test split: alpha by inner leave-video-out CV, fit on all training
    videos, score the test videos. Real targets and every shuffle.

    data: TrialData; Xz (T, n_trial, p) the split's z-scored trials (None for the
        video-average model); Xbar (T, V, p) the z-scored video means
    Y (V, K): targets of all videos (raw units)
    train, test: index tensors into the videos; inner_fold (len(train),) ints
    perms (n_cols, V): relabelings of all videos, row 0 = identity. Column j's dataset
        gives video v the targets of video perms[j, v]; training and scoring both use
        it, so a shuffle is one consistent relabeled dataset. (A relabeling that only
        moves training videos scores the test videos against their real targets.)
    Each column's targets are z-scored with its own training mean and SD (R^2 and the
    alpha choice do not depend on this).

    Returns dict: r2 (T, K, n_cols); sse (T, K, n_cols) test sum of squared errors in
    raw target units; for the real fit only: r (T, K), alpha (T, K), coef (T, p, K)
    and pattern (T, p, K) in z-scored units.
    """
    T, p = Xbar.shape[0], Xbar.shape[2]
    K = Y.shape[1]
    dev = Xbar.device
    alphas_t = torch.as_tensor(alphas, dtype=DTYPE, device=dev)
    n_inner = int(inner_fold.max()) + 1

    inner = []
    for f in range(n_inner):
        tr_pos = torch.nonzero(inner_fold != f).squeeze(1)          # positions within train
        va_pos = torch.nonzero(inner_fold == f).squeeze(1)
        fit = Fit(data, Xz, Xbar, train[tr_pos])
        inner.append((fit, tr_pos, va_pos, fit.project(Xbar[:, train[va_pos]])))
    final = Fit(data, Xz, Xbar, train)
    XV_test = final.project(Xbar[:, test])                          # (T, m, p)

    n_cols = perms.shape[0]
    r2 = torch.empty((T, K, n_cols), dtype=DTYPE, device=dev)
    sse_raw = torch.empty((T, K, n_cols), dtype=DTYPE, device=dev)
    out = {}
    for start in range(0, n_cols, chunk):
        P = perms[start:start + chunk]                              # (c, V)
        c = P.shape[0]
        Yrel = Y[P]                                                 # (c, V, K) relabeled targets
        Ytr, Yte = Yrel[:, train], Yrel[:, test]
        m = Ytr.mean(1, keepdim=True)
        s = Ytr.std(1, keepdim=True, unbiased=True)                 # (c, 1, K)
        Ytr, Yte = (Ytr - m) / s, (Yte - m) / s
        Yp = Ytr.permute(1, 0, 2).reshape(len(train), c * K)        # cols (perm, target)
        sse = torch.zeros((T, c * K, len(alphas)), dtype=DTYPE, device=dev)
        for fit, tr_pos, va_pos, XV in inner:
            Q, ym = fit.Q(Yp[tr_pos])
            yv = Yp[va_pos]
            for ia in range(len(alphas)):
                pred = (XV / (fit.lam + alphas_t[ia])[:, None, :]) @ Q + ym
                sse[:, :, ia] += ((pred - yv) ** 2).sum(1)
        best = sse.argmin(-1)                                       # (T, cK)
        del sse
        Q, ym = final.Q(Yp)                                         # (T, p, cK)
        a_best = alphas_t[best]                                     # (T, cK)
        Qa = Q / (final.lam[:, :, None] + a_best[:, None, :])       # (T, p, cK)
        pred = (XV_test @ Qa + ym).reshape(T, len(test), c, K)      # (T, m, c, K)
        yte = Yte.permute(1, 0, 2)                                  # (m, c, K)
        ss_res = ((pred - yte[None]) ** 2).sum(1)                   # (T, c, K)
        ss_tot = ((yte - yte.mean(0, keepdim=True)) ** 2).sum(0)    # (c, K)
        r2[:, :, start:start + c] = (1 - ss_res / ss_tot).transpose(1, 2)
        sse_raw[:, :, start:start + c] = (ss_res * s[:, 0] ** 2).transpose(1, 2)
        if start == 0:                                              # column 0 = real fit
            out['r'] = score_r(yte[:, 0], pred[:, :, 0])
            out['alpha'] = a_best[:, :K]
            coef = final.V @ Qa[:, :, :K]                           # (T, p, K)
            out['coef'] = coef
            out['pattern'] = activation_patterns(Xbar[:, train], coef)
    out['r2'] = r2
    out['sse'] = sse_raw
    return out


def activation_patterns(Xs, coef):
    """Torch version of src.regression.activation_patterns on the training video
    means: cov(X) @ beta / sd(X @ beta), (T, n, p) and (T, p, K) -> (T, p, K)."""
    Xc = Xs - Xs.mean(1, keepdim=True)
    n = Xc.shape[1]
    cov = Xc.transpose(1, 2) @ Xc / (n - 1)
    sd = (Xc @ coef).std(1, unbiased=True)                          # (T, K)
    return (cov @ coef) / sd[:, None, :]


def fold_partition(n, n_folds, seed):
    """Fold label per item, as in the prototype: rng(seed).permutation(n) % n_folds."""
    return np.random.default_rng(seed).permutation(n) % n_folds


def cv_splits(n_video, repeat, n_folds=5):
    """The outer folds of one repeat: [(train, test, inner_seed), ...]. The partition
    depends only on the repeat, so it is the same for every participant."""
    outer = fold_partition(n_video, n_folds, 100 + repeat)
    return [(np.flatnonzero(outer != f), np.flatnonzero(outer == f), 1000 * repeat + f)
            for f in range(n_folds)]


def cv_perms(n_video, n_perm):
    """Global relabelings for repeated CV: (n_perm + 1, V), row 0 = identity. The same
    relabeling is used in every fold and repeat, so each shuffle is one consistent
    dataset (Ojala & Garriga 2010)."""
    from src.stats import resample_indices
    return np.concatenate([np.arange(n_video)[None],
                           resample_indices(n_video, n_perm=n_perm, kind='perm')])


def fixed_split_perms(n_video, train, n_perm):
    """Fixed-split null as in the pipeline (ridge_gcv_permuted): the training targets
    shuffled across the training videos with resample_indices(n_train, n_perm), the
    test videos keep their real targets. (n_perm + 1, V), row 0 = identity."""
    from src.stats import resample_indices
    sh = resample_indices(len(train), n_perm=n_perm, kind='perm')
    perms = np.tile(np.arange(n_video), (n_perm + 1, 1))
    perms[1:, train] = train[sh]
    return perms


def _load_checkpoint(path):
    """Accumulated sums and the number of finished splits, or ({}, 0)."""
    if path is None or not os.path.exists(path):
        return {}, 0
    d = np.load(path)
    acc = {k: d[k] for k in d.files if k != 'folds_done'}
    acc['log_alpha_folds'] = list(acc['log_alpha_folds'])
    return acc, int(d['folds_done'])


def _save_checkpoint(path, acc, folds_done):
    """Write atomically (temporary file, then rename), so a job killed while
    writing leaves the previous checkpoint intact."""
    tmp = f'{path}.tmp.npz'
    out = {k: v for k, v in acc.items() if k != 'log_alpha_folds'}
    np.savez(tmp, folds_done=folds_done, log_alpha_folds=np.stack(acc['log_alpha_folds']), **out)
    os.replace(tmp, path)


def run_splits(data, Y, splits, alphas, perms, n_inner=5, chunk=200, log=print,
               checkpoint=None, pooled=False, model='single'):
    """Fit and score a list of train/test splits (the outer folds of one CV repeat,
    or the single fixed split). Returns sums over the splits, as numpy arrays:
    r2, r, log_alpha, coef, pattern and their squares (coef_sq, pattern_sq), plus
    log_alpha_folds (n_split, T, K). With pooled=True (the splits hold out every video
    once), also r2_pooled (T, K, n_cols): 1 - total test SSE / total sum of squares of
    each column's targets over all videos (the same for every relabeling).

    model: 'single' (every trial a sample, weighted 1/trials of its video) or 'average'
    (one sample per video: the mean of its trials in `data`).
    checkpoint: path of an .npz written after every split; if it exists, the finished
    splits are loaded and the run resumes with the next one (for preempted jobs). The
    caller deletes it once the output is saved."""
    dev = data.device
    Y = torch.as_tensor(Y, dtype=DTYPE, device=dev)
    perms_t = torch.as_tensor(perms, device=dev)
    acc, start = _load_checkpoint(checkpoint)
    if start:
        log(f'resuming after split {start}/{len(splits)} (checkpoint)')
    for i in range(start, len(splits)):
        tr, te, seed = splits[i]
        train = torch.as_tensor(tr, device=dev)
        test = torch.as_tensor(te, device=dev)
        inner_fold = torch.as_tensor(fold_partition(len(tr), n_inner, seed), device=dev)
        if model == 'single':
            Xz = data.zscored(train)
            Xbar = data.video_means(Xz)
        else:
            Xz, Xbar = None, data.zscored_video_means(train)
        res = fit_split(data, Xz, Xbar, Y, train, test, inner_fold, alphas, perms_t, chunk)
        del Xz, Xbar
        res['log_alpha'] = torch.log10(res.pop('alpha'))
        for key in ('coef', 'pattern'):
            res[key + '_sq'] = res[key] ** 2
        res = {k: v.cpu().numpy() for k, v in res.items()}
        for key, val in res.items():
            acc[key] = acc.get(key, 0) + val
        acc.setdefault('log_alpha_folds', []).append(res['log_alpha'])
        if checkpoint is not None and i + 1 < len(splits):
            _save_checkpoint(checkpoint, acc, i + 1)
        log(f'split {i + 1}/{len(splits)} done')
        if str(dev).startswith('cuda'):
            torch.cuda.empty_cache()
    acc['log_alpha_folds'] = np.stack(acc['log_alpha_folds'])
    sse = acc.pop('sse')
    if pooled:
        Yn = Y.cpu().numpy().astype(np.float64)
        ss_tot = ((Yn - Yn.mean(0)) ** 2).sum(0)                        # (K,)
        acc['r2_pooled'] = (1 - sse / ss_tot[None, :, None]).astype(np.float32)
    return acc
