#!/usr/bin/env python
# coding: utf-8

import numpy as np
from tqdm import tqdm
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests
from scipy import ndimage
import torch
from torchmetrics.functional import pearson_corrcoef, r2_score, explained_variance


SCORE_FUNCTIONS = {'pearsonr': pearson_corrcoef, 
                   'r2_score': r2_score,
                   'r2_adj': r2_score,
                   'explained_variance': explained_variance}


def compute_score(y_true, y_pred, score_type='pearsonr', adjusted=0):
    y_true = torch.tensor(y_true) if isinstance(y_true, np.ndarray) else y_true
    y_pred = torch.tensor(y_pred) if isinstance(y_pred, np.ndarray) else y_pred

    if score_type == 'r2_adj':
        kwargs = {'multioutput': 'raw_values', 'adjusted': adjusted}
    elif score_type == 'explained_variance' or score_type == 'r2_score':
        kwargs = {'multioutput': 'raw_values'}
    else:
        kwargs = {}
    
    if score_type not in SCORE_FUNCTIONS:
        raise ValueError(f'Unknown score_type: {score_type}; ' +
                         f'Choose from: {SCORE_FUNCTIONS.keys()}')
    
    return SCORE_FUNCTIONS[score_type](y_pred, y_true, **kwargs)


def calculate_p(r_null, r_true, n_perm, H0):
    # Get the p-value depending on the type of test
    denominator = n_perm + 1
    if H0 == 'two_tailed':
        numerator = np.sum(np.abs(r_null) >= np.abs(r_true), axis=0) + 1
        p_ = numerator / denominator
    elif H0 == 'greater':
        numerator = np.sum(r_null >= r_true, axis=0) + 1
        p_ = numerator / denominator
    else:  # H0 == 'less':
        numerator = np.sum(r_null <= r_true, axis=0) + 1
        p_ = numerator / denominator
    return p_


def perm_gpu(y_true, y_pred, score_type='pearsonr',
             n_perm=int(5e3), verbose=False, adjusted=0):
    import torch

    y_true = torch.tensor(y_true) if isinstance(y_true, np.ndarray) else y_true
    y_pred = torch.tensor(y_pred) if isinstance(y_pred, np.ndarray) else y_pred

    g = torch.Generator()
    dim = y_pred.size()

    if verbose:
        iterator = tqdm(range(n_perm), total=n_perm, desc='Permutation testing')
    else:
        iterator = range(n_perm)

    r_null = torch.zeros((n_perm, dim[-1]))if len(dim) > 1 else torch.zeros(n_perm)
    for i in iterator:
        g.manual_seed(i) # Set the random seed

        # Permute the indices
        inds = torch.randperm(dim[0], generator=g)
        
        # Compute the correlation
        null = compute_score(y_true, y_pred[inds], score_type=score_type, adjusted=adjusted)

        # Store the value
        if len(dim) > 1:
            r_null[i, :] = null
        else:
            r_null[i] = null
    return r_null


def bootstrap_gpu(y_true, y_pred, score_type='pearsonr',
                  n_perm=int(5e3), verbose=False, adjusted=0):
    import torch

    y_true = torch.tensor(y_true) if isinstance(y_true, np.ndarray) else y_true
    y_pred = torch.tensor(y_pred) if isinstance(y_pred, np.ndarray) else y_pred

    g = torch.Generator()
    dim = y_pred.size()

    if verbose:
        iterator = tqdm(range(n_perm), total=n_perm, desc='Bootstapping')
    else:
        iterator = range(n_perm)

    r_var = torch.zeros((n_perm, dim[-1]))if len(dim) > 1 else torch.zeros(n_perm)
    for i in iterator:
        g.manual_seed(i) # Set the random seed

        # Generate a random sample of indices
        inds = torch.squeeze(torch.randint(high=dim[0], size=(dim[0],1), generator=g))

        # Compute the correlation
        var = compute_score(y_true[inds], y_pred[inds], score_type=score_type, adjusted=adjusted)
        
        # Store the value
        if len(dim) > 1:
            r_var[i, :] = var
        else:
            r_var[i] = var
    return r_var


def _compute_null_clusters_loop(nulls, alpha=0.05, desc=None, verbose=False):
    """
        inputs:
            nulls: 2d numpy array, the first dim is the time points and second is the number of permutations
            alpha: is the pvalue threshold, assumed 0.05
        outputs: 
            cluster_null: random cluster values
    """
    if desc is None:
        'Cluster permutation'

    n_perm = nulls.shape[-1]
    if verbose is True:
        iterator = tqdm(range(n_perm), total=n_perm, desc=desc)
    else:
        iterator = range(n_perm)

    # p-value of every permutation against all the other permutations at each time
    # point, computed at once from ranks: (#others >= value + 1) / n_perm, the same
    # as calculate_p(others, value, n_perm - 1, 'greater') in a loop
    from scipy.stats import rankdata
    rank_min = rankdata(nulls, axis=1, method='min')            # 1 = smallest
    p_all = (n_perm - rank_min + 1) / n_perm

    cluster_null = []
    for i_perm in iterator:
        # Get the current random time series
        true = nulls[:, i_perm:i_perm + 1]
        p = p_all[:, i_perm]
        label, n = ndimage.label(p < alpha) # Label the clusters where p is less than alpha

        # Find the largest cluster; a permutation with no cluster contributes 0
        # (dropping those permutations would inflate the null distribution)
        cluster_sum = 0
        for i_cluster in range(n):
            cur_val = np.sum(true[label == i_cluster+1])
            if cur_val > cluster_sum:
                cluster_sum = cur_val
        cluster_null.append(cluster_sum)

    return np.array(cluster_null)


def compute_null_clusters(nulls, alpha=0.05, desc=None, verbose=False, compare_to=None):
    """Largest cluster mass of every permutation (0 if it has no cluster), vectorized.

    Same result as _compute_null_clusters_loop (the original per-draw loop):
    a draw's time point is in a cluster when its p against all draws,
    #(draws >= value) / n_perm, is below alpha. With c = #(draws >= v) an integer,
    c / n < alpha  <=>  c <= m  <=>  v > (m+1)-th largest value at that time point,
    where m is the largest integer with m / n < alpha (ties handled exactly).
    Cluster mass = sum of the draw's values over a run of consecutive time points.

    nulls: (n_time, n_perm). desc, verbose: unused (kept for the old signature).
    compare_to: optional cluster masses the null will be compared with (see
      cluster_correction). Masses are summed in a different order from the loop, so
      they can differ in the last bits; only draws within 1e-9 (relative) of one of
      these values are recomputed with the loop's exact summation, which is all that
      can change a comparison. None = recompute every draw (identical to the loop)."""
    v = np.asarray(nulls, dtype=float).T                          # (n_perm, n_time)
    n_perm, n_time = v.shape
    m = int(np.sum(np.arange(n_perm + 1) / n_perm < alpha)) - 1
    if m < 0:
        return np.zeros(n_perm)
    crit = -np.partition(-v, m, axis=0)[m]                        # (m+1)-th largest
    mask = v > crit
    start = mask & ~np.concatenate([np.zeros((n_perm, 1), bool), mask[:, :-1]], axis=1)
    run = np.cumsum(start, axis=1) * mask                         # 0 = not in a cluster
    ids = (np.arange(n_perm)[:, None] * (n_time + 1) + run).ravel()
    mass = np.bincount(ids, weights=(v * mask).ravel(), minlength=n_perm * (n_time + 1))
    mass = mass.reshape(n_perm, n_time + 1)[:, 1:]
    # bincount sums in a different order from np.sum, so masses can differ in the last
    # bits; the observed draw is also in the null, so recompute each draw's largest
    # mass(es) exactly as the loop does (np.sum of a contiguous (k, 1) copy)
    nulls = np.asarray(nulls, dtype=float)
    out = np.zeros(n_perm)
    best = mass.max(axis=1)
    has = mask.any(axis=1)
    out[has] = np.maximum(best[has], 0)
    rows = np.flatnonzero(has)
    if compare_to is not None:
        ref = np.atleast_1d(np.asarray(compare_to, dtype=float))
        if ref.size == 0:
            return out
        tol = 1e-9 * np.maximum(1.0, np.abs(best[rows]))
        near = (np.abs(best[rows, None] - ref[None, :]) <= tol[:, None]).any(axis=1)
        rows = rows[near]
    for i in rows:
        out[i] = 0
        for r in np.flatnonzero(mass[i] >= best[i] - 1e-9 * max(1.0, abs(best[i]))) + 1:
            idx = np.flatnonzero(run[i] == r)
            val = np.sum(nulls[idx[0]:idx[-1] + 1, i:i + 1].copy())
            if val > out[i]:
                out[i] = val
    return out


def cluster_correction(rs, ps, r_nulls, alpha=0.05, desc=None, verbose=False):
    """
        inputs:
            rs: np.array of the r values at each time point
            ps: np.array of the p values at each time point 
            nulls: 2d numpy array, the first dim is the time points and second is the number of permutations
            alpha: is the pvalue threshold, assumed 0.05
            desc: a string passed to tqdm for progress update, default is 'Cluster permutation'
        outputs: 
            cluster_ps: a vector of corrected p values. Unsignificant p values are unchanged
    """
    cluster_ps = ps.copy()

    # Label the clusters
    label, n = ndimage.label(ps < alpha)
    observed = [np.sum(rs[label == i]) for i in range(1, n + 1)]
    cluster_nulls = compute_null_clusters(r_nulls, desc=desc, verbose=verbose,
                                          compare_to=observed)

    # If there are clusters, sum the r values and find whether they are 
    # greater than the randomly computed clusters
    if n > 0:
        for i_cluster in range(1, n + 1):
            time_inds = label == i_cluster
            cluster_val = np.sum(rs[time_inds])
            sum_val = np.sum(cluster_val > cluster_nulls)

            # Edit p values to the cluster p values
            cluster_ps[time_inds] = 1 - (sum_val / len(cluster_nulls))
    return cluster_ps


def spearman_brown(r, n=2):
    """Spearman-Brown prophecy: reliability of data n times as long as the halves
    that produced correlation r (n=2 corrects a split-half r to full-data reliability)."""
    r = np.asarray(r, dtype=float)
    return (n * r) / (1 + (n - 1) * r)


def resample_indices(n, n_perm=int(5e3), kind='bootstrap'):
    """Row indices used by bootstrap_gpu ('bootstrap') or perm_gpu ('perm'),
    generated with the same per-iteration seeds, as an (n_perm, n) array.
    They depend only on n, so they can be computed once and reused."""
    g = torch.Generator()
    inds = np.zeros((n_perm, n), dtype=np.int64)
    for i in range(n_perm):
        g.manual_seed(i)
        if kind == 'bootstrap':
            inds[i] = torch.squeeze(torch.randint(high=n, size=(n, 1), generator=g)).numpy()
        else:
            inds[i] = torch.randperm(n, generator=g).numpy()
    return inds


def batched_pearsonr(x, y):
    """Pearson r along axis -2 for stacked samples: x, y (..., n, channels) -> (..., channels)."""
    x = x - x.mean(axis=-2, keepdims=True)
    y = y - y.mean(axis=-2, keepdims=True)
    num = (x * y).sum(axis=-2)
    den = np.sqrt((x ** 2).sum(axis=-2) * (y ** 2).sum(axis=-2))
    return num / den


def sign_flip_test(d, n_flip=10000, seed=0, cluster=True, alpha=0.05):
    """One-tailed sign-flip permutation test of the group mean against 0 (random
    effects over participants), optionally cluster-corrected over the last axis.

    d: (n_subj, n_time) per-participant values already relative to chance (e.g.
    score minus the participant's chance level). Each draw flips the sign of every
    participant's whole time course (so temporal structure is kept) and takes the
    mean over participants.
      n_flip=None  exact: all 2**n_subj sign assignments (20 participants:
                   1,048,576; smallest p = 1 / 2**20 ~ 9.5e-7)
      n_flip=k     k random assignments; draw 0 is the identity, so p >= 1 / k
    Draw 0 is always the observed data. Clusters: time points with p < alpha;
    cluster mass = sum of the group mean; null = the largest cluster mass of each
    draw (cluster_correction).

    Returns:
        mean (n_time,), p (n_time,) (cluster-corrected if cluster), null (n_draw, n_time)
    """
    d = np.asarray(d, dtype=float)
    n_subj = d.shape[0]
    if n_flip is None:
        bits = (np.arange(2 ** n_subj)[:, None] >> np.arange(n_subj)) & 1
        flips = 1.0 - 2.0 * bits                                # row 0 = identity
    else:
        rng = np.random.default_rng(seed)
        flips = rng.choice([-1.0, 1.0], size=(n_flip, n_subj))
        flips[0] = 1.0
    null = flips @ d / n_subj                                   # (n_draw, n_time)
    mean = null[0]
    p = (null >= mean).sum(axis=0) / len(null)
    if cluster:
        p = cluster_correction(mean, p, null.T, alpha=alpha)
    return mean, p, null


def bootstrap_participants_ci(d, n_boot=10000, seed=0, ci=95):
    """Percentile CI of the mean over participants (axis 0) from n_boot bootstrap
    resamples of participants; the same resamples at every other index, so the CI
    is smooth over time. d: (n_subj, ...) -> low, high (...)."""
    d = np.asarray(d, dtype=float)
    n_subj = d.shape[0]
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, n_subj))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_subj),
                       rng.integers(n_subj, size=n_boot * n_subj)), 1)
    boot = np.tensordot(counts, d, axes=(1, 0)) / n_subj
    return np.percentile(boot, [(100 - ci) / 2, 100 - (100 - ci) / 2], axis=0)


def group_signflip_stats(values, null_means, cluster=True, n_flip=10000, n_boot=10000, seed=0,
                         subtract_chance=True):
    """Group statistics used for every time-resolved measure:
      chance  each participant's permutation-null mean (null_means, same shape)
      p       one-tailed sign-flip test over participants of values - null_means
              (sign_flip_test), cluster-corrected over the last axis if cluster
      score   mean over participants of values - null_means (subtract_chance) or
              of the values themselves (subtract_chance=False, for plotting the
              uncorrected scores; the test still uses values - null_means)
      CI      95% bootstrap over participants of the same quantity as score
    values, null_means: (n_subj, n_time) -> dict of (n_time,) arrays."""
    values = np.asarray(values, dtype=float)
    corrected = values - np.asarray(null_means, dtype=float)
    _, p, _ = sign_flip_test(corrected, n_flip=n_flip, seed=seed, cluster=cluster)
    shown = corrected if subtract_chance else values
    low_ci, high_ci = bootstrap_participants_ci(shown, n_boot=n_boot, seed=seed)
    return {'score': shown.mean(axis=0), 'low_ci': low_ci, 'high_ci': high_ci, 'p': p,
            'raw': values.mean(axis=0), 'corrected': corrected.mean(axis=0),
            'chance': np.asarray(null_means, dtype=float).mean(axis=0)}
