"""Bootstrap latency analysis: onset and peak latencies of a group time course,
with confidence intervals and paired comparisons, by resampling EEG participants.
Method and references: reports/latency_methods.md (Cichy et al., 2014; Isik et
al., 2018; Dima et al., 2022). The jackknife functions at the end are kept for
reference only; they are unstable for these multi-peaked decoding curves.

Revives the participant-bootstrap onset analysis of scripts/roi_latency_dist.py
and feature_latency_dist.py (commit 86687ea, removed in 9572eaa), using the
current group statistics (plot_feature_decoding.group_stats):

  for each bootstrap sample b (EEG participants drawn with replacement, seeded by
  b, so the same participants are drawn for every ROI/feature/analysis and the
  latencies are paired):
    score  mean over the drawn participants of R^2 minus their own mean null
    null   mean over the drawn participants of each shuffle, minus the same
           participants' mean null
    p      one-tailed against that null, cluster-corrected over time
           (cluster mass, cluster-forming p < .05, as src/stats.cluster_correction)
    onset  first time point of the first significant cluster that reaches `tmin`
           (not clipped to tmin if the cluster starts earlier; NaN if none)
    peak   time of the maximum of the smoothed score (src/temporal.smooth, the
           plotting window) within [tmin, tmax]

The cluster correction is vectorized over shuffles (cluster_correction_fast); it
gives the same p values as src/stats.cluster_correction.
"""
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

from src.stats import calculate_p
from src.temporal import smooth


def null_cluster_max(nulls, alpha=0.05):
    """Largest cluster mass of each shuffle, vectorized version of
    src/stats.compute_null_clusters. nulls (T, P) -> (P,)."""
    n_time, n_perm = nulls.shape
    p_all = (n_perm - rankdata(nulls, axis=1, method='min') + 1) / n_perm
    sig = p_all < alpha                                              # (T, P)
    starts = sig & ~np.vstack([np.zeros((1, n_perm), bool), sig[:-1]])
    labels = np.cumsum(starts, axis=0) * sig                         # 1..k per column, 0 outside
    n_max = labels.max() + 1
    flat = (labels + np.arange(n_perm) * n_max).ravel()
    mass = np.bincount(flat, weights=(nulls * sig).ravel(), minlength=n_perm * n_max)
    mass = mass.reshape(n_perm, n_max)[:, 1:]                       # drop label 0
    out = mass.max(axis=1) if mass.shape[1] else np.zeros(n_perm)
    return np.maximum(out, 0)                                        # no cluster -> 0


def cluster_correction_fast(scores, ps, nulls, alpha=0.05):
    """Same result as src/stats.cluster_correction(scores, ps, nulls)."""
    cluster_null = null_cluster_max(nulls, alpha)
    out = ps.copy()
    label, n = ndimage.label(ps < alpha)
    for i in range(1, n + 1):
        idx = label == i
        out[idx] = ((cluster_null >= scores[idx].sum()).sum() + 1) / (len(cluster_null) + 1)
    return out


def group_timecourse(values, nulls, subj_null_mean, idx):
    """Chance-corrected group score (T,) and null (T, P) for participants idx."""
    score = (values[idx] - subj_null_mean[idx]).mean(axis=0)
    null = nulls[idx].mean(axis=0) - subj_null_mean[idx].mean(axis=0)[:, None]
    return score, null


def first_cluster_onset(sig, times, tmin=0):
    """First time point of the first significant cluster that extends to tmin or
    later. A cluster that starts before tmin keeps its own (earlier) start rather
    than being clipped to tmin, which would create a spurious onset at tmin;
    clusters that end before tmin are ignored. NaN if there is none."""
    label, n = ndimage.label(sig)
    for i in range(1, n + 1):
        t = times[label == i]
        if t.max() >= tmin:
            return t.min()
    return np.nan


def latencies(score, null, times, tmin=0, tmax=None, smooth_window=11, alpha=0.05):
    """Onset (start of the first significant cluster reaching tmin) and peak
    latency (maximum of the smoothed score in [tmin, tmax]) of one time course."""
    p = calculate_p(null.T, score, null.shape[1], 'greater')
    p = cluster_correction_fast(score, p, null, alpha)
    post = times >= tmin
    if tmax is not None:
        post &= times <= tmax
    onset = first_cluster_onset(p < alpha, times, tmin)
    smoothed = smooth(score, window_size=smooth_window)
    peak = times[post][np.argmax(smoothed[post])]
    return onset, peak


def bootstrap_indices(n_subj, b):
    return np.random.default_rng(b).integers(n_subj, size=n_subj)


def bootstrap_latencies(values, nulls, times, boots, tmin=0, tmax=None, smooth_window=11):
    """values (S, F, T), nulls (S, F, T, P) -> onsets, peaks (len(boots), F).
    boots: bootstrap sample numbers (seeds); -1 means the full sample."""
    subj_null_mean = nulls.mean(axis=-1)
    n_subj, n_f = values.shape[:2]
    onsets = np.full((len(boots), n_f), np.nan)
    peaks = np.full((len(boots), n_f), np.nan)
    for i, b in enumerate(boots):
        idx = np.arange(n_subj) if b < 0 else bootstrap_indices(n_subj, b)
        for f in range(n_f):
            score, null = group_timecourse(values[:, f], nulls[:, f], subj_null_mean[:, f], idx)
            onsets[i, f], peaks[i, f] = latencies(score, null, times, tmin, tmax, smooth_window)
    return onsets, peaks


# --------------------------------------------------------------------------
# Jackknife latency (Miller, Patterson & Ulrich, 1998; Ulrich & Miller, 2001;
# Kiesel, Miller, Jolicoeur & Brisson, 2008)
#
# Subsample score S_-i: the latency measured on the group time course of all
# participants except i (Miller et al., 1998). Onset: the first time the group
# curve reaches `frac` of its own peak (relative criterion; 50% recommended for
# stimulus-locked onsets by Miller et al., 1998, and generally by Kiesel et al.,
# 2008), linearly interpolated between samples as in Miller et al.'s Appendix,
# footnote 15: L = t[i-1] + (t[i] - t[i-1]) * (c - v[i-1]) / (v[i] - v[i-1]).
# Standard error of a latency or difference D (Miller et al., Eq. 2):
#   s_D = sqrt((N-1)/N * sum_i (D_-i - mean(D_-i))^2)
# Test of a difference: t_J = D / s_D with N-1 df, D measured on the full sample
# (Miller et al., Appendix steps 4-5); CI = D +- t(.975, N-1) * s_D.
# Peak latency is NOT jackknifed: Kiesel et al. (2008) found jackknife + peak
# latency inferior ("the jackknife approach should be avoided").
# --------------------------------------------------------------------------
def relative_latency(curve, times, frac=0.5, tmin=0, tmax=500, smooth_window=11):
    """(onset, peak) of one curve: onset where the smoothed curve first reaches
    frac * its peak in [tmin, tmax] (interpolated), and the peak time."""
    c = smooth(curve, window_size=smooth_window) if smooth_window > 1 else np.asarray(curve)
    win = np.flatnonzero((times >= tmin) & (times <= tmax))
    k = win[np.argmax(c[win])]
    peak, crit = times[k], frac * c[k]
    if c[k] <= 0:
        return np.nan, np.nan
    above = np.flatnonzero(c[win[0]:k + 1] >= crit) + win[0]
    j = above[0]
    if j == win[0]:
        return times[j], peak
    t0, t1, c0, c1 = times[j - 1], times[j], c[j - 1], c[j]
    return t0 + (crit - c0) / (c1 - c0) * (t1 - t0), peak


def jackknife_latencies(values, nulls, times, **kw):
    """values (S, F, T), nulls (S, F, T, P) -> full-sample (F, 2) and
    leave-one-out subsample scores (S, F, 2) of (onset, peak)."""
    corrected = values - nulls.mean(axis=-1)                 # (S, F, T)
    n_subj, n_f = corrected.shape[:2]
    full = np.array([relative_latency(corrected[:, f].mean(0), times, **kw) for f in range(n_f)])
    sub = np.zeros((n_subj, n_f, 2))
    for i in range(n_subj):
        keep = np.delete(np.arange(n_subj), i)
        for f in range(n_f):
            sub[i, f] = relative_latency(corrected[keep, f].mean(0), times, **kw)
    return full, sub


def jackknife_se(sub):
    """Jackknife standard error over axis 0: sqrt((n-1)/n * sum (S_-i - mean)^2)."""
    n = sub.shape[0]
    return np.sqrt((n - 1) / n * ((sub - sub.mean(axis=0)) ** 2).sum(axis=0))


def jackknife_paired_t(full_a, full_b, sub_a, sub_b):
    """Miller et al. (1998): t_J = D / s_D, D = full_a - full_b (full sample),
    s_D the jackknife SE of the subsample differences; df = N - 1.
    Returns D, s_D, t_J, df, two-sided p."""
    from scipy import stats as st
    d_full = full_a - full_b
    s_d = jackknife_se(sub_a - sub_b)
    n = len(sub_a)
    if s_d == 0:
        t = np.inf if d_full != 0 else 0.0
        return d_full, s_d, t, n - 1, (0.0 if d_full != 0 else 1.0)
    t = d_full / s_d
    return d_full, s_d, t, n - 1, 2 * st.t.sf(abs(t), n - 1)
