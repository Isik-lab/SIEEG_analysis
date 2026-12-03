"""Onset latency by bootstrapping EEG participants (Cichy et al., 2016; Isik et al.,
2018; Dima et al., 2022), using the same group test as the time-resolved analysis.

For each bootstrap sample b (participants drawn with replacement, seeded by b, so the
same participants are drawn for every ROI and the onsets are paired):
  test   src.stats.sign_flip_test on each drawn participant's score minus their own
         chance level (permutation-null mean): one-tailed sign-flip test,
         cluster-corrected over time (cluster-forming p < .05, max cluster mass)
  onset  first time point of the first significant cluster that reaches tmin
         (a cluster that starts before tmin keeps its own start; NaN if none)
Sample -1 is the full sample (the observed onsets, equal to the time-resolved plot).

Ported from elife-revisions src/latency.py (first_cluster_onset, bootstrap_indices);
there the test was against a group-mean permutation null.
"""
import numpy as np
from scipy import ndimage

from src.stats import sign_flip_test


def first_cluster_onset(sig, times, tmin=0):
    """First time point of the first significant cluster that extends to tmin or
    later. A cluster that starts before tmin keeps its own (earlier) start rather
    than being clipped to tmin; clusters that end before tmin are ignored.
    NaN if there is none."""
    label, n = ndimage.label(sig)
    for i in range(1, n + 1):
        t = times[label == i]
        if t.max() >= tmin:
            return t.min()
    return np.nan


def bootstrap_indices(n_subj, b):
    """Participants of bootstrap sample b; b < 0 is the full sample."""
    if b < 0:
        return np.arange(n_subj)
    return np.random.default_rng(b).integers(n_subj, size=n_subj)


def bootstrap_onsets(d, times, boots, n_flip=10000, flip_seed=0, tmin=0, alpha=0.05):
    """d: (n_subj, n_label, n_time) score minus each participant's chance level.
    Returns onsets (len(boots), n_label)."""
    d = np.asarray(d, dtype=float)
    onsets = np.full((len(boots), d.shape[1]), np.nan)
    for i, b in enumerate(boots):
        idx = bootstrap_indices(d.shape[0], b)
        for j in range(d.shape[1]):
            _, p, _ = sign_flip_test(d[idx, j], n_flip=n_flip, seed=flip_seed,
                                     cluster=True, alpha=alpha)
            onsets[i, j] = first_cluster_onset(p < alpha, times, tmin)
    return onsets
