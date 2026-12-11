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


# ---------------------------------------------------------------------------
# Permutation test of an onset difference between two cells (A later than B)
# ---------------------------------------------------------------------------

def group_onset(d, times, n_flip=10000, flip_seed=0, tmin=0, alpha=0.05):
    """Onset of one cell from its (n_subj, n_time) chance-corrected time courses:
    the same group test as the time-resolved figures (one-tailed sign-flip test,
    cluster-corrected over time), first significant cluster reaching tmin."""
    _, p, _ = sign_flip_test(d, n_flip=n_flip, seed=flip_seed, cluster=True, alpha=alpha)
    return first_cluster_onset(p < alpha, times, tmin)


def peak_normalize(d, times, tmin=0):
    """Divide a cell's participant time courses by the peak of its group-mean curve
    at or after tmin. A constant scale leaves the cell's own sign-flip test, and so
    its onset, unchanged; it puts cells of different amplitude on one scale before
    their labels are swapped."""
    peak = d.mean(axis=0)[times >= tmin].max()
    if not peak > 0:
        raise ValueError('group-mean curve has no positive peak; cannot normalize')
    return d / peak


def swap_permutation_onsets(dA, dB, times, perms, seed=0, n_flip=10000, flip_seed=0,
                            tmin=0, alpha=0.05):
    """Within-participant label-swap permutation null for the onset difference
    onset(A) - onset(B) (Maris & Oostenveld, 2007, design for paired conditions).

    dA, dB: (n_subj, n_time) score minus each participant's chance level for the
    two cells (same participants, same order). Each cell is peak-normalized first
    (the unnormalized option was removed 2026-12-11: its results were amplitude-driven). In permutation k every participant's A and B time courses are
    swapped with probability 1/2, drawn from default_rng([seed, k]): the swaps depend
    only on k, so results do not depend on how permutations are split into chunks,
    and every pair of cells uses the same swaps. Each pseudo-cell's onset comes from
    the group test; onsets are never estimated for single participants.

    perms: permutation indices to run (e.g. range(1000, 2000)).
    Returns observed (onset_A, onset_B) and permuted onsets (len(perms), 2);
    NaN = no significant cluster."""
    dA, dB = np.asarray(dA, float), np.asarray(dB, float)
    dA, dB = peak_normalize(dA, times, tmin), peak_normalize(dB, times, tmin)
    kw = dict(n_flip=n_flip, flip_seed=flip_seed, tmin=tmin, alpha=alpha)
    observed = np.array([group_onset(dA, times, **kw), group_onset(dB, times, **kw)])
    perms = np.asarray(perms)
    out = np.full((len(perms), 2), np.nan)
    for i, k in enumerate(perms):
        swap = np.random.default_rng([seed, int(k)]).random(dA.shape[0]) < 0.5
        pA = np.where(swap[:, None], dB, dA)
        pB = np.where(swap[:, None], dA, dB)
        out[i] = group_onset(pA, times, **kw), group_onset(pB, times, **kw)
    return observed, out


def later_p(observed, perm):
    """One-sided p for 'A later than B' from swap_permutation_onsets output.

    Missing onsets (no significant cluster) follow the rule agreed for this paper:
      both pseudo-onsets present        counts toward p if delta_perm >= delta_obs
      pseudo-B (expected earlier) missing  counts toward p (against the hypothesis)
      pseudo-A (expected later) missing, B present  neutral: excluded
    p = (1 + #counting) / (1 + #non-neutral). Exact as a test conditional on A having
    an onset (the observed data do), and conservative for missing B."""
    observed, perm = np.asarray(observed, float), np.asarray(perm, float)
    if np.isnan(observed).any():
        raise ValueError('both observed cells need an onset')
    delta_obs = observed[0] - observed[1]
    a_missing, b_missing = np.isnan(perm[:, 0]), np.isnan(perm[:, 1])
    neutral = a_missing & ~b_missing
    both = ~a_missing & ~b_missing
    counts = b_missing | (both & (perm[:, 0] - perm[:, 1] >= delta_obs))
    n_used = int((~neutral).sum())
    return {'delta_obs': delta_obs, 'p': (1 + counts.sum()) / (1 + n_used),
            'n_used': n_used, 'n_perm': len(perm), 'n_neutral': int(neutral.sum()),
            'n_earlier_missing': int(b_missing.sum())}
