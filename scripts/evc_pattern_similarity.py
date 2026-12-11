"""Are the lateral ROIs predicted from the same EEG signal as EVC? Similarity of the ROI activation
patterns to the EVC activation pattern, across EEG participants (response to Reviewer 2).

Activation patterns (Haufe et al., 2014) come from scripts/roi_betas.py (data/interim/ROIBetas): for
each EEG participant, fMRI participant, ROI and time point, each channel's correlation with the
model's predicted ROI response over the training videos.

Similarity: for each ROI, time point and fMRI participant, C[s, s'] = cosine(EVC pattern of EEG
participant s, ROI pattern of EEG participant s'), averaged over the 4 fMRI participants. Only pairs
of different EEG participants are used, so chance is 0 (independent EEG noise). For ROI = EVC this
is the EVC-EVC reference.

Statistics: subject-wise bootstrap (Chen et al., 2016, NeuroImage 142:248-259), with the mean
(Chen et al. use the median) of the off-diagonal cells as the statistic. EEG participants are
resampled with replacement (5,000 resamples, the same draws for every ROI and time point), and
cells pairing a participant with themselves are dropped. 95% CI: percentiles of the resampled means.
Two tests, each two-sided, from the bootstrap distribution shifted to zero (resample - observed),
cluster-corrected over time from 0 ms: z = value / bootstrap SE, clusters of |z| > 1.96 with one
sign, cluster mass = sum of z, against the largest absolute cluster mass of each shifted resample.
  similarity     each ROI's similarity to EVC against 0
  evc_minus_roi  EVC-EVC similarity minus ROI-EVC similarity (paired over the same resamples)

Outputs (--out_dir): evc_pattern_similarity_timecourse.csv (test, roi_name, time, score, low_ci,
high_ci, p: cluster p at time points in a cluster, else NaN) and evc_pattern_similarity_clusters.csv.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ZCRIT = 1.96


def load_patterns(betas_dir):
    """Unit-length activation patterns, (EEG participant, time, fMRI participant, ROI, channel)."""
    P = []
    for f in tqdm(sorted(glob.glob(f'{betas_dir}/sub-*_roi_betas.parquet')), desc='loading patterns'):
        d = pd.read_parquet(f, columns=['time', 'channel', 'fmri_subj_id', 'roi_name', 'pattern'])
        d = d[d.roi_name.isin(ROIS)]
        times, fsubs = np.sort(d.time.unique()), np.sort(d.fmri_subj_id.unique())
        w = d.pivot_table(index=['time', 'fmri_subj_id', 'roi_name'], columns='channel', values='pattern')
        w = w.reindex(pd.MultiIndex.from_product([times, fsubs, ROIS]))
        A = w.to_numpy().reshape(len(times), len(fsubs), len(ROIS), -1)
        P.append(A / np.linalg.norm(A, axis=-1, keepdims=True))
    return np.stack(P), times


def clusters(z):
    """Runs of |z| > ZCRIT with one sign: list of (indices, sum of z)."""
    out, cur = [], []
    for i, v in enumerate(z):
        s = np.sign(v) if abs(v) > ZCRIT else 0
        if cur and (s == 0 or s != np.sign(z[cur[0]])):
            out.append(cur)
            cur = []
        if s != 0:
            cur.append(i)
    if cur:
        out.append(cur)
    return [(np.array(c), z[c].sum()) for c in out]


def bootstrap_test(obs, boot, times, test, roi):
    """CI and two-sided cluster-corrected test of obs (time,) from boot (resample, time)."""
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    shifted, se = boot - obs, boot.std(axis=0, ddof=1)
    post = times >= 0
    null = np.array([max((abs(m) for _, m in clusters((s / se)[post])), default=0) for s in shifted])
    p = np.full(len(times), np.nan)
    rows = []
    for c, m in clusters((obs / se)[post]):
        idx = np.where(post)[0][c]
        pc = (np.sum(null >= abs(m)) + 1) / (len(null) + 1)
        p[idx] = pc
        rows.append({'test': test, 'roi_name': roi, 'start': times[idx[0]], 'end': times[idx[-1]],
                     'mass': m, 'peak': obs[idx][np.argmax(np.abs(obs[idx]))], 'p': pc})
    tc = pd.DataFrame({'test': test, 'roi_name': roi, 'time': times, 'score': obs,
                       'low_ci': lo, 'high_ci': hi, 'p': p})
    return tc, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--betas_dir', type=str, default='data/interim/ROIBetas')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/EVCPatternSimilarity')
    parser.add_argument('--n_boot', type=int, default=5000)
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    P, times = load_patterns(args.betas_dir)
    n = P.shape[0]
    offdiag = ~np.eye(n, dtype=bool)
    draws = np.random.default_rng(0).integers(0, n, size=(args.n_boot, n))
    obs, boot = {}, {}
    for j, roi in enumerate(ROIS):
        C = np.einsum('atfc,btfc->tab', P[:, :, :, 0], P[:, :, :, j]) / P.shape[2]   # time, s (EVC), s' (ROI)
        obs[roi] = C[:, offdiag].mean(axis=1)
        boot[roi] = np.stack([C[:, idx][:, :, idx][:, idx[:, None] != idx[None, :]].mean(axis=1)
                              for idx in tqdm(draws, desc=f'bootstrap {roi}')])

    tcs, rows = [], []
    for roi in ROIS:
        tc, r = bootstrap_test(obs[roi], boot[roi], times, 'similarity', roi)
        tcs.append(tc); rows += r
    for roi in ROIS[1:]:
        tc, r = bootstrap_test(obs['EVC'] - obs[roi], boot['EVC'] - boot[roi], times, 'evc_minus_roi', roi)
        tcs.append(tc); rows += r
    pd.concat(tcs).to_csv(f'{args.out_dir}/evc_pattern_similarity_timecourse.csv', index=False)
    cl = pd.DataFrame(rows)
    cl.to_csv(f'{args.out_dir}/evc_pattern_similarity_clusters.csv', index=False)
    print(cl[cl.p < 0.05].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
