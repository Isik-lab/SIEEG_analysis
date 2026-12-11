"""Split-half reliability of the behavioral feature ratings (McMahon et al., 2023).

For each rated feature, the raters of each video are randomly split into two halves
(split separately per video, because different raters rated different videos), the
half means are correlated across the 250 videos (Pearson r), and the correlation is
Spearman-Brown corrected (2r / (1 + r)). The reliability is the mean of the corrected
correlations over --n_splits random splits.

95% confidence intervals: the videos are bootstrap-resampled (--n_boot resamples,
with replacement), the same splits are rescored on each resample, and the CI is the
2.5-97.5 percentiles of the bootstrap distribution of the reliability.

The input is the cleaned individual-rater data; its per-video means reproduce
data/raw/annotations/annotations.csv exactly (communication is stored reverse-coded,
which does not change the reliability).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# question_name in the rater file -> feature name used in the analyses / manuscript
FEATURES = {'expanse': 'spatial expanse',
            'object': 'object directedness',
            'distance': 'agent distance',
            'facingness': 'facingness',
            'joint': 'joint action',
            'communicating': 'communication',
            'valence': 'valence',
            'arousal': 'arousal'}


def split_half_means(ratings, rng, n_splits):
    """ratings: list (one per video) of 1-D arrays of rater responses.
    Returns half means, shape (n_splits, n_videos, 2)."""
    out = np.empty((n_splits, len(ratings), 2))
    for v, r in enumerate(ratings):
        n = len(r)
        for s in range(n_splits):
            perm = rng.permutation(n)
            out[s, v, 0] = r[perm[:n // 2]].mean()
            out[s, v, 1] = r[perm[n // 2:]].mean()
    return out


def spearman_brown_r(halves):
    """halves: (..., n_videos, 2) -> Spearman-Brown corrected Pearson r, shape (...)."""
    a = halves[..., 0] - halves[..., 0].mean(-1, keepdims=True)
    b = halves[..., 1] - halves[..., 1].mean(-1, keepdims=True)
    r = (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))
    return 2 * r / (1 + r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ratings', default='data/raw/annotations/individual_subject_ratings.csv')
    ap.add_argument('--videos', default='data/raw/annotations/annotations.csv',
                    help='stimulus set: only these videos are used')
    ap.add_argument('--out_dir', default='data/interim/RatingReliability')
    ap.add_argument('--n_splits', type=int, default=100)
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.ratings)
    videos = pd.read_csv(args.videos).video_name.tolist()
    df = df[df.video_name.isin(videos)]
    boot_idx = rng.integers(0, len(videos), size=(args.n_boot, len(videos)))

    rows = []
    for q, name in FEATURES.items():
        g = df[df.question_name == q]
        per_video = g.groupby('video_name').likert_response.apply(np.asarray)
        assert per_video.index.nunique() == len(videos), f'{q}: missing videos'
        ratings = [per_video[v] for v in videos]
        n_raters = np.array([len(r) for r in ratings])

        halves = split_half_means(ratings, rng, args.n_splits)   # (splits, videos, 2)
        reliability = spearman_brown_r(halves).mean()
        boot = np.empty(args.n_boot)
        for b in range(args.n_boot):
            boot[b] = spearman_brown_r(halves[:, boot_idx[b]]).mean()
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(feature=name, reliability=reliability, ci_low=lo, ci_high=hi,
                         n_videos=len(videos), raters_min=n_raters.min(),
                         raters_median=np.median(n_raters), raters_max=n_raters.max(),
                         n_raters_total=g.subjectID.nunique()))
        print(f'{name:20s} {reliability:.3f} [{lo:.3f}, {hi:.3f}]  '
              f'raters/video {n_raters.min()}-{n_raters.max()}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / 'rating_reliability.csv', index=False)


if __name__ == '__main__':
    main()
