"""Pre-specified onset-latency comparisons by within-participant label-swap
permutation (src/latency.swap_permutation_onsets, later_p).

--pairs: text file, one comparison per line, "A > B" meaning A is expected LATER
than B, with cells as "feature|ROI" (back-to-back) or "ROI" (ROI decoding), e.g.
    communication|aSTS > alexnet|EVC
Blank lines and lines starting with # are ignored. The pair lists used in the
paper are scripts/latency_pairs_b2b.txt and scripts/latency_pairs_roi.txt.

Run one comparison and one chunk of permutations (e.g. a SLURM array task):
    python scripts/latency_permutation.py --pairs P --index i --perm_start 0 --perm_stop 1000
Summarize (merges all chunks; one-sided p, BH across the list):
    python scripts/latency_permutation.py --pairs P --summarize
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from latency_bootstrap import load_cells
from plot_roi_decoding import N_FLIP
from src.latency import swap_permutation_onsets, later_p


def read_pairs(path):
    pairs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            a, b = [s.strip() for s in line.split('>')]
            pairs.append((a, b))
    return pairs


def stem(a, b):
    return f"{a.replace('|', '-')}_later_{b.replace('|', '-')}"


def load_chunks(out_dir, a, b, n_perm):
    files = sorted(glob(f'{out_dir}/{stem(a, b)}_perm-*.npz'))
    if not files:
        raise FileNotFoundError(f'no chunks for {a} > {b}')
    zs = [np.load(f) for f in files]
    perms = np.concatenate([z['perms'] for z in zs])
    if not np.array_equal(np.sort(perms), np.arange(n_perm)):
        raise ValueError(f'{a} > {b}: permutations found do not cover 0..{n_perm - 1}')
    for z in zs[1:]:
        if not np.array_equal(z['observed'], zs[0]['observed']):
            raise ValueError(f'{a} > {b}: observed onsets differ between chunks')
    return zs[0]['observed'], np.concatenate([z['perm'] for z in zs])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--analysis', choices=['roi', 'b2b'], default='b2b')
    ap.add_argument('--reg_dir', default=None,
                    help='default: data/interim/Back2Back (b2b), data/interim/fMRIRegression (roi)')
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--index', type=int, help='run this comparison (0-based, in --pairs order)')
    ap.add_argument('--perm_start', type=int, default=0)
    ap.add_argument('--perm_stop', type=int, default=10000)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--n_perm', type=int, default=10000, help='total permutations (summarize)')
    ap.add_argument('--n_flip', type=int, default=N_FLIP)
    ap.add_argument('--seed', type=int, default=0, help='swap seed (same swaps for every pair)')
    ap.add_argument('--tmin', type=float, default=0)
    ap.add_argument('--no-normalize', dest='normalize', action='store_false')
    ap.add_argument('--out_dir', default=None,
                    help='default: data/interim/LatencyPermutationB2B or LatencyPermutation')
    args = ap.parse_args()
    reg_dir = args.reg_dir or {'b2b': 'data/interim/Back2Back',
                               'roi': 'data/interim/fMRIRegression'}[args.analysis]
    out_dir = args.out_dir or {'b2b': 'data/interim/LatencyPermutationB2B',
                               'roi': 'data/interim/LatencyPermutation'}[args.analysis]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pairs = read_pairs(args.pairs)

    if args.summarize:
        rows = []
        for a, b in pairs:
            observed, perm = load_chunks(out_dir, a, b, args.n_perm)
            r = later_p(observed, perm)
            rows.append({'later': a, 'earlier': b, 'onset_later': observed[0],
                         'onset_earlier': observed[1], **r})
        df = pd.DataFrame(rows)
        df['p_bh'] = multipletests(df['p'], method='fdr_bh')[1]
        df.to_csv(f'{out_dir}/comparisons.csv', index=False)
        print(df.to_string(index=False))
        return

    a, b = pairs[args.index]
    d, labels, times = load_cells(args.analysis, reg_dir)
    perms = np.arange(args.perm_start, args.perm_stop)
    observed, perm = swap_permutation_onsets(d[:, labels.index(a)], d[:, labels.index(b)], times,
                                             perms, seed=args.seed, n_flip=args.n_flip,
                                             tmin=args.tmin, normalize=args.normalize)
    out = f'{out_dir}/{stem(a, b)}_perm-{args.perm_start:05d}-{args.perm_stop:05d}.npz'
    np.savez(out, observed=observed, perm=perm, perms=perms, times=times,
             pair=np.array([a, b]), n_subj=d.shape[0], seed=args.seed, n_flip=args.n_flip,
             normalize=args.normalize)
    print(f'{a} > {b}: observed onsets {observed}; permutations {perms[0]}-{perms[-1]}: '
          f'{np.isnan(perm).any(axis=1).mean():.3f} with a missing onset -> {out}')


if __name__ == '__main__':
    main()
