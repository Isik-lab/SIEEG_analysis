"""Bootstrap onset latencies of the EEG -> fMRI ROI decoding (src/latency.py).

Input: the same per-EEG-participant arrays as plot_roi_decoding.py (each EEG
participant's Pearson r and refit-null mean, averaged over fMRI participants).
Bootstrap samples [boot_start, boot_stop) are computed; sample b is seeded by b, so
chunks can run in parallel and every ROI draws the same participants. boot_start = -1
adds the full sample (the observed onsets).
Output: <out_dir>/roi_boot-<start>-<stop>.npz with labels, boots, onsets.

    python scripts/latency_bootstrap.py --boot_start -1 --boot_stop 0
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np

from plot_roi_decoding import load_roi_arrays, N_FLIP
from src.latency import bootstrap_onsets

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']


def main():
    parser = argparse.ArgumentParser(description='Bootstrap ROI onset latencies over EEG participants')
    parser.add_argument('--boot_start', type=int, default=-1, help='-1 includes the full sample')
    parser.add_argument('--boot_stop', type=int, default=1000)
    parser.add_argument('--n_flip', type=int, default=N_FLIP)
    parser.add_argument('--tmin', type=float, default=0, help='earliest onset considered (ms)')
    parser.add_argument('--reg_dir', type=str, default='data/interim/fMRIRegressionTS')
    parser.add_argument('--out_dir', type=str, default='data/interim/LatencyBootstrapTS')
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    values, null_means, rois, times = load_roi_arrays(glob(f'{args.reg_dir}/sub-*_rois.parquet'))
    idx = [list(rois).index(r) for r in ROIS]
    d = values[:, idx] - null_means[:, idx]                       # (S, ROI, T)
    boots = np.arange(args.boot_start, args.boot_stop)
    onsets = bootstrap_onsets(d, times, boots, n_flip=args.n_flip, tmin=args.tmin)
    out = f'{args.out_dir}/roi_boot-{args.boot_start}-{args.boot_stop}.npz'
    np.savez(out, labels=np.array(ROIS), boots=boots, onsets=onsets, n_subj=d.shape[0])
    if args.boot_start < 0:
        for lab, o in zip(ROIS, onsets[0]):
            print(f'{lab}: onset {o} ms (full sample)')
    print('finished', out)


if __name__ == '__main__':
    main()
