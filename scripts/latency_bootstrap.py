"""Bootstrap onset and peak latencies (src/latency.py) for the EEG feature
decoding, the EEG -> fMRI ROI decoding, the stream decoding, or the back-to-back
regression of one feature. Method and references: reports/latency_methods.md.

The inputs are the same per-EEG-participant arrays as the plots:
  feature    FeatureRegression/*_features.parquet, plot_feature_decoding.FEATURES
             (each EEG participant's R^2 and refit null)
The fMRI analyses use each EEG participant's R^2 and refit null averaged over the
fMRI participants:
  roi        fMRIRegression/*_rois.parquet, ROIs of plot_roi_decoding.ROIS
  stream     fMRIRegression/*_streams.parquet, plot_roi_decoding.STREAMS
  back2back  Back2Back/*_feature-<feature>.parquet, plot_roi_decoding.ROIS

Bootstrap samples [boot_start, boot_stop) are computed (sample b is seeded by b,
so chunks can run in parallel and every analysis draws the same participants);
boot_start = -1 adds the full sample (the observed latencies).
Output: <out_dir>/<name>_boot-<start>-<stop>.npz with labels, boots, onsets, peaks.
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np

from src.latency import bootstrap_latencies
from plot_roi_decoding import load_roi_arrays, ROIS, STREAMS
from plot_feature_decoding import load_subject_arrays, FEATURES


def load(args):
    if args.analysis == 'feature':
        values, nulls, features, times, _ = load_subject_arrays(
            glob(f'{args.feature_dir}/*_features.parquet'))
        missing = set(FEATURES) - set(features)
        if missing:
            raise ValueError(f'features missing from the decoding results: {missing}')
        idx = [features.index(f) for f in FEATURES]
        return values[:, idx], nulls[:, idx], times, FEATURES, 'feature'
    if args.analysis == 'roi':
        files, labels, name = glob(f'{args.fmri_dir}/*_rois.parquet'), ROIS, 'roi'
    elif args.analysis == 'stream':
        files, labels, name = glob(f'{args.fmri_dir}/*_streams.parquet'), STREAMS, 'stream'
    else:
        files = glob(f'{args.b2b_dir}/*_feature-{args.feature}.parquet')
        labels, name = ROIS, f'back2back_feature-{args.feature}'
    values, nulls, times = load_roi_arrays(files, labels)
    return values, nulls, times, labels, name


def main():
    parser = argparse.ArgumentParser(description='Bootstrap onset/peak latencies over EEG participants')
    parser.add_argument('--analysis', type=str, default='roi', choices=['feature', 'roi', 'stream', 'back2back'])
    parser.add_argument('--feature', '-x', type=str, default=None, help='back2back feature')
    parser.add_argument('--boot_start', type=int, default=-1, help='-1 includes the full sample')
    parser.add_argument('--boot_stop', type=int, default=1000)
    parser.add_argument('--tmin', type=float, default=0, help='earliest onset/peak considered (ms)')
    parser.add_argument('--tmax', type=float, default=1000, help='latest peak considered (ms)')
    parser.add_argument('--smooth_window', type=int, default=11,
                        help='samples in the moving average before finding the peak (as the plots)')
    parser.add_argument('--feature_dir', type=str, default='data/interim/FeatureRegression')
    parser.add_argument('--fmri_dir', type=str, default='data/interim/fMRIRegression')
    parser.add_argument('--b2b_dir', type=str, default='data/interim/Back2Back')
    parser.add_argument('--out_dir', type=str, default='data/interim/LatencyBootstrap')
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    values, nulls, times, labels, name = load(args)
    boots = np.arange(args.boot_start, args.boot_stop)
    onsets, peaks = bootstrap_latencies(values, nulls, times, boots, args.tmin, args.tmax,
                                        args.smooth_window)
    out = f'{args.out_dir}/{name}_boot-{args.boot_start}-{args.boot_stop}.npz'
    np.savez(out, labels=np.array(labels), boots=boots, onsets=onsets, peaks=peaks,
             n_subj=values.shape[0])
    if args.boot_start < 0:
        for lab, o, p in zip(labels, onsets[0], peaks[0]):
            print(f'{lab}: onset {o} ms, peak {p} ms (full sample)')
    print('finished', out)


if __name__ == '__main__':
    main()
