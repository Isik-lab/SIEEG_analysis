"""Group statistics and plots for the EEG -> fMRI ROI decoding (fmri_regression.py).

Same statistics as the feature decoding (plot_feature_decoding.py):
  value  each EEG participant's held-out R^2, averaged over the fMRI participants,
         minus the mean of the same average of its refit permutation null
         (chance-corrected R^2)
  CI     95% bootstrap over EEG participants
  test   one-tailed, group-mean R^2 against the group-mean refit null;
         cluster-corrected over time for the time course, uncorrected for the
         50 ms windows
"""
import argparse
import shutil
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from plot_feature_decoding import (load_timecourse, load_latency, plot_full_timecourse,
                                   plot_full_latency, plot_simple)

ROIS = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
ROI_TITLES = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
ROI_COLORS = ['#8bd9b2', '#40b7ad', '#338ea7', '#37659d', '#403c7b', '#2e1e3a']
# visual streams (metadata.stream_name; fmri_regression.py --label stream_name)
STREAMS = ['evc', 'mid_ventral', 'high_ventral', 'mid_lateral', 'high_lateral',
           'mid_parietal', 'high_parietal']
STREAM_TITLES = ['EVC (stream)', 'Mid ventral', 'High ventral', 'Mid lateral', 'High lateral',
                 'Mid parietal', 'High parietal']
STREAM_COLORS = ['#8bd9b2', '#f4a582', '#b2182b', '#6baed6', '#08519c', '#bcbddc', '#54278f']
SIMPLE = {'rois': ['EVC', 'LOC', 'aSTS'], 'titles': ['EVC', 'LOC', 'aSTS-SI'],
          'colors': ['#8bd9b2', '#338ea7', '#2e1e3a']}


def load_roi_arrays(files, rois):
    """Per-EEG-participant scores (S, R, T) and nulls (S, R, T, P), each averaged
    over the fMRI participants within an ROI."""
    values, nulls, times = [], [], None
    for file in tqdm(sorted(files), desc='loading files'):
        df = pd.read_parquet(file)
        df = df[df.roi_name.isin(rois)]
        null_cols = [c for c in df.columns if c.startswith('null_perm_')]
        mean = df.groupby(['roi_name', 'time'])[['value'] + null_cols].mean()
        mean = mean.reindex(pd.MultiIndex.from_product([rois, np.sort(df.time.unique())]))
        if mean.isna().any().any():
            raise ValueError(f'{file}: missing ROIs or time points')
        t = mean.index.get_level_values(1).unique().to_numpy()
        if times is None:
            times = t
        elif not np.array_equal(times, t):
            raise ValueError(f'{file}: time points differ from the other files')
        shape = (len(rois), len(times))
        values.append(mean['value'].to_numpy().reshape(shape))
        nulls.append(mean[null_cols].to_numpy(dtype=np.float32).reshape(shape + (len(null_cols),)))
    print(f'Loaded {len(values)} EEG participants, {len(rois)} ROIs, {len(times)} time points, '
          f'{nulls[0].shape[-1]} permutations')
    return np.stack(values), np.stack(nulls), times


def to_roi(df):
    """The shared statistics label groups 'feature'; here they are ROIs."""
    return df.rename(columns={'feature': 'roi_name'})


def select(df, rois):
    df = df.loc[df['roi_name'].isin(rois)].reset_index(drop=True)
    df['roi_name'] = pd.Categorical(df['roi_name'], categories=rois, ordered=True)
    df = df.sort_values(['roi_name', df.columns[1]]).reset_index(drop=True)
    return df.rename(columns={'roi_name': 'feature'})  # the plot functions group by 'feature'


class PlotROIDecoding:
    def __init__(self, args):
        self.out_dir = args.out_dir
        self.out_csv = args.out_csv
        self.regression_dir = args.regression_dir
        self.overwrite = args.overwrite
        self.final_plot = args.final_plot
        self.streams = args.streams
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        print(vars(self))

    def copy_final(self, name):
        if self.final_plot is None or Path(self.final_plot).resolve() == Path(self.out_dir).resolve():
            return
        Path(self.final_plot).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f'{self.out_dir}/{name}', f'{self.final_plot}/{name}')

    def run(self):
        if self.streams:
            return self.run_streams()
        time_csv = f'{self.out_dir}/{self.out_csv}'
        latency_csv = f'{self.out_dir}/roi_decoding_latency.csv'
        if self.overwrite or not Path(time_csv).is_file():
            values, nulls, times = load_roi_arrays(glob(f'{self.regression_dir}/*_rois.parquet'), ROIS)
            to_roi(load_timecourse(values, nulls, ROIS, times)).to_csv(time_csv, index=False)
            to_roi(load_latency(values, nulls, ROIS, times)).to_csv(latency_csv, index=False)
        df_time, df_latency = pd.read_csv(time_csv), pd.read_csv(latency_csv)

        sns.set_context(context='paper')
        for ext in ['pdf', 'png']:  # png for the HTML report
            plot_full_timecourse(f'{self.out_dir}/supplement_rois_timecourse.{ext}',
                                 select(df_time, ROIS), ROI_COLORS, ROI_TITLES)
        plot_full_latency(f'{self.out_dir}/supplement_rois_latency.pdf',
                          select(df_latency, ROIS), ROI_COLORS, ROI_TITLES)
        plot_simple(f'{self.out_dir}/roi_plot.pdf', select(df_time, SIMPLE['rois']),
                    SIMPLE['colors'], SIMPLE['titles'])
        for name in ['supplement_rois_timecourse.pdf', 'supplement_rois_latency.pdf', 'roi_plot.pdf']:
            self.copy_final(name)

    def run_streams(self):
        time_csv = f'{self.out_dir}/stream_decoding_timecourse.csv'
        latency_csv = f'{self.out_dir}/stream_decoding_latency.csv'
        if self.overwrite or not Path(time_csv).is_file():
            values, nulls, times = load_roi_arrays(glob(f'{self.regression_dir}/*_streams.parquet'), STREAMS)
            to_roi(load_timecourse(values, nulls, STREAMS, times)).to_csv(time_csv, index=False)
            to_roi(load_latency(values, nulls, STREAMS, times)).to_csv(latency_csv, index=False)
        df_time, df_latency = pd.read_csv(time_csv), pd.read_csv(latency_csv)
        sns.set_context(context='paper')
        plot_full_timecourse(f'{self.out_dir}/supplement_streams_timecourse.pdf',
                             select(df_time, STREAMS), STREAM_COLORS, STREAM_TITLES)
        plot_full_latency(f'{self.out_dir}/supplement_streams_latency.pdf',
                          select(df_latency, STREAMS), STREAM_COLORS, STREAM_TITLES)
        for name in ['supplement_streams_timecourse.pdf', 'supplement_streams_latency.pdf']:
            self.copy_final(name)


def main():
    parser = argparse.ArgumentParser(description='Plot the EEG -> fMRI ROI decoding results')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--final_plot', '-p', type=str, default=None,
                        help='optional directory to copy the final figures to')
    parser.add_argument('--out_dir', '-o', type=str, help='directory for outputs',
                        default='data/interim/PlotROIDecoding')
    parser.add_argument('--out_csv', type=str, help='output csv',
                        default='roi_decoding_timecourse.csv')
    parser.add_argument('--streams', action=argparse.BooleanOptionalAction, default=False,
                        help='plot the visual-stream decoding (*_streams.parquet) instead of the ROIs')
    parser.add_argument('--regression_dir', '-r', type=str, help='directory for input',
                        default='data/interim/fMRIRegression')
    args = parser.parse_args()
    PlotROIDecoding(args).run()


if __name__ == '__main__':
    main()
