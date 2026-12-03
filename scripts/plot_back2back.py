"""Group statistics and plots for the back-to-back (joint) regression
(back_to_back.py).

Same statistics as the feature decoding (plot_feature_decoding.py), per feature
and ROI:
  value  each EEG participant's held-out R^2 of the feature model of the
         EEG-predicted fMRI, averaged over the fMRI participants, minus the mean
         of the same average of its permutation null (feature shuffled across
         training videos, stage 2 refit): chance-corrected R^2
  CI     95% bootstrap over EEG participants
  test   one-tailed, group-mean R^2 against the group-mean null; cluster-corrected
         over time for the time courses, uncorrected for the 50 ms windows
"""
import argparse
import shutil
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from tqdm import tqdm

from plot_feature_decoding import (load_timecourse, load_latency, plot_full_timecourse,
                                   plot_full_latency, draw_timecourse, finish_time_axis,
                                   y_limits, Y_LABEL)
from plot_roi_decoding import load_roi_arrays, ROIS, ROI_TITLES

FEATURES = ['alexnet', 'moten', 'expanse', 'object', 'agent_distance', 'facingness',
            'joint_action', 'communication', 'valence', 'arousal']
FEATURE_TITLES = ['AlexNet-conv2', 'motion energy', 'spatial expanse', 'object directedness',
                  'agent distance', 'facingness', 'joint action', 'communication', 'valence', 'arousal']
COLORS = ['#fed395', '#fea973', '#fa7d5e', '#e95462', '#c83e73', '#a3307e', '#7e2482',
          '#59157e', '#331067', '#120d31']
MAIN = {'rois': ['EVC', 'LOC', 'aSTS'], 'roi_titles': ['EVC', 'LOC', 'aSTS-SI'],
        'features': ['alexnet', 'agent_distance', 'communication'],
        'legends': ['AlexNet conv2', 'agent distance', 'communication'],
        'colors': ['#fed395', '#c83e73', '#59157e']}


def select_features(df, features):
    df = df.loc[df['feature'].isin(features)].reset_index(drop=True)
    df['feature'] = pd.Categorical(df['feature'], categories=features, ordered=True)
    return df.sort_values(['feature', df.columns[2]]).reset_index(drop=True)


def plot_main(out_file, df_time):
    """Main figure: one panel per ROI, the selected features overlaid."""
    rois = MAIN['rois']
    fig, axes = plt.subplots(len(rois), 1, figsize=(7.5, 5), sharex=True)
    for ax, roi, title in zip(axes, rois, MAIN['roi_titles']):
        roi_df = select_features(df_time[df_time.roi_name == roi], MAIN['features'])
        ymin, ymax, rng = y_limits(roi_df, n_sig_rows=len(MAIN['features']))
        sig_y = ymin + 0.03 * rng
        for (_, feature_df), color in zip(roi_df.groupby('feature', observed=True), MAIN['colors']):
            draw_timecourse(ax, feature_df, color, sig_y, sig_y + 0.01 * rng)
            sig_y += 0.05 * rng
        finish_time_axis(ax, ymin, ymax)
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_ylabel(Y_LABEL)
    axes[-1].set_xlabel('Time (ms)')
    axes[0].legend([Line2D([0], [0], color=c, lw=2) for c in MAIN['colors']], MAIN['legends'],
                   loc='upper right', fontsize=8, handlelength=1, handleheight=1)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


class PlotBack2Back:
    def __init__(self, args):
        self.input_dir = args.input_dir
        self.output_dir = args.output_dir
        self.overwrite = args.overwrite
        self.final_plot = args.final_plot
        Path(self.output_dir).mkdir(exist_ok=True, parents=True)
        print(vars(self))

    def load_and_process_data(self):
        time_csv = f'{self.output_dir}/joint_decoding_timecourse.csv'
        latency_csv = f'{self.output_dir}/joint_decoding_latency.csv'
        if self.overwrite or not Path(time_csv).is_file():
            df_time, df_latency = [], []
            for feature in tqdm(FEATURES, desc='Feature group summary'):
                files = glob(f'{self.input_dir}/*_feature-{feature}.parquet')
                if not files:
                    print(f'No results for {feature}; skipped')
                    continue
                values, nulls, times = load_roi_arrays(files, ROIS)
                for out, fn in [(df_time, load_timecourse), (df_latency, load_latency)]:
                    stats = fn(values, nulls, ROIS, times).rename(columns={'feature': 'roi_name'})
                    stats.insert(0, 'feature', feature)
                    out.append(stats)
            pd.concat(df_time, ignore_index=True).to_csv(time_csv, index=False)
            pd.concat(df_latency, ignore_index=True).to_csv(latency_csv, index=False)
        return pd.read_csv(time_csv), pd.read_csv(latency_csv)

    def copy_final(self, name, final_name=None):
        if self.final_plot is None or Path(self.final_plot).resolve() == Path(self.output_dir).resolve():
            return
        Path(self.final_plot).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f'{self.output_dir}/{name}', f'{self.final_plot}/{final_name or name}')

    def run(self):
        df_time, df_latency = self.load_and_process_data()
        sns.set_context(context='paper', font_scale=1)
        present = [f for f in FEATURES if f in set(df_time.feature)]
        titles = [t for f, t in zip(FEATURES, FEATURE_TITLES) if f in present]
        colors = [c for f, c in zip(FEATURES, COLORS) if f in present]
        for roi, roi_title in zip(ROIS, ROI_TITLES):
            for ext in ['pdf', 'png']:  # png for the HTML report
                plot_full_timecourse(f'{self.output_dir}/supplemental_{roi}_timecourse.{ext}',
                                     select_features(df_time[df_time.roi_name == roi], present),
                                     colors, titles, suptitle=roi_title)
            plot_full_latency(f'{self.output_dir}/supplemental_{roi}_latency.pdf',
                              select_features(df_latency[df_latency.roi_name == roi], present),
                              colors, titles, suptitle=roi_title)
            for kind in ['timecourse', 'latency']:
                self.copy_final(f'supplemental_{roi}_{kind}.pdf')
        if set(MAIN['features']) <= set(present):
            plot_main(f'{self.output_dir}/joint_timecourse.pdf', df_time)
            self.copy_final('joint_timecourse.pdf', 'Figure4.pdf')


def main():
    parser = argparse.ArgumentParser(description='Plot the Back2Back regression results')
    parser.add_argument('--input_dir', type=str, help='directory with the back_to_back.py results',
                        default='data/interim/Back2Back')
    parser.add_argument('--output_dir', type=str, help='directory for outputs',
                        default='data/interim/PlotBack2Back')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--final_plot', '-p', type=str, default=None,
                        help='optional directory to copy the final figures to')
    args = parser.parse_args()
    PlotBack2Back(args).run()


if __name__ == '__main__':
    main()
