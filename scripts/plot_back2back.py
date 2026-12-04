import argparse
import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm 
from plot_roi_decoding import load_roi_arrays, load_timecourse, load_latency, SMOOTH_WINDOW
from src.temporal import smooth
from scipy import ndimage
from pathlib import Path
import os
from matplotlib.lines import Line2D
from src.temporal import bin_time_windows_cut
import shutil


class PlotBack2Back:
    def __init__(self, args):
        self.input_dir = args.input_dir
        self.output_dir = args.output_dir
        self.overwrite = args.overwrite
        Path(self.output_dir).mkdir(exist_ok=True, parents=True)
        self.final_plot = args.final_plot   
        # r: the published layout (fixed y ranges and bar positions on the r scale).
        # r2: y ranges, significance-bar positions and star offsets from the data range.
        self.metric = args.metric
        self.ylabel = {'r': 'Prediction ($r$)', 'r2': 'Prediction ($R^2$)'}[self.metric]
        
        # Constants
        self.rois = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']
        self.features = ['alexnet', 'moten', 'expanse', 'object',
                        'agent_distance', 'facingness',
                        'joint_action', 'communication', 
                        'valence', 'arousal']
        self.roi_titles = ['EVC', 'MT', 'LOC', 'EBA', 'pSTS-SI', 'aSTS-SI']
        self.feature_titles = ['AlexNet-conv2', 'motion energy', 
                             'spatial expanse', 'object directedness',
                             'agent distance', 'facingness',
                             'joint action', 'communication', 'valence', 'arousal']
        self.colors = ['#fed395', '#fea973', '#fa7d5e', '#e95462',
                       '#c83e73', '#a3307e', '#7e2482', '#59157e', '#331067', '#120d31']
        
        # Reduced set constants
        self.reduced_rois = ['EVC', 'LOC', 'aSTS']
        self.reduced_features = ['alexnet', 'agent_distance', 'communication']
        self.reduced_rois_titles = ['EVC', 'LOC', 'aSTS-SI']
        self.reduced_features_legends = ['AlexNet conv2','agent distance', 'communication']
        self.reduced_colors = ['#fed395','#c83e73', '#59157e']
        
        self.stats_pos_start = {'EVC': -.275, 'LOC': -.08, 'aSTS': -.08}

    def load_and_process_data(self):
        """Load and process data if not already processed"""
        if not os.path.isfile(f'{self.output_dir}/joint_decoding_timecourse.csv') or self.overwrite:
            df_timecourse = []
            df_latency = []
            for feature in tqdm(self.features, desc='Feature group summary', leave=True):
                arrays = self._load_feature_arrays(feature)

                # Time course
                df_timecourse_feature = self._calculate_timecourse(arrays)
                df_timecourse_feature['feature'] = feature
                df_timecourse.append(df_timecourse_feature)

                # Latency
                df_latency_feature = self._calculate_latency(arrays)
                df_latency_feature['feature'] = feature
                df_latency.append(df_latency_feature)
                
            # Time course
            df_timecourse = pd.concat(df_timecourse, ignore_index=True).reset_index(drop=True)
            df_timecourse.to_csv(f'{self.output_dir}/joint_decoding_timecourse.csv', index=False)

            # Latency
            df_latency = pd.concat(df_latency, ignore_index=True).reset_index(drop=True)
            df_latency.to_csv(f'{self.output_dir}/joint_decoding_latency.csv', index=False)
        else:
            df_timecourse = pd.read_csv(f'{self.output_dir}/joint_decoding_timecourse.csv')
            df_latency = pd.read_csv(f'{self.output_dir}/joint_decoding_latency.csv')

            df_latency = df_latency.loc[df_latency.roi_name.isin(self.rois)].reset_index(drop=True)
            df_timecourse = df_timecourse.loc[df_timecourse.roi_name.isin(self.rois)].reset_index(drop=True)

        return df_timecourse, df_latency

    def _load_feature_arrays(self, feature):
        """Each EEG participant's score and refit-null mean (chance), averaged over the
        fMRI participants, for the plotted ROIs (plot_roi_decoding.load_roi_arrays)."""
        files = glob(f'{self.input_dir}/sub-*_feature-{feature}.parquet')
        values, null_means, rois, times = load_roi_arrays(files)
        idx = [list(rois).index(r) for r in self.rois]
        return values[:, idx], null_means[:, idx], np.array(self.rois), times

    def _calculate_timecourse(self, arrays):
        """Group statistics as for ROI decoding: mean r over EEG participants (not
        chance-corrected), 95% bootstrap CI over participants, one-tailed sign-flip
        test of r minus each participant's chance, cluster-corrected over time within
        each feature x ROI."""
        return load_timecourse(*arrays)

    def _calculate_latency(self, arrays):
        """The same statistics on 50 ms windows (0-300 ms starts), uncorrected."""
        return load_latency(*arrays)

    def _prepare_full_stats(self, df):
        """Prepare full statistics dataframe"""
        stats_df = df.loc[df['feature'].isin(self.features)].reset_index(drop=True)
        stats_df['feature'] = pd.Categorical(stats_df['feature'], categories=self.features, ordered=True)
        stats_df = stats_df.loc[stats_df['roi_name'].isin(self.rois)].reset_index(drop=True)
        stats_df['roi_name'] = pd.Categorical(stats_df['roi_name'], categories=self.rois, ordered=True)
        return stats_df

    def _prepare_reduced_stats(self, df):
        """Prepare reduced statistics dataframe"""
        stats_df = df.loc[df['roi_name'].isin(self.reduced_rois)].reset_index(drop=True)
        stats_df = stats_df.loc[stats_df['feature'].isin(self.reduced_features)].reset_index(drop=True)
        stats_df['roi_name'] = pd.Categorical(stats_df['roi_name'], categories=self.reduced_rois, ordered=True)
        stats_df['feature'] = pd.Categorical(stats_df['feature'], categories=self.reduced_features, ordered=True)
        return stats_df

    def _get_alpha(self, color):
        """Get alpha value based on color"""
        alpha = 0.1 if color == '#404040' else 0.2
        alpha += 0.2 if color == '#F5DD40' else 0
        return alpha

    def _smooth_data(self, df):
        """Smooth data using the kernel"""
        # centered moving average for display only (statistics are on unsmoothed data)
        return {key: smooth(df[key].to_numpy(), window_size=SMOOTH_WINDOW)
                for key in ['score', 'high_ci', 'low_ci']}

    def _data_range(self, df):
        """Smoothed CI range of all curves in df (used for the r2 layout)."""
        lo, hi = [], []
        for _, g in df.groupby('feature', observed=True):
            sm = self._smooth_data(g)
            lo.append(np.nanmin(sm['low_ci'])); hi.append(np.nanmax(sm['high_ci']))
        lo, hi = min(lo), max(hi)
        return lo, hi, hi - lo

    ######### PLOT THE SUPPLEMENTAL LATENCY ##################
    def plot_full_latency(self, stats_df, xmin=0, xmax=300,
                          jitter_start=18, x_padding=10, jitter=4,
                          scatter_size=8, linewidth=1):
        """Plot full results for all ROIs and features"""
        fig, axes = plt.subplots(3, 2, figsize=(7.5, 6), 
                                 sharex=True)
        axes = axes.flatten()
        for (iroi, roi), (_, roi_df) in zip(enumerate(self.roi_titles), stats_df.groupby('roi_name', observed=True)):
            ax = axes[iroi]
            
            self._plot_feature_latency(roi_df, axes[iroi],
                                       jitter_start=jitter_start,
                                       jitter_size=jitter, 
                                       linewidth=linewidth,
                                       scatter_size=scatter_size)
            ymin, ymax = ax.get_ylim()
            ax.set_ylim([ymin, ymax + (0.3 if self.metric == 'r' else 0.3 * (ymax - ymin))])
            ax.vlines(x=list(np.arange(xmin+25, xmax, step=50)), 
                      ymin=ymin, ymax=ymax,
                      color='gray', linewidth=.7, alpha=0.5)
            # ax.legend(bbox_to_anchor=(1.05, .75), loc='upper left')
            ax.set_xlim([xmin-jitter_start-x_padding, xmax+jitter_start+x_padding])
            ax.set_xticks(list(np.arange(xmin, xmax+1, step=50)))
            ax.spines[['right', 'top']].set_visible(False)
            ax.hlines(y=0, xmin=xmin-jitter_start-x_padding,
                      xmax=xmax+jitter_start+x_padding,
                      color='grey', zorder=0, linewidth=1)
            ax.set_ylim([ymin, ymax])
            if iroi % 2 == 0: 
                ax.set_ylabel(self.ylabel)

            if iroi == 0:
                handles, labels = ax.get_legend_handles_labels()
                fig.legend(
                    handles,
                    labels,
                    loc="upper center",         # Place the legend above the figure
                    bbox_to_anchor=(0.5, 0.995),  # Adjust the anchor to center above the figure
                    ncol=5,                      # Number of columns in the legend
                    fontsize=8                  # Font size
                )
            
            if (iroi == len(self.roi_titles)-2) or (iroi == len(self.roi_titles)-1):
                ax.set_xticklabels(['0-50', '50-100', '100-150', '150-200', '200-250', '250-300', '300-350'])
                ax.tick_params(axis='x', labelsize=6.5)
                ax.set_xlabel('Time bin (ms)')
            
            ax.set_title(roi)

        plt.subplots_adjust(top=0.94)
        plt.tight_layout(rect=[0, 0, 1, 0.94])      
        for ext in ['pdf', 'png']:
            plt.savefig(f'{self.output_dir}/supplemental_joint_latency.{ext}', dpi=200)

    def _plot_feature_latency(self, roi_df, ax, jitter_start=18,
                              jitter_size=4, linewidth=1,
                              scatter_size=8):
        """Plot features for a specific ROI"""
        jitter = -1*jitter_start
        for ifeature, (_, feature_df) in enumerate(roi_df.groupby('feature', observed=True)):
            feature = self.feature_titles[ifeature]
            color = self.colors[ifeature]

            ax.vlines(x=feature_df['time_window']+jitter, 
                      ymin=feature_df['low_ci'], ymax=feature_df['high_ci'],
                      color=color, linewidth=linewidth)
            ax.scatter(feature_df['time_window']+jitter, feature_df['score'],
                       s=scatter_size, color=color, label=feature)
            
            offset = 0.015 if self.metric == 'r' else 0.03 * (roi_df['high_ci'].max() - roi_df['low_ci'].min())
            sigs = feature_df['high_ci'][feature_df['p'] < 0.05] + offset
            sigs_time = feature_df['time_window'][feature_df['p'] < 0.05] + (jitter-1.75)
            for sig, sig_time in zip(sigs, sigs_time):
                ax.text(sig_time, sig, '*', fontsize='x-small')
            jitter += jitter_size
            
    ######### PLOT THE SUPPLEMENTAL TIMECOURSE ##################
    def plot_full_timecourse(self, stats_df):
        """Plot full results for all ROIs and features"""
        for roi, (_, roi_df) in zip(self.roi_titles, stats_df.groupby('roi_name', observed=True)):
            fig, axes = plt.subplots(5, 2, figsize=(7.5, 9), sharex=True, sharey=True)
            axes = axes.flatten()
            if self.metric == 'r':
                ymin, ymax, stats_pos, text_dy = -0.2, (0.4 if roi not in ['EVC', 'PPA', 'FFA'] else 0.75), -.12, 0.0075
            else:
                lo, hi, rng = self._data_range(roi_df)
                stats_pos, text_dy = lo - 0.06 * rng, 0.02 * rng
                ymin, ymax = lo - 0.12 * rng, hi + 0.05 * rng
            self._plot_features(roi_df, axes, ymin, ymax, stats_pos, text_dy)
            fig.suptitle(roi)
            plt.tight_layout()
            for ext in ['pdf', 'png']:
                plt.savefig(f'{self.output_dir}/supplemental_{roi}_timecourse.{ext}', dpi=200)

    def _plot_features(self, roi_df, axes, ymin, ymax, stats_pos, text_dy):
        """Plot features for a specific ROI"""
        order_counter = 0
        
        for ifeature, (_, feature_df) in enumerate(roi_df.groupby('feature', observed=True)):
            feature, color, ax = self.feature_titles[ifeature], self.colors[ifeature], axes[ifeature]
            alpha = self._get_alpha(color)
            
            smoothed_data = self._smooth_data(feature_df)
            self._plot_feature_data(ax, feature_df, smoothed_data, color, alpha, order_counter, stats_pos, text_dy)
            ax.set_title(feature)
            ax.set_xlim([-200, 1000])
            ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax,
                    linestyles='dashed', colors='grey',
                    linewidth=1, zorder=0)
            ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey',
                    linewidth=1, zorder=0)
            ax.spines[['right', 'top']].set_visible(False)
            ax.set_ylim([ymin, ymax])
            
            if ifeature % 2 == 0:
                ax.set_ylabel(self.ylabel)
            if ifeature >= 8:
                ax.set_xlabel('Time (ms)')
            
            order_counter += 2

    def _plot_feature_data(self, ax, feature_df, smoothed_data, color, alpha, order_counter, stats_pos, text_dy):
        """Plot feature data on the given axes"""
        # Plot confidence interval
        ax.fill_between(x=feature_df['time'], 
                       y1=smoothed_data['low_ci'], 
                       y2=smoothed_data['high_ci'],
                       edgecolor=None, color=color, alpha=alpha, 
                       zorder=order_counter)
        
        # Plot mean line
        ax.plot(feature_df['time'], smoothed_data['score'],
                color=color, zorder=order_counter + 1,
                linewidth=1.5)

        # Plot significance markers
        label, n = ndimage.label(feature_df['p'] < 0.05)
        onset = None        
        for icluster in range(1, n+1):
            time_cluster = feature_df['time'].to_numpy()[label == icluster]
            if onset is None: 
                onset = time_cluster.min()
                ax.text(x=time_cluster.min(), 
                        y=stats_pos+text_dy,
                        s=f'{onset:.0f} ms',
                        fontsize=6)
            ax.hlines(y=stats_pos, xmin=time_cluster.min(),
                     xmax=time_cluster.max(),
                     color=color, zorder=0, linewidth=1.5)

    ###################
    # PLOT THE MAIN FIGURE
    def plot_reduced_results(self, df_timecourse_reduced, df_latency_reduced, 
                             jitter_size=12, xmin=0, xmax=300, x_padding=10):
        """Plot results for reduced set of ROIs and features"""
        n_rois = len(self.reduced_rois_titles)
        fig, axes = plt.subplots(n_rois, 1,
                                 figsize=(7.5, 5)) 
                                #  width_ratios=[7, 3])
        
        # iterator = enumerate(zip(df_timecourse_reduced.groupby('roi_name', observed=True),
        #                          df_latency_reduced.groupby('roi_name', observed=True)))
        iterator = enumerate(df_timecourse_reduced.groupby('roi_name', observed=True))
        for iroi, (roi_name, roi_timecourse) in iterator:
            title = self.reduced_rois_titles[iroi]
            lines, (ymin, ymax) = self._plot_reduced_timecourse(axes[iroi], 
                                                          title, roi_name,
                                                          roi_timecourse)
            if self.metric == 'r':
                ymin_round, ymax_round = np.floor(ymin*10)/10, np.ceil(ymax*10)/10
            else:
                ymin_round, ymax_round = ymin, ymax
            axes[iroi].vlines(x=[0, 500], ymin=ymin_round, ymax=ymax_round,
                    linestyles='dashed', colors='grey',
                    linewidth=1, zorder=0)
            axes[iroi].set_ylim([ymin_round, ymax_round])
            axes[iroi].set_ylabel(self.ylabel)
            if iroi == (n_rois - 1):
                axes[iroi].tick_params(axis='x', labelsize=8)
                axes[iroi].set_xlabel('Time (ms)')
            else:
                axes[iroi].set_xticklabels([])

            if self.metric == 'r2':
                pass  # matplotlib's default ticks
            elif roi_name == 'EVC':
                yticks = list(np.arange(ymin_round, ymax_round, 0.1)[::3])
            elif 'STS' in roi_name:
                yticks = list(np.arange(ymin_round, ymax_round, 0.1)[::2])
            else:
                yticks = list(np.arange(ymin_round, ymax_round, 0.1))
            if self.metric == 'r':
                axes[iroi].set_yticks(yticks)

        fig.legend(lines, self.reduced_features_legends, 
                    loc="lower center",         # Position the legend at the bottom-center
                    bbox_to_anchor=(0.5, .0),
                    ncol=3,                      # Number of columns in the legend
                    fontsize=8)
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        fig.text(0.01, .95, 'A', ha='center', fontsize=12)
        # fig.text(0.7, .95, 'D', ha='center', fontsize=12)
        fig.text(0.01, .66, 'B', ha='center', fontsize=12)
        # fig.text(0.7, .66, 'E', ha='center', fontsize=12)
        fig.text(0.01, .37, 'C', ha='center', fontsize=12)
        # fig.text(0.7, .37, 'F', ha='center', fontsize=12)
        for ext in ['pdf', 'png']:
            plt.savefig(f'{self.output_dir}/joint_timecourse.{ext}', dpi=200)

    ###################
    def _plot_reduced_timecourse(self, ax, title, roi_name, cur_df):
        """Plot reduced ROI results"""
        order_counter = 0
        if self.metric == 'r':
            stats_pos, step, text_dy = self.stats_pos_start[roi_name], 0.075, 0.0075
        else:
            lo, hi, rng = self._data_range(cur_df)
            stats_pos, step, text_dy = lo - 0.08 * rng, 0.1 * rng, 0.025 * rng
        custom_lines = []
        iterator = zip(self.reduced_colors, cur_df.groupby('feature', observed=True))
        for color, (_, feature_df) in iterator:
            smoothed_data = self._smooth_data(feature_df)
            alpha = self._get_alpha(color)
            
            # Plot data
            ax.fill_between(x=feature_df['time'], 
                          y1=smoothed_data['low_ci'],
                          y2=smoothed_data['high_ci'],
                          edgecolor=None, color=color, alpha=alpha, 
                          zorder=order_counter)
            order_counter += 1
            
            ax.plot(feature_df['time'], smoothed_data['score'],
                   color=color, zorder=order_counter,
                   linewidth=1.5)
            custom_lines.append(Line2D([0], [0], color=color, lw=2))
            
            # Plot significance
            label, n = ndimage.label(feature_df['p'] < 0.05)
            onset = None
            for icluster in range(1, n+1):
                time_cluster = feature_df['time'].to_numpy()[label == icluster]
                if onset is None:
                    onset = time_cluster.min()
                    ax.text(x=time_cluster.min(), 
                            y=stats_pos+text_dy,
                            s=f'{onset:.0f} ms',
                            fontsize=6)
                ax.hlines(y=stats_pos, xmin=time_cluster.min(),
                        xmax=time_cluster.max(),
                        color=color, zorder=0, linewidth=1.5)
            stats_pos -= step
            order_counter += 1
            
        ymin, ymax = ax.get_ylim()
        ax.set_xlim([-200, 1000])
        ax.hlines(y=0, xmin=-200, xmax=1000, colors='grey',
                    linewidth=1, zorder=0)
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylim([ymin, ymax])
        ax.set_title(title)
        return custom_lines, (ymin, ymax)

    def _plot_reduced_latency(self, ax, cur_df, jitter_size=12, xmin=0, xmax=300, x_padding=10):
        order_counter = -1
        jitter = -1 * jitter_size
        iterator = zip(self.reduced_colors, cur_df.groupby('feature', observed=True))
        for color, (_, feature_df) in iterator:
            order_counter +=1
            ax.vlines(x=feature_df['time_window']+jitter, 
                        ymin=feature_df['low_ci'], ymax=feature_df['high_ci'],
                        color=color,
                        zorder=order_counter)
            order_counter +=1
            ax.scatter(feature_df['time_window']+jitter, feature_df['score'],
                    color=color, zorder=order_counter, s=15)
            
            sigs = feature_df['high_ci'][feature_df['p'] < 0.05] + 0.02
            sigs_time = feature_df['time_window'][feature_df['p'] < 0.05] + (jitter-2.5)
            for sig, sig_time in zip(sigs, sigs_time):
                ax.text(sig_time, sig, '*', fontsize='x-small')
            jitter += jitter_size

        ax.spines[['right', 'top']].set_visible(False)
        ax.hlines(y=0, xmin=xmin-jitter_size-x_padding, xmax=xmax+jitter_size+x_padding,
                  color='gray', zorder=0, linewidth=1)

    def run(self):
        """Main execution method"""
        # Load and process data
        df_timecourse, df_latency = self.load_and_process_data()
        
        # Prepare full stats dataframe
        df_timecourse_full = self._prepare_full_stats(df_timecourse)
        df_latency_full = self._prepare_full_stats(df_latency)

        # Plot full results
        sns.set_context(context='paper', font_scale=1)
        self.plot_full_timecourse(df_timecourse_full)
        self.plot_full_latency(df_latency_full)
        
        # Prepare and plot reduced results
        df_timecourse_reduced = self._prepare_reduced_stats(df_timecourse)
        df_latency_reduced = self._prepare_reduced_stats(df_latency)
        self.plot_reduced_results(df_timecourse_reduced, df_latency_reduced)

        if self.final_plot and Path(self.final_plot).resolve() != Path(self.output_dir).resolve():
            Path(self.final_plot).mkdir(exist_ok=True, parents=True)
            shutil.copyfile(f'{self.output_dir}/joint_timecourse.pdf',
                            f'{self.final_plot}/Figure4.pdf')
            for file in glob(f'{self.output_dir}/supplemental*.pdf'):
                shutil.copyfile(file, f'{self.final_plot}/{Path(file).name}')


def main():
    parser = argparse.ArgumentParser(description='Plot the Back2Back regression results')
    parser.add_argument('--input_dir', '-i', type=str, help='Input file prefix',
                        default='data/interim/Back2BackTS')
    parser.add_argument('--output_dir', '-o', type=str, help='Output file prefix', 
                        default='data/interim/PlotBack2BackTS')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                        help='whether to redo the summary statistics')
    parser.add_argument('--metric', type=str, default='r', choices=['r', 'r2'],
                        help='score in the input files: r (Pearson) or r2 (R^2); sets the y label and layout')
    parser.add_argument('--final_plot', '-p', type=str, default=None,
                        help='optional folder to copy Figure4.pdf and the supplemental PDFs to')
    args = parser.parse_args()
    PlotBack2Back(args).run()

if __name__ == '__main__':
    main()
