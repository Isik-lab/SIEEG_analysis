"""Compact overviews of the back-to-back (joint) regression for the HTML report.

ROI time courses (from plot_back2back.py's joint_decoding_timecourse.csv):
  b2b_roi_raster        one panel per ROI, one row per feature, time on x. Only
                        cluster-significant time points are coloured, scaled to
                        that row's own peak (chance-corrected R^2), so every
                        feature x ROI result is visible at once even though EVC
                        low-level features are ~30x larger than the rest. Peak and
                        onset are printed beside each row.
  b2b_roi_selected      paper-style line plots, all 6 ROIs, 4 features from low to
                        high level (AlexNet, motion energy, agent distance,
                        communication), each panel on its own y scale.
Voxelwise maps (voxelwise_regression.py --analysis back2back; plot_voxelwise.py):
  b2b_vox_percent_sig   % of voxels in significant clusters, feature x window, one
                        panel per fMRI participant
  b2b_vox_grid_sub-XX   lateral right-hemisphere maps of one fMRI participant,
                        feature x window, with each feature's colour bar

    python scripts/plot_b2b_overview.py
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from plot_feature_decoding import draw_timecourse, finish_time_axis, y_limits, Y_LABEL, SMOOTH_WINDOW
from src.temporal import smooth
from plot_back2back import FEATURES, FEATURE_TITLES, select_features
from plot_roi_decoding import ROIS, ROI_TITLES

SELECTED = {'alexnet': ('AlexNet-conv2', '#56B4E9'), 'moten': ('motion energy', '#E69F00'),
            'agent_distance': ('agent distance', '#C83E73'), 'communication': ('communication', '#3B1C78')}
WINDOWS = list(range(0, 301, 50))


def onset_and_peak(d):
    t, sig = d.time.to_numpy(), (d.p < 0.05).to_numpy()
    lab, n = ndimage.label(sig)
    onset = t[lab == 1].min() if n else None
    post = d[d.time >= 0]
    i = post.score.idxmax()
    return onset, post.score[i], post.time[i]


def roi_raster(df, out):
    cmap = sns.color_palette('rocket_r', as_cmap=True)
    fig, axes = plt.subplots(len(ROIS), 1, figsize=(8.5, 1.45 * len(ROIS) + 0.6), sharex=True)
    for ax, roi, rtitle in zip(axes, ROIS, ROI_TITLES):
        sub = df[df.roi_name == roi]
        img, labels = [], []
        for f, ftitle in zip(FEATURES, FEATURE_TITLES):
            d = sub[sub.feature == f].sort_values('time')
            t = d.time.to_numpy()
            onset, peak, _ = onset_and_peak(d)
            # colour = display-smoothed score (as in the line plots) / its peak after 0 ms;
            # cells outside significant clusters stay grey
            sm = smooth(d.score.to_numpy(), window_size=SMOOTH_WINDOW)
            sm_peak = sm[t >= 0].max()
            row = np.where(d.p.to_numpy() < 0.05, np.clip(sm / sm_peak, 0, 1) if sm_peak > 0 else 0, np.nan)
            img.append(row)
            labels.append(f'{peak:.3f} | {onset:.0f} ms' if onset is not None else 'n.s.')
        img = np.array(img)
        dt = t[1] - t[0]
        ax.set_facecolor('#f2f2f2')
        ax.imshow(img, aspect='auto', cmap=cmap, norm=Normalize(0, 1), interpolation='nearest',
                  extent=(t[0] - dt / 2, t[-1] + dt / 2, len(FEATURES) - 0.5, -0.5))
        ax.set_yticks(range(len(FEATURES)))
        ax.set_yticklabels(FEATURE_TITLES, fontsize=6.5)
        sec = ax.secondary_yaxis('right')
        sec.set_yticks(range(len(FEATURES)))
        sec.set_yticklabels(labels, fontsize=6)
        sec.tick_params(length=0)
        for x in (0, 500):
            ax.axvline(x, color='grey', linestyle='--', linewidth=0.7)
        ax.set_title(rtitle, fontsize=9, loc='left', pad=2)
        ax.set_xlim(-200, 1000)
        ax.tick_params(axis='y', length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].set_xlabel('Time (ms)', labelpad=1)
    fig.text(0.995, 0.995, 'peak $R^2$ | onset', ha='right', va='top', fontsize=7)
    fig.subplots_adjust(left=0.15, right=0.86, top=0.965, bottom=0.085, hspace=0.35)
    cax = fig.add_axes([0.3, 0.025, 0.4, 0.008])
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, 1), cmap), cax=cax, orientation='horizontal')
    cb.set_label('significant time points: chance-corrected $R^2$ / row peak  (grey: n.s.)', fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out}/b2b_roi_raster.{ext}', dpi=300)
    plt.close(fig)


def roi_selected(df, out):
    sns.set_context('paper')
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 6.6), sharex=True)
    feats = list(SELECTED)
    for ax, roi, rtitle in zip(axes.ravel(), ROIS, ROI_TITLES):
        roi_df = select_features(df[df.roi_name == roi], feats)
        ymin, ymax, rng = y_limits(roi_df, n_sig_rows=len(feats))
        sig_y = ymin + 0.03 * rng
        for f, (_, color) in SELECTED.items():
            draw_timecourse(ax, roi_df[roi_df.feature == f], color, sig_y, sig_y + 0.01 * rng,
                            onset_label=False)  # onsets are listed in the raster
            sig_y += 0.05 * rng
        finish_time_axis(ax, ymin, ymax)
        ax.set_title(rtitle, fontsize=10, loc='left')
    for ax in axes[:, 0]:
        ax.set_ylabel(Y_LABEL)
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.legend([Line2D([0], [0], color=c, lw=2) for _, c in SELECTED.values()],
               [t for t, _ in SELECTED.values()], loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out}/b2b_roi_selected.{ext}', dpi=300)
    plt.close(fig)


def vox_percent(vox_dir, out):
    rows = []
    for f in FEATURES:
        for w in WINDOWS:
            d = pd.read_parquet(f'{vox_dir}/back2back_feature-{f}_win-{w:03d}.parquet',
                                columns=['fmri_subj_id', 'significant'])
            for s, g in d.groupby('fmri_subj_id'):
                rows.append({'feature': f, 'window': w, 'fmri_subj_id': s, 'pct': 100 * g.significant.mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{out}/b2b_vox_percent_sig.csv', index=False)
    subs = sorted(tab.fmri_subj_id.unique())
    fig, axes = plt.subplots(1, len(subs), figsize=(2.3 * len(subs) + 1.4, 3.4), sharey=True)
    vmax = tab.pct.max()
    for ax, s in zip(axes, subs):
        m = tab[tab.fmri_subj_id == s].pivot(index='feature', columns='window', values='pct').loc[FEATURES]
        sns.heatmap(m, ax=ax, cmap='mako_r', vmin=0, vmax=vmax, cbar=ax is axes[-1], annot=True, fmt='.0f',
                    annot_kws={'fontsize': 5.5}, linewidths=0.3, linecolor='white',
                    cbar_kws={'label': '% voxels in significant clusters'})
        ax.set_title(f'fMRI sub-{int(s):02d}', fontsize=9)
        ax.set_xlabel('Window start (ms)', fontsize=7)
        ax.set_xticklabels(WINDOWS, fontsize=6, rotation=0)
        ax.set_ylabel('')
    axes[0].set_yticklabels(FEATURE_TITLES, fontsize=7)
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(f'{out}/b2b_vox_percent_sig.{ext}', dpi=300)
    plt.close(fig)
    return tab


def vox_grid(img_dir, subj, out, windows=WINDOWS[1:], cell_h=230):
    font_path = Path(plt.matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 30)
    label_w, cbar_w, pad = 380, 170, 8
    cells = {}
    for f in FEATURES:
        for w in windows:
            im = Image.open(f'{img_dir}/back2back_feature-{f}/lateral-rh/'
                            f'sub-{subj:02d}_back2back_feature-{f}_timems-{w}.png').convert('RGBA')
            im = im.crop(im.getchannel('A').getbbox())
            cells[f, w] = im.resize((round(im.width * cell_h / im.height), cell_h), Image.LANCZOS)
    cell_w = max(im.width for im in cells.values())
    W = label_w + len(windows) * (cell_w + pad) + cbar_w
    H = 60 + len(FEATURES) * (cell_h + pad)
    canvas = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, w in enumerate(windows):
        x = label_w + j * (cell_w + pad) + cell_w // 2
        draw.text((x, 30), f'{w}–{w + 50} ms', font=font, fill='black', anchor='mm')
    for i, (f, title) in enumerate(zip(FEATURES, FEATURE_TITLES)):
        y = 60 + i * (cell_h + pad)
        draw.text((label_w - 15, y + cell_h // 2), title, font=font, fill='black', anchor='rm')
        for j, w in enumerate(windows):
            im = cells[f, w]
            x = label_w + j * (cell_w + pad) + (cell_w - im.width) // 2
            canvas.paste(im, (x, y), mask=im)
        cb = Image.open(f'{img_dir}/back2back_feature-{f}/sub-{subj:02d}_colorbar.png').convert('RGBA')
        cb = cb.resize((round(cb.width * cell_h / cb.height), cell_h), Image.LANCZOS)
        canvas.paste(cb, (W - cbar_w + 5, y), mask=cb)
    canvas.save(f'{out}/b2b_vox_grid_sub-{subj:02d}.jpg', quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--timecourse_csv', default='data/interim/PlotBack2Back/joint_decoding_timecourse.csv')
    parser.add_argument('--vox_dir', default='data/interim/VoxelwiseRegression')
    parser.add_argument('--vox_img_dir', default='data/interim/PlotVoxelwise')
    parser.add_argument('--grid_subjects', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--out_dir', '-o', default='data/interim/PlotBack2Back/overview')
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.timecourse_csv)
    roi_raster(df, args.out_dir)
    roi_selected(df, args.out_dir)
    vox_percent(args.vox_dir, args.out_dir)
    for s in args.grid_subjects:
        vox_grid(args.vox_img_dir, s, args.out_dir)
    print(f'saved to {args.out_dir}')


if __name__ == '__main__':
    main()
