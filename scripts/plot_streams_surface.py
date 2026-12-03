"""Visual-stream labels of the reliable voxels (metadata.stream_name, the voxels
the stream decoding averages over) on each fMRI participant's inflated surface.

Labels are put back into the participant's T1w volume and sampled to the
surface with nearest_most_frequent (plot_voxelwise.project, which adds the
FreeSurfer c_ras offset). Colours match plot_roi_decoding.py --streams.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from nilearn.plotting import plot_surf_roi

from plot_roi_decoding import STREAMS, STREAM_TITLES, STREAM_COLORS
from plot_voxelwise import project, HEMI_FS
from src.loading import fmri_reference, fmri_fs_dir


def main():
    parser = argparse.ArgumentParser(description='Plot the visual streams on each participant surface')
    parser.add_argument('--fmri_dir', type=str, default='data/interim/ReorganizefMRI_glmsingle')
    parser.add_argument('--raw_dir', type=str, default='data/raw')
    parser.add_argument('--out_dir', type=str, default='data/interim/PlotStreams')
    parser.add_argument('--views', type=str, nargs='+', default=['lateral', 'ventral', 'medial'])
    parser.add_argument('--hemis', type=str, nargs='+', default=['left', 'right'])
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(f'{args.fmri_dir}/metadata.csv')
    code = {s: i + 1 for i, s in enumerate(STREAMS)}
    cmap = ListedColormap(STREAM_COLORS)
    fs_dir = fmri_fs_dir(args.fmri_dir, args.raw_dir)
    subs = sorted(meta.subj_id.unique())
    cols = [(h, v) for h in args.hemis for v in args.views]

    fig, axes = plt.subplots(len(subs), len(cols), figsize=(2.6 * len(cols), 2.3 * len(subs)),
                             subplot_kw={'projection': '3d'})
    for r, s in enumerate(subs):
        subj = str(s).zfill(2)
        ref = fmri_reference(args.fmri_dir, subj, args.raw_dir)
        m = meta[(meta.subj_id == s) & meta.stream_name.isin(STREAMS)]
        vol = np.zeros(ref.shape, dtype=np.float32)
        vol[m.i_index, m.j_index, m.k_index] = m.stream_name.map(code).to_numpy()
        img = nib.Nifti1Image(vol, ref.affine)
        nib.save(img, f'{args.out_dir}/sub-{subj}_streams.nii.gz')
        for hemi in args.hemis:
            labels = np.rint(project(img, fs_dir, subj, hemi,
                                     interpolation='nearest_most_frequent')).astype(int)
            infl = nib.freesurfer.read_geometry(f'{fs_dir}/sub-{subj}/surf/{HEMI_FS[hemi]}.inflated')
            sulc = nib.freesurfer.read_morph_data(f'{fs_dir}/sub-{subj}/surf/{HEMI_FS[hemi]}.sulc')
            for view in args.views:
                ax = axes[r, cols.index((hemi, view))]
                plot_surf_roi(infl, roi_map=labels, hemi=hemi, view=view, bg_map=sulc,
                              cmap=cmap, vmin=1, vmax=len(STREAMS), threshold=0.5, colorbar=False,
                              darkness=None, axes=ax, figure=fig)
                ax.set_rasterized(True)
                if r == 0:
                    ax.set_title(f'{HEMI_FS[hemi]} {view}', fontsize=9)
        axes[r, 0].text2D(-0.08, 0.5, f'sub-{subj}', transform=axes[r, 0].transAxes,
                          rotation=90, va='center', ha='right', fontsize=10)
        print(f'sub-{subj}: ' + ', '.join(f'{k} {v}' for k, v in m.stream_name.value_counts().items()),
              flush=True)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(STREAM_COLORS, STREAM_TITLES)],
               loc='lower center', ncol=len(STREAMS), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.07, wspace=0, hspace=0)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{args.out_dir}/streams_surface.{ext}', dpi=200)
    print('finished')


if __name__ == '__main__':
    main()
