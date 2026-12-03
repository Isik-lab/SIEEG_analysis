"""Plot the voxelwise results (voxelwise_regression.py) on each fMRI participant's
own inflated cortical surface, with an outline around the significant clusters.

Projection (replaces FreeSurfer mri_vol2surf --regheader --projfrac 1): nilearn
vol_to_surf samples the volume along each vertex's line from the white to the
pial surface and averages the samples. FreeSurfer surfaces are stored in
surface (tkr) RAS, so the c_ras offset from the surface header is added to put
the vertices in the scanner RAS of the T1w-space volumes.

The significance outline is the cluster-corrected mask, sampled with
'nearest_most_frequent' (for a binary map) and drawn with plot_surf_contours.

Output: <out_dir>/<name>/<view>-<hemi>/sub-0X_<name>_timems-<start>.png (the
naming plot_baguette.py reads), and a colour bar per fMRI participant.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import seaborn as sns
from matplotlib.colors import Normalize
from nilearn.plotting import plot_surf_contours, plot_surf_stat_map
from nilearn.surface import vol_to_surf

HEMI_FS = {'left': 'lh', 'right': 'rh'}


def load_mesh(fs_dir, subj, hemi, surf):
    coords, faces, meta = nib.freesurfer.read_geometry(
        f'{fs_dir}/sub-{subj}/surf/{HEMI_FS[hemi]}.{surf}', read_metadata=True)
    return coords + meta['cras'], faces


def project(img, fs_dir, subj, hemi, n_samples=20, interpolation='linear'):
    pial = load_mesh(fs_dir, subj, hemi, 'pial')
    white = load_mesh(fs_dir, subj, hemi, 'white')
    return vol_to_surf(img, pial, inner_mesh=white, n_samples=n_samples,
                       interpolation=interpolation)


def plot_one(stat, sig, fs_dir, subj, hemi, view, vmax, cmap, out_file, contour_color):
    infl = nib.freesurfer.read_geometry(f'{fs_dir}/sub-{subj}/surf/{HEMI_FS[hemi]}.inflated')
    sulc = nib.freesurfer.read_morph_data(f'{fs_dir}/sub-{subj}/surf/{HEMI_FS[hemi]}.sulc')
    # only above-chance scores are coloured; the rest shows the sulcal pattern
    stat = np.where(stat > 0, stat, 0)
    fig = plot_surf_stat_map(infl, stat_map=stat, bg_map=sulc, hemi=hemi, view=view,
                             bg_on_data=False, cmap=cmap, vmin=0, vmax=vmax, threshold=1e-6,
                             colorbar=False, darkness=None)
    if sig is not None and sig.any():
        try:
            plot_surf_contours(infl, roi_map=sig, hemi=hemi, levels=[1], colors=[contour_color],
                               axes=fig.axes[0], figure=fig)
        except ValueError as err:   # too few vertices to outline
            print(f'  no contour ({int(sig.sum())} significant vertices): {err}')
    fig.savefig(out_file, dpi=300, transparent=True, bbox_inches='tight')
    plt.close(fig)


def save_colorbar(out_file, vmax, cmap, label):
    fig, ax = plt.subplots(figsize=(0.25, 2))
    fig.colorbar(plt.cm.ScalarMappable(Normalize(0, vmax), cmap), cax=ax, label=label)
    fig.savefig(out_file, dpi=300, transparent=True, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot voxelwise results on the cortical surface')
    parser.add_argument('--name', type=str, default='decoding',
                        help="'decoding' or 'back2back_feature-<f>'")
    parser.add_argument('--in_dir', type=str, default='data/interim/VoxelwiseRegression')
    parser.add_argument('--out_dir', type=str, default='data/interim/PlotVoxelwise')
    parser.add_argument('--fs_dir', type=str, default='data/interim/ReorganizefMRI_glmsingle/freesurfer',
                        help='FreeSurfer subjects dir matching the fMRI grid (data/raw/freesurfer for the old fracridge tables)')
    parser.add_argument('--fmri_subs', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--windows', type=int, nargs='+', default=list(range(0, 301, 50)))
    parser.add_argument('--hemis', type=str, nargs='+', default=['right'])
    parser.add_argument('--views', type=str, nargs='+', default=['lateral', 'ventral', 'medial'])
    parser.add_argument('--vmax', type=float, default=None,
                        help='colour scale maximum; default: 99th percentile of the positive '
                             'scores over windows, per fMRI participant')
    parser.add_argument('--contour_color', type=str, default='white')
    args = parser.parse_args()

    cmap = sns.color_palette('mako', as_cmap=True)
    for s in args.fmri_subs:
        subj = str(s).zfill(2)
        files = {w: f'{args.in_dir}/{args.name}_win-{str(w).zfill(3)}_sub-{subj}' for w in args.windows}
        files = {w: f for w, f in files.items() if Path(f'{f}_stat-score.nii.gz').exists()}
        if not files:
            print(f'sub-{subj}: no results')
            continue
        imgs = {w: nib.load(f'{f}_stat-score.nii.gz') for w, f in files.items()}
        vmax = args.vmax
        if vmax is None:
            vals = np.concatenate([i.get_fdata()[i.get_fdata() > 0] for i in imgs.values()])
            vmax = float(np.percentile(vals, 99)) if len(vals) else 1.0
        out = Path(f'{args.out_dir}/{args.name}')
        out.mkdir(parents=True, exist_ok=True)
        save_colorbar(out / f'sub-{subj}_colorbar.png', vmax, cmap, r'Chance-corrected $R^2$')
        for w, f in files.items():
            sig_img = nib.load(f'{f}_stat-sig.nii.gz')
            for hemi in args.hemis:
                stat = project(imgs[w], args.fs_dir, subj, hemi)
                sig = project(sig_img, args.fs_dir, subj, hemi,
                              interpolation='nearest_most_frequent').astype(np.int32)
                for view in args.views:
                    d = out / f'{view}-{HEMI_FS[hemi]}'
                    d.mkdir(exist_ok=True)
                    plot_one(stat, sig, args.fs_dir, subj, hemi, view, vmax, cmap,
                             d / f'sub-{subj}_{args.name}_timems-{w}.png', args.contour_color)
            print(f'sub-{subj} {w} ms done', flush=True)


if __name__ == '__main__':
    main()
