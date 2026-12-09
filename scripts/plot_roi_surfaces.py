"""Supplementary figure: the analysed ROIs on each fMRI participant's own cortex.

Adapted from mcmahon_2023_curbio/source/preprocessing/visualize_rois.py (itself from
video_sentence_analysis): same palette and legend style.

The voxels drawn are exactly those averaged in the ROI analyses: the voxels of
ReorganizefMRI/metadata.csv with roi_name in ROIS, i.e. each localizer ROI mask
intersected with the participant's test-set reliability mask (reorganize_fmri.py).
Voxels are placed in T1w space with the affine of the reliability map, sampled onto the
surface between fMRIPrep's smoothwm and pial GIFTIs (nearest_most_frequent), and drawn
on the inflated surface with the FreeSurfer sulcal depth.

Layout: 2 x 2 participants; within each, rows = lateral / ventral, columns = left / right
hemisphere (no view or hemisphere labels); the right ventral view is rotated 180 degrees to mirror the left.
One colour legend for the whole figure.

Run in the ``nilearn`` conda env.
"""
import argparse
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch
from nilearn.plotting import plot_surf_roi
from nilearn.surface import load_surf_data, load_surf_mesh, vol_to_surf

ROIS = ['EVC', 'MT', 'EBA', 'LOC', 'pSTS', 'aSTS']
ROI_LABELS = {'pSTS': 'pSTS-SI', 'aSTS': 'aSTS-SI'}
# palette of mcmahon_2023_curbio visualize_rois.py
ROI_COLORS = {'EVC': '#911EB4', 'MT': '#FFE119', 'EBA': '#3CB44B', 'LOC': '#4363D8',
              'pSTS': '#F58231', 'aSTS': '#BFEF45'}
HEMIS = ['left', 'right']
VIEWS = ['lateral', 'ventral']
SUBJECTS = ['01', '02', '03', '04']


def crop(img):
    opaque = img[..., 3] > 0.01
    ys, xs = np.where(opaque.any(axis=1))[0], np.where(opaque.any(axis=0))[0]
    return img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def load_surfaces(raw, sub):
    surfs = {}
    for hemi in HEMIS:
        h = hemi[0].upper()
        anat = f'{raw}/anatomy/sub-{sub}/sub-{sub}_hemi-{h}'
        pial = load_surf_mesh(f'{anat}_pial.surf.gii')
        white = load_surf_mesh(f'{anat}_smoothwm.surf.gii')
        inflated = load_surf_mesh(f'{anat}_inflated.surf.gii')
        sulc = load_surf_data(f'{raw}/freesurfer/sub-{sub}/surf/{h.lower()}h.sulc')
        n = {len(pial.coordinates), len(white.coordinates), len(inflated.coordinates), len(sulc)}
        if len(n) != 1:
            raise ValueError(f'sub-{sub} {hemi}: vertex counts differ across surfaces {n}')
        surfs[hemi] = dict(pial=pial, white=white, inflated=inflated, sulc=sulc)
    return surfs


def label_volume(raw, meta, sub):
    ref = nib.load(f'{raw}/reliability_mask/sub-{sub}_space-T1w_desc-test-fracridge_stat-r_statmap.nii.gz')
    label = np.zeros(ref.shape[:3], dtype=np.float32)
    m = meta[meta.subj_id == sub]
    for idx, roi in enumerate(ROIS, start=1):
        v = m[m.roi_name == roi]
        label[v.i_index.values, v.j_index.values, v.k_index.values] = idx
    counts = {roi: int((m.roi_name == roi).sum()) for roi in ROIS}
    return nib.Nifti1Image(label, ref.affine), counts


def render_panel(surf_map, surfs, hemi, view, cmap, alpha):
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    plot_surf_roi(surf_mesh=surfs[hemi]['inflated'], roi_map=surf_map[hemi], hemi=hemi, view=view,
                  bg_map=surfs[hemi]['sulc'], bg_on_data=True, darkness=None, alpha=alpha,
                  cmap=cmap, vmin=1, vmax=len(ROIS), threshold=0.5, colorbar=False,
                  axes=ax, figure=fig)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return crop(plt.imread(buf))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--metadata', default='data/interim/ReorganizefMRI/metadata.csv')
    ap.add_argument('--out', default='data/interim/PlotROISurfaces/supplemental_roi_surfaces')
    ap.add_argument('--n_samples', type=int, default=10)
    ap.add_argument('--alpha', type=float, default=1.0)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata, dtype={'subj_id': str})
    cmap = ListedColormap([ROI_COLORS[r] for r in ROIS])
    panels = {}
    for sub in SUBJECTS:
        surfs = load_surfaces(args.raw, sub)
        img, counts = label_volume(args.raw, meta, sub)
        surf_map = {h: vol_to_surf(img, surfs[h]['pial'], inner_mesh=surfs[h]['white'],
                                   interpolation='nearest_most_frequent',
                                   n_samples=args.n_samples, radius=0.0) for h in HEMIS}
        vcount = {r: int(sum((np.round(surf_map[h]) == i).sum() for h in HEMIS))
                  for i, r in enumerate(ROIS, start=1)}
        print(f'sub-{sub} voxels:   ' + '  '.join(f'{r}={counts[r]}' for r in ROIS))
        print(f'sub-{sub} vertices: ' + '  '.join(f'{r}={vcount[r]}' for r in ROIS))
        for h in HEMIS:
            for v in VIEWS:
                panels[sub, h, v] = render_panel(surf_map, surfs, h, v, cmap, args.alpha)

    fig = plt.figure(figsize=(12, 9.5))
    outer = GridSpec(2, 2, figure=fig, wspace=0.08, hspace=0.18,
                     left=0.04, right=0.99, top=0.95, bottom=0.08)
    for s, sub in enumerate(SUBJECTS):
        inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[s // 2, s % 2],
                                        wspace=0.02, hspace=0.02)
        for r, view in enumerate(VIEWS):
            for c, hemi in enumerate(HEMIS):
                ax = fig.add_subplot(inner[r, c])
                img = panels[sub, hemi, view]
                if (hemi, view) == ('right', 'ventral'):
                    img = np.rot90(img, 2)   # flip the right ventral view to mirror the left
                ax.imshow(img)
                ax.set_axis_off()
                if r == 0 and c == 0:
                    ax.text(0.0, 1.06, f'fMRI participant {int(sub)}', transform=ax.transAxes,
                            fontsize=13, fontweight='bold', va='bottom', ha='left')
    handles = [Patch(facecolor=ROI_COLORS[r], edgecolor='none', label=ROI_LABELS.get(r, r))
               for r in ROIS]
    fig.legend(handles=handles, loc='lower center', ncol=len(ROIS), frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, 0.0))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
    print(f'wrote {out}.png/.pdf')


if __name__ == '__main__':
    main()
