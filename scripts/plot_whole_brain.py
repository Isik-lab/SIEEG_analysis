"""Whole-brain figures: voxelwise prediction of the fMRI response from the EEG
(fmri_whole_brain.py, data/interim/fMRIWholeBrain) on the inflated right hemisphere,
lateral (top row) and ventral (bottom row) views, every 50 ms from 50 to 300 ms.

    Figure 3                 fMRI participant 2
    supplemental_whole_brain fMRI participants 1, 3 and 4 (panels A-C)

Each map (Pearson r between predicted and observed test-set responses, averaged over
EEG participants) is sampled onto the surface between fMRIPrep's smoothwm and pial
GIFTIs (linear interpolation) and drawn on the inflated surface with the FreeSurfer
sulcal depth. Only vertices inside the participant's reliability mask (the voxels that
were predicted) are coloured; negative r is shown as 0. One colour scale for all
panels (0 to --vmax, 0.35 as in the original figure; larger r saturates).
Replaces notebooks/plot_whole_brain.ipynb (FreeSurfer mri_vol2surf + plotly).

    python scripts/plot_whole_brain.py      # nilearn conda env
"""
import argparse
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from nilearn.plotting import plot_surf_stat_map
from nilearn.surface import load_surf_data, load_surf_mesh, vol_to_surf

TIMES = [50, 100, 150, 200, 250, 300]   # ms after video onset
T0, STEP = -200, 2.5                    # first sample and sampling interval of the maps (ms)
VIEWS = ['lateral', 'ventral']
MAIN_SUBJECT = '02'
SUPP_SUBJECTS = ['01', '03', '04']
PANEL_DPI = 200     # panel resolution (dots per inch of the 5 in render)
SUPERSAMPLE = 2     # rendered at this multiple of PANEL_DPI, then averaged down
FIG_DPI = 300


def crop(img):
    opaque = img[..., 3] > 0.01
    ys, xs = np.where(opaque.any(axis=1))[0], np.where(opaque.any(axis=0))[0]
    return img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def load_surfaces(raw, sub):
    anat = f'{raw}/anatomy/sub-{sub}/sub-{sub}_hemi-R'
    surfs = dict(pial=load_surf_mesh(f'{anat}_pial.surf.gii'),
                 white=load_surf_mesh(f'{anat}_smoothwm.surf.gii'),
                 inflated=load_surf_mesh(f'{anat}_inflated.surf.gii'),
                 sulc=load_surf_data(f'{raw}/freesurfer/sub-{sub}/surf/rh.sulc'))
    n = {len(surfs[k].coordinates) for k in ['pial', 'white', 'inflated']} | {len(surfs['sulc'])}
    if len(n) != 1:
        raise ValueError(f'sub-{sub}: vertex counts differ across surfaces {n}')
    return surfs


def surface_map(img, surfs, mask_img):
    """r on the surface; NaN outside the reliability mask, negative r set to 0."""
    kw = dict(surf_mesh=surfs['pial'], inner_mesh=surfs['white'], n_samples=10, radius=0.0)
    r = vol_to_surf(img, interpolation='linear', **kw)
    inside = vol_to_surf(mask_img, interpolation='nearest_most_frequent', **kw) > 0.5
    r = np.where(inside, np.clip(r, 0, None), np.nan)
    return np.where(inside & (r == 0), 1e-6, r)   # keep r = 0 visible (above the threshold)


def downsample(img, f):
    """Shrink an RGBA image by an integer factor, averaging f x f blocks with the colour
    weighted by alpha (premultiplied), so edges fade out without dark or light fringes."""
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    img = img[:h, :w].astype(np.float64)
    a = img[..., 3:4]
    blocks = lambda x: x.reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))
    a_mean = blocks(a)
    rgb = blocks(img[..., :3] * a) / np.maximum(a_mean, 1e-12)
    return np.concatenate([np.clip(rgb, 0, 1), a_mean], axis=-1).astype(np.float32)


def render(surf_map, surfs, view, cmap, vmax, dpi=PANEL_DPI, supersample=SUPERSAMPLE):
    """One view on a transparent background. nilearn draws the mesh without anti-aliasing,
    so the panel is rendered at `supersample` times the resolution and averaged down."""
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    plot_surf_stat_map(surfs['inflated'], surf_map, hemi='right', view=view,
                       bg_map=surfs['sulc'], bg_on_data=False,
                       cmap=cmap, vmin=0, vmax=vmax, symmetric_cbar=False,
                       threshold=1e-7, colorbar=False, axes=ax, figure=fig)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi * supersample, transparent=True)
    plt.close(fig)
    buf.seek(0)
    img = plt.imread(buf)
    pad = (-img.shape[0]) % supersample, (-img.shape[1]) % supersample
    img = downsample(np.pad(img, ((0, pad[0]), (0, pad[1]), (0, 0))), supersample)
    img = crop(img)
    if view == 'ventral':
        img = np.rot90(img, 2)   # posterior to the left, as in the lateral view
    return np.ascontiguousarray(img)


def subject_panels(args, sub, cmap):
    surfs = load_surfaces(args.raw, sub)
    rel = nib.load(f'{args.raw}/reliability_mask/sub-{sub}_space-T1w_desc-test-fracridge_stat-r_statmap.nii.gz')
    mask = np.load(f'{args.raw}/reliability_mask/sub-{sub}_space-T1w_desc-test-fracridge_reliability-mask.npy')
    mask_img = nib.Nifti1Image(mask.reshape(rel.shape).astype(np.float32), rel.affine)
    panels = {}
    for t in TIMES:
        index = int(round((t - T0) / STEP))
        img = nib.load(f'{args.in_dir}/sub-{sub}_time-{index:03d}.nii.gz')
        if not np.allclose(img.affine, rel.affine):
            raise ValueError(f'sub-{sub}: map and reliability mask are not on the same grid')
        smap = surface_map(img, surfs, mask_img)
        for view in VIEWS:
            panels[view, t] = render(smap, surfs, view, cmap, args.vmax)
        print(f'sub-{sub} {t} ms: max r on the surface {np.nanmax(smap):.3f}')
    return panels


WIDTH = 16.0        # figure width (in)
MAP_LEFT, MAP_RIGHT = 0.45, 13.9   # extent of the brain panels (in)
ROW_GAP = 0.08      # between the lateral and the ventral row (in)


def panel_size(panels, overlap):
    """Width of one panel and the height of each row (in), from the panels' aspect ratios."""
    n = len(TIMES)
    w = (MAP_RIGHT - MAP_LEFT) / (n - (n - 1) * overlap)
    heights = {v: w * max(panels[v, t].shape[0] / panels[v, t].shape[1] for t in TIMES)
               for v in VIEWS}
    return w, heights


def draw_rows(fig, H, panels, top, overlap):
    """Lateral and ventral rows below `top` (in from the bottom of the figure); each panel
    overlaps the next by `overlap` of its width. Returns the bottom of the block (in)."""
    w, heights = panel_size(panels, overlap)
    y = top
    for view in VIEWS:
        y -= heights[view]
        for i, t in enumerate(TIMES):
            ax = fig.add_axes([(MAP_LEFT + i * w * (1 - overlap)) / WIDTH, y / H,
                               w / WIDTH, heights[view] / H])
            ax.imshow(panels[view, t], interpolation='antialiased', interpolation_stage='rgba')
            ax.set_axis_off()
            ax.set_anchor('SW')
        y -= ROW_GAP
    return y + ROW_GAP


def time_axis(fig, H, w, overlap, y):
    """Arrow at height y (in) with the times under each column and the axis label."""
    fig.add_artist(matplotlib.patches.FancyArrow(
        MAP_LEFT / WIDTH, y / H, (MAP_RIGHT - MAP_LEFT) / WIDTH, 0, width=0.04 / H,
        head_width=0.2 / H, head_length=0.15 / WIDTH, length_includes_head=True,
        color='black', transform=fig.transFigure))
    for i, t in enumerate(TIMES):
        x = MAP_LEFT + i * w * (1 - overlap) + w / 2
        fig.text(x / WIDTH, (y - 0.2) / H, f'{t}', ha='center', va='top', fontsize=14)
    fig.text((MAP_LEFT + MAP_RIGHT) / 2 / WIDTH, (y - 0.6) / H, 'Time (ms)',
             ha='center', va='top', fontsize=17)


def colorbar(fig, H, cmap, vmax, bottom, height):
    cax = fig.add_axes([14.45 / WIDTH, bottom / H, 0.18 / WIDTH, height / H])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=cmap), cax=cax, extend='max',
                      extendfrac=0.05)
    cb.set_ticks(np.round(np.arange(0, vmax + 1e-9, 0.1), 1))
    cb.ax.tick_params(labelsize=12)
    cb.set_label('Prediction ($r$)', fontsize=14, rotation=270, labelpad=18)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png']:   # transparent, so nothing needs to be cut out later
        fig.savefig(f'{out}.{ext}', dpi=FIG_DPI, transparent=True)
    plt.close(fig)
    print(f'wrote {out}.pdf/.png')


def cached_panels(args, sub, cmap):
    """Rendered panels of one participant, from out_dir/panels if they were rendered
    with the same --vmax (rendering takes a few minutes per participant)."""
    cache = Path(args.out_dir) / 'panels' / f'sub-{sub}_vmax-{args.vmax:g}_ss-{SUPERSAMPLE}.npz'
    if cache.exists() and not args.rerender:
        z = np.load(cache)
        return {(v, t): z[f'{v}_{t}'] for v in VIEWS for t in TIMES}
    panels = subject_panels(args, sub, cmap)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f'{v}_{t}': img for (v, t), img in panels.items()})
    return panels


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--in_dir', default='data/interim/fMRIWholeBrain')
    ap.add_argument('--out_dir', default='data/interim/PlotWholeBrain')
    ap.add_argument('--vmax', type=float, default=0.35,
                    help='top of the colour scale; larger r is shown in the top colour')
    ap.add_argument('--overlap', type=float, default=0.2,
                    help='fraction of each panel covered by the next one')
    ap.add_argument('--rerender', action='store_true',
                    help='render the surfaces again instead of using out_dir/panels')
    ap.add_argument('--render_only', metavar='SUB',
                    help='only render (and cache) the panels of this fMRI participant, '
                         'e.g. to render the participants in parallel')
    args = ap.parse_args()
    cmap = sns.color_palette('mako', as_cmap=True)
    if args.render_only:
        cached_panels(args, args.render_only, cmap)
        return
    out_dir = Path(args.out_dir)
    axis_h = 1.3   # room for the time axis (in)

    # Figure 3: one fMRI participant
    panels = cached_panels(args, MAIN_SUBJECT, cmap)
    w, heights = panel_size(panels, args.overlap)
    block = sum(heights.values()) + ROW_GAP
    H = 0.1 + block + 0.25 + axis_h
    fig = plt.figure(figsize=(WIDTH, H))
    bottom = draw_rows(fig, H, panels, top=H - 0.1, overlap=args.overlap)
    time_axis(fig, H, w, args.overlap, y=bottom - 0.3)
    colorbar(fig, H, cmap, args.vmax, bottom + 0.15 * block, 0.7 * block)
    save(fig, out_dir / 'Figure3')

    # supplement: the other three fMRI participants
    all_panels = {sub: cached_panels(args, sub, cmap) for sub in SUPP_SUBJECTS}
    blocks = {}
    for sub, p in all_panels.items():
        _, hs = panel_size(p, args.overlap)
        blocks[sub] = sum(hs.values()) + ROW_GAP
    gap = 0.45
    H = 0.1 + sum(blocks.values()) + gap * (len(SUPP_SUBJECTS) - 1) + 0.25 + axis_h
    fig = plt.figure(figsize=(WIDTH, H))
    top = H - 0.1
    for k, sub in enumerate(SUPP_SUBJECTS):
        bottom = draw_rows(fig, H, all_panels[sub], top=top, overlap=args.overlap)
        fig.text(0.05 / WIDTH, top / H, 'ABC'[k], fontsize=22, va='top', ha='left')
        colorbar(fig, H, cmap, args.vmax, bottom + 0.15 * blocks[sub], 0.7 * blocks[sub])
        top = bottom - gap
    w, _ = panel_size(all_panels[SUPP_SUBJECTS[-1]], args.overlap)
    time_axis(fig, H, w, args.overlap, y=bottom - 0.3)
    save(fig, out_dir / 'supplemental_whole_brain')


if __name__ == '__main__':
    main()
