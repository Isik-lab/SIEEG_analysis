"""Effective dimensionality of the EEG -> fMRI ROI regression weights (response to reviewers,
R1 rec. 11). For each EEG participant and time point, the ridge weight vectors (64 channels)
for the six paper ROIs x 4 fMRI participants (24 vectors, from scripts/roi_betas.py) are
scaled to unit length and the participation ratio (sum(lambda)^2 / sum(lambda^2); Del Giudice,
2021) of the uncentered 24 x 64 matrix is computed. Maximum = 24.
Output: data/interim/EEGDimensionality/beta_dimensionality.csv and beta_dimensionality.{png,pdf}
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROIS = ['EVC', 'MT', 'EBA', 'LOC', 'pSTS', 'aSTS']
out = Path('data/interim/EEGDimensionality'); out.mkdir(exist_ok=True, parents=True)


def ed(B):
    lam = np.linalg.svd(B, compute_uv=False) ** 2
    return lam.sum() ** 2 / (lam ** 2).sum()


rows = []
for f in sorted(glob.glob('data/interim/ROIBetas/sub-*_roi_betas.parquet')):
    sub = Path(f).name.split('_')[0]
    d = pd.read_parquet(f, columns=['time', 'channel', 'fmri_subj_id', 'roi_name', 'beta'])
    d = d[d.roi_name.isin(ROIS)]
    for t, dt in d.groupby('time'):
        B = dt.pivot_table(index=['fmri_subj_id', 'roi_name'], columns='channel', values='beta').to_numpy()
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        rows.append({'sub': sub, 'time': t, 'ed': ed(B), 'n_vectors': B.shape[0], 'n_channels': B.shape[1]})
df = pd.DataFrame(rows)
df.to_csv(out / 'beta_dimensionality.csv', index=False)

wide = df.pivot(index='sub', columns='time', values='ed')
m = wide.mean(0)
rng = np.random.default_rng(0)
boots = np.stack([wide.values[rng.integers(0, len(wide), len(wide))].mean(0) for _ in range(1000)])
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
nmax = int(df.n_vectors.max())
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.fill_between(m.index, lo, hi, color='#2370cd', alpha=0.2, lw=0)
ax.plot(m.index, m.values, color='#2370cd', lw=2)
ax.axhline(nmax, color='#999999', lw=1, ls='--')
ax.text(-190, nmax - 0.5, f'maximum ({nmax} weight vectors)', color='#666666', fontsize=9, va='top')
ax.axvline(0, color='#cccccc', lw=1)
ax.set_xlim(-200, 1000); ax.set_ylim(0, nmax + 1)
ax.set_xlabel('Time (ms)'); ax.set_ylabel('Effective dimensionality')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out / f'beta_dimensionality.{ext}', dpi=300)
print(df.n_vectors.unique(), df.n_channels.unique(), df['sub'].nunique())
for a, b in [(-200, 0), (0, 500), (100, 300), (500, 1000)]:
    s = df[(df.time >= a) & (df.time < b)].groupby('sub').ed.mean()
    print(f'{a}-{b} ms: mean {s.mean():.2f}, range over subs {s.min():.2f}-{s.max():.2f}')
