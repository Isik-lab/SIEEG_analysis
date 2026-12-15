"""Two-sided test of the r-weighted effective dimensionality of the voxelwise EEG -> fMRI
weights (computed per fMRI participant, then averaged over fMRI participants within each EEG
participant) against each EEG participant's baseline (-200 to 0 ms mean), from 0 ms onward:
sign-flip permutation test across EEG participants (10,000 permutations), cluster-corrected
over time with the maximum absolute cluster mass (cluster-forming |t| > t_crit(0.05, two-sided)).
Response to reviewers, R1 rec. 11. Outputs voxel_beta_dimensionality_stats.csv and the plot (.pdf, .png).
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from src.stats import bootstrap_participants_ci
from src.temporal import smooth

# centered moving average for plotting only, and bootstrap resamples over EEG
# participants, as in plot_reliability.py / plot_roi_decoding.py
SMOOTH_WINDOW = 11
N_BOOT = 10000

out = 'data/interim/EEGDimensionality'
df = pd.concat(pd.read_csv(f) for f in glob.glob(f'{out}/sub-*_voxel_beta_dimensionality.csv'))
assert 'fmri_subj_id' in df, 'rerun voxel_beta_dimensionality.py (per-fMRI-participant ED)'
wide = df.groupby(['sub', 'time']).ed_r_weighted.mean().unstack('time')
times = wide.columns.to_numpy()
base = wide.loc[:, times < 0].mean(1)
post = times >= 0
D = wide.loc[:, post].to_numpy() - base.to_numpy()[:, None]      # (sub, time)
n = D.shape[0]
tcrit = stats.t.ppf(0.975, n - 1)


def tvals(X):
    return X.mean(0) / (X.std(0, ddof=1) / np.sqrt(n))


def clusters(t):
    out, cur = [], []
    for i, v in enumerate(t):
        s = np.sign(v) if abs(v) > tcrit else 0
        if cur and (s == 0 or s != np.sign(t[cur[0]])):
            out.append(cur); cur = []
        if s != 0:
            cur.append(i)
    if cur:
        out.append(cur)
    return [(c, t[c].sum()) for c in out]


t_obs = tvals(D)
obs = clusters(t_obs)
rng = np.random.default_rng(0)
null = np.zeros(10000)
for k in range(10000):
    flips = rng.choice([-1, 1], size=(n, 1))
    cl = clusters(tvals(D * flips))
    null[k] = max((abs(m) for _, m in cl), default=0)
sig = np.zeros(post.sum(), bool)
rows = []
for c, m in obs:
    p = (np.sum(null >= abs(m)) + 1) / (len(null) + 1)
    rows.append({'start': times[post][c[0]], 'end': times[post][c[-1]], 'mass': m, 'p': p,
                 'direction': 'below baseline' if m < 0 else 'above baseline'})
    if p < 0.05:
        sig[c] = True
res = pd.DataFrame(rows).sort_values('p')
res.to_csv(f'{out}/voxel_beta_dimensionality_stats.csv', index=False)
print(f'baseline ED mean {base.mean():.2f} (range {base.min():.2f}-{base.max():.2f}); tcrit {tcrit:.2f}')
print(res.round(4).to_string(index=False))

# plot in the style of plot_reliability.py: black mean with 95% bootstrap CI over EEG
# participants, both smoothed for display only (statistics are on the unsmoothed data)
sns.set_context(context='paper')
_, ax = plt.subplots(figsize=(5, 3), dpi=600)
low_ci, high_ci = bootstrap_participants_ci(wide.to_numpy(), n_boot=N_BOOT)
ax.fill_between(x=times, y1=smooth(low_ci, window_size=SMOOTH_WINDOW),
                y2=smooth(high_ci, window_size=SMOOTH_WINDOW),
                edgecolor=None, color='black', alpha=0.1, zorder=0)
ax.plot(times, smooth(wide.mean(0).to_numpy(), window_size=SMOOTH_WINDOW),
        color='black', zorder=2, linewidth=1.5)

ymin, ymax = 0, 66
label, n_cl = ndimage.label(sig)
for icluster in range(1, n_cl + 1):
    time_cluster = times[post][label == icluster]
    ax.text(x=time_cluster.min(), y=ymin + (ymax - ymin) * 0.07,
            s=f'{time_cluster.min():.0f} ms', fontsize=6)
    ax.hlines(y=ymin + (ymax - ymin) * 0.05, xmin=time_cluster.min(),
              xmax=time_cluster.max(), color='black', zorder=0, linewidth=1.5)

ax.set_xlim([-200, 1000])
ax.vlines(x=[0, 500], ymin=ymin, ymax=ymax, linestyles='dashed', colors='grey',
          linewidth=1, zorder=0)
ax.hlines(y=base.mean(), xmin=-200, xmax=1000, colors='grey', linewidth=1, zorder=0)
ax.text(x=990, y=base.mean() + 0.8, s=f'Baseline ({base.mean():.0f})', fontsize=6,
        ha='right', va='bottom', color='grey')
ax.hlines(y=64, xmin=-200, xmax=1000, linestyles='dotted', colors='grey',
          linewidth=1, zorder=0)
ax.text(x=990, y=63, s='Maximum (64 channels)', fontsize=6, va='top', ha='right', color='grey')
ax.set_ylabel('Effective dimensionality')
ax.set_xlabel('Time (ms)')
ax.tick_params(axis='x', labelsize=8)
ax.spines[['right', 'top']].set_visible(False)
ax.set_ylim([ymin, ymax])

plt.tight_layout()
plt.savefig(f'{out}/voxel_beta_dimensionality_stats.pdf')
plt.savefig(f'{out}/voxel_beta_dimensionality_stats.png', dpi=300)
