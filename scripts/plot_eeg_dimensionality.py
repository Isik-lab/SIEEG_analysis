"""Plot the EEG dimensionality time course (response to reviewers, R1 rec. 11)."""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

df = pd.concat(pd.read_csv(f) for f in glob.glob('data/interim/EEGDimensionality/sub-*_eeg_dimensionality.csv'))
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(6, 3.6))
for col, label, color in [('n_pc_99', '99% variance', '#0f4a96'), ('n_pc_95', '95% variance', '#2370cd'),
                          ('n_pc_90', '90% variance', '#6aabf1')]:
    wide = df.pivot(index='sub', columns='time', values=col)
    m = wide.mean(0)
    boots = np.stack([wide.values[rng.integers(0, len(wide), len(wide))].mean(0) for _ in range(1000)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    ax.fill_between(m.index, lo, hi, color=color, alpha=0.2, lw=0)
    ax.plot(m.index, m.values, color=color, lw=2)
    ax.text(m.index[-1] + 15, m.values[-1], label, color='#333333', va='center', fontsize=9)
ax.axhline(64, color='#999999', lw=1, ls='--')
ax.text(-190, 61, 'all 64 channels', color='#666666', fontsize=9, va='top')
ax.axvline(0, color='#cccccc', lw=1)
ax.set_xlim(-200, 1000)
ax.set_ylim(0, 66)
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Principal components')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', color='#eeeeee', lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.subplots_adjust(right=0.8)
for ext in ('png', 'pdf'):
    fig.savefig(f'data/interim/EEGDimensionality/eeg_dimensionality.{ext}', dpi=300)
