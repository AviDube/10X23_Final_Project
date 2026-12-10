"""Q4 figure: action-gain maps by spatial cell (4x4) and by decoding index, raster vs reversed order."""
import json, os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'rev')
m = json.load(open(os.path.join(R, 'rev_results_100000.json')))['maps']
keys = [('official (raster)', 'Official pair, raster order'), ('reversed pair', 'Reversed pair (ours, 100k)')]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1.6], wspace=0.55))
vmax = 0.9
for a, (k, t) in zip(ax[:2], keys):
    c = np.array(m[k]['by_cell']).reshape(4, 4)
    im = a.imshow(c, cmap='Blues', vmin=0, vmax=vmax)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f'{c[i, j]:.2f}', ha='center', va='center', fontsize=9, color='white' if c[i, j] > 0.5 else '#222')
    a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
ax[0].set_xlabel('first decoded: top-left', fontsize=8); ax[1].set_xlabel('first decoded: bottom-right', fontsize=8)
fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04, label='mean g (nats)')
for (k, t), col in zip(keys, ('#2a6fdb', '#d9822b')):
    ax[2].plot(range(16), m[k]['by_decode_index'], marker='o', ms=4, lw=2, color=col, label=t)
ax[2].set_xlabel('decoding index within frame'); ax[2].set_ylabel('mean g (nats)'); ax[2].set_ylim(bottom=0); ax[2].set_xticks(range(0, 16, 3))
ax[2].grid(alpha=0.25); ax[2].legend(fontsize=8, frameon=False); ax[2].set_title('Gain by decoding order', fontsize=10)
fig.suptitle('Action gain g = L_free - L_cond, BAIR dev (2,163 clips)', fontsize=11)
fig.savefig(os.path.join(R, 'rev_heatmaps.png'), dpi=150, bbox_inches='tight')
