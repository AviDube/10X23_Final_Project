"""Qualitative figure: one BAIR test clip, rows = real / released (official act-cond) / ours (baseline_aug 100k),
columns = predicted steps 1, 5, 10, 15 (frame 0 is the given context frame). True actions, saved rollouts
(1 per clip, top-k 100, T 1.0, seed 0); no new generation.
Clip choice (fixed rule, not cherry-picked): among the 25% of test clips with the most motion (mean |frame15 - frame0|),
the clip whose PSNR is closest to the test-set median for BOTH models (sum of |PSNR - median|)."""
import os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
real = np.load(f'{R}/test/cache/frames_uint8.npy').astype(np.uint8)                        # [256,16,64,64,3]
off = np.load(f'{R}/test_aug/videos/official_act_cond_true_uint8.npy').transpose(0, 1, 3, 4, 2)
ours = np.load(f'{R}/test_aug/videos/baseline_aug_100000_true_uint8.npy').transpose(0, 1, 3, 4, 2)
p = np.load(f'{R}/ssim_shuf/per_clip.npz')
po, pu = p['test|official act-cond::psnr_true'], p['test|baseline_aug 100k::psnr_true']
f0_err = max(np.abs(off[:, 0].astype(int) - real[:, 0]).mean(), np.abs(ours[:, 0].astype(int) - real[:, 0]).mean())
motion = np.abs(real[:, 15].astype(int) - real[:, 0]).mean((1, 2, 3))
cand = np.where(motion >= np.quantile(motion, 0.75))[0]
c = cand[np.argmin(np.abs(po[cand] - np.median(po)) + np.abs(pu[cand] - np.median(pu)))]
print(f'clip {c}: PSNR released {po[c]:.2f} (median {np.median(po):.2f}), ours {pu[c]:.2f} (median {np.median(pu):.2f}); '
      f'frame-0 alignment mean abs err {f0_err:.2f}')
steps = [1, 5, 10, 15]
rows = [('Real video', real[c]), ('Released model', off[c]), ('Ours', ours[c])]
fig, ax = plt.subplots(3, 4, figsize=(6.4, 5.0))
for i, (name, v) in enumerate(rows):
    for j, s in enumerate(steps):
        a = ax[i, j]; a.imshow(v[s], interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
        if i == 0: a.set_title(f'step {s}', fontsize=10)
        if j == 0: a.set_ylabel(name, fontsize=10)
fig.tight_layout(h_pad=0.4, w_pad=0.3)
for ext in ('png', 'pdf'):
    fig.savefig(f'{R}/writeup/fig_test_clip_{c}.{ext}', dpi=200, bbox_inches='tight')
print(f'{R}/writeup/fig_test_clip_{c}.png')
