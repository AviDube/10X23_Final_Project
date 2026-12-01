"""Addendum section 4.6: do nearby dynamics codes decode to similar images?

Usage (from iVideoGPT/):  python diagnostics/codebook_similarity.py
200 dev clips (seed 0). Per clip: one random future frame f, one random 4x4 cell.
The ground-truth token there is replaced by (a) its nearest codebook neighbour
(L2, excluding itself), (b) its 10th-nearest, (c) a uniformly random dynamics
code (redrawn if equal to the original). Each sequence is decoded with
tokenizer.detokenize(tokens, 1), and frame f is compared with the decode of the
UNMODIFIED tokens (MSE and LPIPS, pip `lpips` package, VGG net). Other frames
are checked for changes. Writes diagnostics/results/codebook_similarity.json
and codebook_example_{0,1,2}.png.
"""
import importlib.metadata
import json
import os

import lpips
import numpy as np
import torch

from common import RESULTS, CONTEXT, ALL_DYN_POS, load_tokenizer, make_dataset, set_seed, device

SEED, N_CLIPS, N_BOOT = 0, 200, 10000
set_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
tok = load_tokenizer()
E = tok.dynamics_quantize.embedding.weight.detach().float()  # [8192, D]
n_codes = E.shape[0]
assert n_codes == 8192
lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
ds = make_dataset('dev')

rng = np.random.default_rng(SEED)
clip_idx = rng.choice(len(ds), N_CLIPS, replace=False)
frames = rng.integers(0, 15, N_CLIPS)
cells = rng.integers(0, 16, N_CLIPS)
rand_codes = rng.integers(0, n_codes, N_CLIPS)

rows, examples = [], []
with torch.no_grad():
    for i in range(N_CLIPS):
        video, _ = ds[int(clip_idx[i])]
        tokens, _ = tok.tokenize(video.unsqueeze(0).to(device), CONTEXT)
        f, c = int(frames[i]), int(cells[i])
        pos = int(ALL_DYN_POS[f, c])
        orig = int(tokens[0, pos]) - 8192
        assert 0 <= orig < n_codes
        dist = torch.cdist(E[orig:orig + 1], E)[0]
        order = torch.argsort(dist)
        order = order[order != orig]                       # exclude itself by index
        nn1, nn10 = int(order[0]), int(order[9])
        rc = int(rand_codes[i])
        while rc == orig:
            rc = int(rng.integers(0, n_codes))
        swaps = dict(a_nn1=nn1, b_nn10=nn10, c_random=rc)
        batch = tokens.repeat(4, 1)
        for j, code in enumerate(swaps.values(), start=1):
            batch[j, pos] = code + 8192
        dec = tok.detokenize(batch, CONTEXT).clamp(0, 1)   # [4, 16, C, H, W]
        t = CONTEXT + f                                    # decoded frame index of future frame f
        ref = dec[0:1, t]
        other = [k for k in range(dec.shape[1]) if k != t]
        row = dict(clip=str(ds.filenames[int(clip_idx[i])]), frame=f, cell=c, orig_code=orig,
                   n_zero_dist_duplicates=int((dist == 0).sum().item() - 1))
        for j, (name, code) in enumerate(swaps.items(), start=1):
            x = dec[j:j + 1, t]
            row[name] = dict(code=code, codebook_l2=float(dist[code]),
                             mse=float(((x - ref) ** 2).mean()),
                             lpips=float(lp(x * 2 - 1, ref * 2 - 1).item()),
                             other_frames_max_abs_diff=float((dec[j, other] - dec[0, other]).abs().max()))
        rows.append(row)
        if len(examples) < 3:
            examples.append((row, dec[:, t].cpu().numpy()))


def boot_mean_ci(x, idx):
    b = x[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


bidx = np.random.default_rng(SEED).integers(0, N_CLIPS, size=(N_BOOT, N_CLIPS))
res = dict(n_clips=N_CLIPS, seed=SEED, n_bootstrap=N_BOOT, lpips_impl=f'pip lpips {importlib.metadata.version("lpips")} net=vgg (inputs scaled to [-1,1])',
           comparison='frame f of swapped decode vs frame f of unmodified-token decode', metrics={})
for m in ('mse', 'lpips'):
    vals = {k: np.array([r[k][m] for r in rows]) for k in ('a_nn1', 'b_nn10', 'c_random')}
    ratio_boot = vals['a_nn1'][bidx].mean(1) / vals['c_random'][bidx].mean(1)
    rlo, rhi = np.percentile(ratio_boot, [2.5, 97.5])
    res['metrics'][m] = dict(
        **{k: dict(mean=float(v.mean()), ci95=boot_mean_ci(v, bidx)) for k, v in vals.items()},
        ratio_a_over_c=dict(point=float(vals['a_nn1'].mean() / vals['c_random'].mean()), ci95=[float(rlo), float(rhi)],
                            ci_entirely_below_1=bool(rhi < 1)),
        ordering_a_lt_b_lt_c=bool(vals['a_nn1'].mean() < vals['b_nn10'].mean() < vals['c_random'].mean()),
        diff_b_minus_a_ci95=boot_mean_ci(vals['b_nn10'] - vals['a_nn1'], bidx),
        diff_c_minus_b_ci95=boot_mean_ci(vals['c_random'] - vals['b_nn10'], bidx),
    )
other = np.array([[r[k]['other_frames_max_abs_diff'] for k in ('a_nn1', 'b_nn10', 'c_random')] for r in rows])
res['other_frames_unchanged'] = dict(max_abs_pixel_diff=float(other.max()), passed=bool(other.max() < 1e-5))
res['codebook_l2_means'] = {k: float(np.mean([r[k]['codebook_l2'] for r in rows])) for k in ('a_nn1', 'b_nn10', 'c_random')}
res['plan_B'] = 'go' if res['metrics']['lpips']['ratio_a_over_c']['ci_entirely_below_1'] else 'no-go'
res['plan_B_basis'] = 'LPIPS ratio (a)/(c) 95% CI entirely below 1 (MSE ratio reported alongside)'
res['per_clip'] = rows
json.dump(res, open(os.path.join(RESULTS, 'codebook_similarity.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'per_clip'}, indent=1))

# example grids
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

INK, INK2, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
for e, (row, imgs) in enumerate(examples):
    fig, axs = plt.subplots(2, 4, figsize=(8, 4.4), dpi=150, facecolor=SURF)
    titles = ['original', f'(a) NN-1 #{row["a_nn1"]["code"]}', f'(b) NN-10 #{row["b_nn10"]["code"]}',
              f'(c) random #{row["c_random"]["code"]}']
    keys = [None, 'a_nn1', 'b_nn10', 'c_random']
    r, cc = divmod(row['cell'], 4)
    for j in range(4):
        im = imgs[j].transpose(1, 2, 0)
        axs[0, j].imshow(im, interpolation='nearest')
        axs[1, j].imshow(np.abs(im - imgs[0].transpose(1, 2, 0)).mean(-1), cmap='gray_r', vmin=0, vmax=0.5,
                         interpolation='nearest')
        sub = '' if keys[j] is None else f'\nMSE {row[keys[j]]["mse"]:.4f}  LPIPS {row[keys[j]]["lpips"]:.3f}'
        axs[0, j].set_title(titles[j] + sub, fontsize=7, color=INK2)
        for a in axs[:, j]:
            a.add_patch(Rectangle((cc * 16 - .5, r * 16 - .5), 16, 16, fill=False, ec='#eb6834', lw=1))
            a.set_xticks([]); a.set_yticks([])
    axs[1, 0].set_ylabel('|diff| vs original', fontsize=7, color=INK2)
    fig.suptitle(f'Example {e}: frame f={row["frame"]}, cell {row["cell"]} (box), original code #{row["orig_code"]}',
                 fontsize=9, color=INK, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f'codebook_example_{e}.png'), facecolor=SURF)
