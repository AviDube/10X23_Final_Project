"""Steps 4.1-4.3: token-copy and exact-repeat rates, real vs generated.

Usage (from iVideoGPT/):
    python diagnostics/measure_repetition.py --split test
    python diagnostics/measure_repetition.py --split dev
Each call (1) tokenizes every clip of the split, (2) generates N=10 action-
conditioned rollouts per clip with the official sampling settings, seed 0
(skipped if diagnostics/results/tokens_<split>.npz exists; pass --regen to redo),
(3) computes rates + 10k-resample clip bootstrap CIs, (4) writes the per-frame plot
and merges the numbers into diagnostics/results/repetition_results.json.
--split test also writes the sanity-check-5 GIFs (2 decoded rollouts).
"""
import argparse
import json
import os
import time

import imageio
import numpy as np
import torch
from tqdm import tqdm

from common import (RESULTS, CONTEXT, PROMPT_LEN, GEN_KWARGS, SEQ_LEN, dyn_grid, load_tokenizer,
                    load_cond_model, make_dataset, set_seed, to_gif_frames, device)

p = argparse.ArgumentParser()
p.add_argument('--split', choices=['test', 'dev'], required=True)
p.add_argument('--n_rollouts', type=int, default=10)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--clips_per_batch', type=int, default=16)
p.add_argument('--n_boot', type=int, default=10000)
p.add_argument('--regen', action='store_true')
args = p.parse_args()
os.makedirs(os.path.join(RESULTS, 'sanity'), exist_ok=True)
tok_path = os.path.join(RESULTS, f'tokens_{args.split}.npz')


# ---------------------------------------------------------------- generation
def generate():
    set_seed(args.seed)
    tok, model = load_tokenizer(), load_cond_model()
    ds = make_dataset(args.split)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.clips_per_batch, shuffle=False, num_workers=8)
    N = args.n_rollouts
    gt_all, gen_all = [], []
    t0 = time.time()
    with torch.no_grad():
        for video, action in tqdm(dl, desc=f'generate {args.split}'):
            video, action = video.to(device), action.to(device)
            tokens, _ = tok.tokenize(video, CONTEXT)
            assert tokens.shape[1] == SEQ_LEN
            gen = model.generate(tokens[:, :PROMPT_LEN].repeat_interleave(N, 0), **GEN_KWARGS,
                                 pad_token_id=50256, action=action.repeat_interleave(N, 0))
            assert gen.shape[1] == SEQ_LEN and (gen[:, :PROMPT_LEN] == tokens[:, :PROMPT_LEN].repeat_interleave(N, 0)).all()
            gt_all.append(tokens.cpu().numpy().astype(np.int32))
            gen_all.append(gen.reshape(len(video), N, SEQ_LEN).cpu().numpy().astype(np.int32))
    gen_seconds = time.time() - t0
    np.savez_compressed(tok_path, gt=np.concatenate(gt_all), gen=np.concatenate(gen_all),
                        filenames=np.array(ds.filenames), seed=args.seed, n_rollouts=N,
                        clips_per_batch=args.clips_per_batch, gen_seconds=gen_seconds)
    print(f'generation took {gen_seconds:.0f}s')

    if args.split == 'test':  # sanity check 5: decode rollout 0 of clips 0 and 1
        d = np.load(tok_path)
        for i in range(2):
            video, _ = ds[i]
            g = torch.from_numpy(d['gen'][i, 0:1]).long().to(device)
            with torch.no_grad():
                rec = tok.detokenize(g, CONTEXT).clamp(0, 1)
            frames = [np.concatenate([a, b], axis=1) for a, b in zip(to_gif_frames(video), to_gif_frames(rec[0]))]
            imageio.mimsave(os.path.join(RESULTS, 'sanity', f'gen_clip{i}_rollout0.gif'), frames, fps=4, loop=0)


if args.regen or not os.path.exists(tok_path):
    generate()

# ---------------------------------------------------------------- analysis
d = np.load(tok_path)
gt, gen = d['gt'], d['gen']                       # [C, 511], [C, N, 511]
C, N = gen.shape[:2]
gt_dyn, gen_dyn = dyn_grid(gt), dyn_grid(gen)     # [C, 15, 16], [C, N, 15, 16]
out_of_range = int(((gen_dyn < 8192) | (gen_dyn >= 16384)).sum())


def rates(dyn):
    """dyn [..., 15, 16] -> per-frame copy rate and exact-repeat flag for f=1..14."""
    eq = dyn[..., 1:, :] == dyn[..., :-1, :]      # [..., 14, 16]
    return eq.mean(-1), eq.all(-1).astype(float)  # [..., 14] each


real_copy_pf, real_rep_pf = rates(gt_dyn)                     # [C, 14]
gen_copy_pf, gen_rep_pf = (x.mean(1) for x in rates(gen_dyn))  # rollouts averaged within clip -> [C, 14]
rng = np.random.default_rng(args.seed)
boot_idx = rng.integers(0, C, size=(args.n_boot, C))


def compare(real_pf, gen_pf):
    real_c, gen_c = real_pf.mean(1), gen_pf.mean(1)  # per-clip rate
    diff = gen_c - real_c
    boot = np.array([diff[i].mean() for i in boot_idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(real_mean=float(real_c.mean()), generated_mean=float(gen_c.mean()),
                difference=float(diff.mean()), ci95=[float(lo), float(hi)],
                ci_excludes_zero=bool(lo > 0 or hi < 0),
                real_per_frame=real_pf.mean(0).tolist(), generated_per_frame=gen_pf.mean(0).tolist(),
                real_per_frame_se=(real_pf.std(0, ddof=1) / np.sqrt(C)).tolist(),
                generated_per_frame_se=(gen_pf.std(0, ddof=1) / np.sqrt(C)).tolist())


copy = compare(real_copy_pf, gen_copy_pf)
rep = compare(real_rep_pf, gen_rep_pf)
verdict = ('Over-copying confirmed' if copy['difference'] > 0 and copy['ci_excludes_zero']
           else 'No over-copying detected')
res = dict(n_clips=int(C), n_rollouts=int(N), generation_seed=int(d['seed']), bootstrap_seed=args.seed,
           n_bootstrap=args.n_boot, clips_per_batch=int(d['clips_per_batch']),
           generation_seconds=float(d['gen_seconds']), frames_compared='f=1..14 vs f-1 (14 per clip)',
           generated_dyn_tokens_out_of_range=out_of_range,
           token_copy_rate=copy, exact_repeat_rate=rep,
           verdict_rule_applied=verdict if args.split == 'test' else f'(dev, informational) {verdict}')
print(json.dumps({k: v for k, v in res.items() if k not in ('token_copy_rate', 'exact_repeat_rate')}, indent=1))
for name, r in (('token-copy', copy), ('exact-repeat', rep)):
    print(f"{name:13s} real {r['real_mean']:.4f}  gen {r['generated_mean']:.4f}  "
          f"diff {r['difference']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")

json_path = os.path.join(RESULTS, 'repetition_results.json')
allres = json.load(open(json_path)) if os.path.exists(json_path) else {}
allres[args.split] = res
json.dump(allres, open(json_path, 'w'), indent=1)

# ---------------------------------------------------------------- plot
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
REAL, GEN = '#2a78d6', '#eb6834'
x = np.arange(1, 15)
fig, ax = plt.subplots(figsize=(7, 4), dpi=150, facecolor=SURF)
ax.set_facecolor(SURF)
for key, color, label in (('real', REAL, 'Real (ground-truth tokens)'),
                          ('generated', GEN, f'Generated (act-cond, N={N})')):
    m, se = np.array(copy[f'{key}_per_frame']), np.array(copy[f'{key}_per_frame_se'])
    ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, lw=2, marker='o', ms=4, label=label)
    ax.annotate(f'{m[-1]:.2f}', (x[-1], m[-1]), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=8, color=INK2)
ax.set_xticks(x)
ax.set_xlabel('Future frame f (compared with f-1)', color=INK2)
ax.set_ylabel('Token-copy rate', color=INK2)
ax.set_title(f'Per-frame token-copy rate, BAIR {args.split} ({C} clips)', color=INK, loc='left', fontsize=11)
ax.grid(axis='y', color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='best')
fig.text(0.01, 0.01, 'Bands: mean ± 1.96 SE across clips', fontsize=7, color=INK2)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, f'per_frame_copy_rate_{args.split}.png'), facecolor=SURF)
print('wrote', json_path)
