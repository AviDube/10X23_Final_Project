"""Pilot section 4: dev-split evaluation of one model (never the test set).

Usage (from anywhere):
    python pilot/eval_pilot.py --name step0                                   # pretrained init, zero action layer
    python pilot/eval_pilot.py --name baseline_10000 --ckpt pilot/runs/baseline/ckpt_10000 [--no_gen]
Writes pilot/results/eval/<name>.npz (per-clip arrays) and <name>.json (means), plus 3 GIFs
pilot/results/gifs/<name>_clip{k}.gif (left: real, middle: true actions, right: shuffled actions).

Clips: 1,000 dev clips = sorted(default_rng(0).choice(2163, 1000, replace=False)) of pilot/cache/dev_*
(start offset 0, the diagnostic's windows). Top-20% tokens: per clip, the 48 of 240 dynamics tokens with
the largest diagnostic dev g (diagnostics/results/action_gain_tokens.npz). Teacher-forced CE in fp32.
Shuffled actions: a fixed derangement of the 1,000 clips (default_rng(0), redrawn until no fixed point).
Generation: first 200 clips of the subset, 1 rollout, top-k 100, T 1.0, seed 0 (reset before the true- and
the shuffled-action pass), compared with the real frames 1..15; PSNR from the clip's mean squared error,
LPIPS = pip lpips (VGG) averaged over frames.
"""
import argparse
import json
import os
import sys

import imageio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'diagnostics'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, ALL_DYN_POS, PROMPT_LEN, GEN_KWARGS, load_tokenizer, set_seed, to_gif_frames, device  # noqa: E402
from train_pilot import build_model  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

PILOT = os.path.join(REPO, 'pilot')
CACHE = os.path.join(PILOT, 'cache')
OUT = os.path.join(PILOT, 'results', 'eval')
GIFS = os.path.join(PILOT, 'results', 'gifs')
TGT = torch.from_numpy(ALL_DYN_POS.ravel() - 1).to(device)
N_EVAL, N_GEN, TOPK = 1000, 200, 48
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def eval_setup():
    files = [l.strip() for l in open(os.path.join(CACHE, 'dev_files.txt')) if l.strip()]
    sub = np.sort(np.random.default_rng(0).choice(len(files), N_EVAL, replace=False))
    rng = np.random.default_rng(0)
    while True:
        perm = rng.permutation(N_EVAL)
        if not (perm == np.arange(N_EVAL)).any():
            break
    diag = np.load(os.path.join(REPO, 'diagnostics', 'results', 'action_gain_tokens.npz'))
    assert [str(f) for f in diag['filenames']] == files, 'dev order mismatch with diagnostic arrays'
    g = diag['g'].reshape(len(files), 240)[sub]
    top = np.zeros_like(g, dtype=bool)
    np.put_along_axis(top, np.argsort(-g, axis=1)[:, :TOPK], True, axis=1)
    return files, sub, perm, top


@torch.no_grad()
def dyn_ce(model, tokens, actions, bs=50):
    res = []
    for i in range(0, len(tokens), bs):
        out = model(input_ids=tokens[i:i + bs], action=actions[i:i + bs])
        lg = out.logits[:, TGT].float()
        res.append(F.cross_entropy(lg.transpose(1, 2), tokens[i:i + bs, TGT + 1], reduction='none').cpu())
    return torch.cat(res).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--no_gen', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(GIFS, exist_ok=True)
    files, sub, perm, top = eval_setup()

    model = build_model()
    if args.ckpt:
        model.load_state_dict(load_file(os.path.join(args.ckpt, 'model.safetensors')), strict=True)
    model.eval()
    tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(device)
    act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(device)
    L_free = np.load(os.path.join(CACHE, 'dev_L_free.npy'))[sub]
    ce_true = dyn_ce(model, tok, act)
    ce_shuf = dyn_ce(model, tok, act[perm])
    rest = ~top

    def m(x, mask):
        return (x * mask).sum(1) / mask.sum(1)

    full = np.ones_like(top)
    per_clip = dict(
        loss_top20=m(ce_true, top), loss_rest=m(ce_true, rest), loss_all=m(ce_true, full),
        gain_all=m(L_free - ce_true, full), gain_top20=m(L_free - ce_true, top),
        shuf_gap_all=m(ce_shuf - ce_true, full), shuf_gap_top20=m(ce_shuf - ce_true, top))
    res = {k: float(v.mean()) for k, v in per_clip.items()}

    if not args.no_gen:
        tokenizer = load_tokenizer()
        gsub = sub[:N_GEN]
        real = torch.stack([torch.from_numpy(np.load(files[i])['aux1_image'][:16]).float().permute(0, 3, 1, 2) / 255
                            for i in gsub]).to(device)                                   # [200, 16, 3, 64, 64]
        import lpips
        lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
        vids = {}
        for mode, a in (('true', act[:N_GEN]), ('shuf', act[perm][:N_GEN])):
            set_seed(0)
            outs = []
            with torch.no_grad():
                for i in range(0, N_GEN, 100):
                    gen = model.generate(tok[i:i + 100, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=a[i:i + 100])
                    outs.append(torch.cat([tokenizer.detokenize(gen[j:j + 20], 1).clamp(0, 1)
                                           for j in range(0, len(gen), 20)]))
            v = torch.cat(outs)
            vids[mode] = v
            mse = ((v[:, 1:] - real[:, 1:]) ** 2).mean((1, 2, 3, 4))
            psnr = (10 * torch.log10(1 / mse)).cpu().numpy()
            with torch.no_grad():
                lps = torch.stack([lp(v[:, t] * 2 - 1, real[:, t] * 2 - 1).flatten() for t in range(1, 16)], 1).mean(1)
            per_clip[f'psnr_{mode}'] = psnr; per_clip[f'lpips_{mode}'] = lps.cpu().numpy()
            res[f'psnr_{mode}'] = float(psnr.mean()); res[f'lpips_{mode}'] = float(lps.mean())
        for k in range(3):
            frames = [np.concatenate([a, b, c], 1) for a, b, c in zip(
                to_gif_frames(real[k]), to_gif_frames(vids['true'][k]), to_gif_frames(vids['shuf'][k]))]
            imageio.mimsave(os.path.join(GIFS, f'{args.name}_clip{k}.gif'), frames, fps=4, loop=0)

    res.update(name=args.name, ckpt=args.ckpt, n_eval=N_EVAL, n_gen=0 if args.no_gen else N_GEN,
               lpips_impl='pip lpips 0.1.4 vgg', gen_seed=0, eval_subset_seed=0, shuffle_perm_seed=0)
    np.savez(os.path.join(OUT, f'{args.name}.npz'), clip_idx=sub, **per_clip)
    json.dump(res, open(os.path.join(OUT, f'{args.name}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
