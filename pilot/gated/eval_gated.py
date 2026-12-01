"""PILOT ONLY - gated attention evaluation, dev split only (never the test set).

Usage (from anywhere):  python pilot/gated/eval_gated.py   [--smoke N: N clips, outputs to $GATED_SMOKE_DIR]
Same 1,000 dev clips, seeds and code as the earlier pilots / Plan B:
  * teacher-forced fp32 CE (eval_pilot.eval_setup + dyn_ce): top-20% (official dev g, eval only) / rest / all, action gain,
    shuffled-action gap, at 2.5k / 5k / 10k. Baseline: the existing pilot/results/eval/baseline_{2500,5000,10000}.npz (same code).
  * generation at 10k: 1,000 clips x 1 rollout, top-k 100, T 1.0, seed 0 reset per mode, batches of 100 (as eval_planB):
    PSNR (clip MSE), frame-mean PSNR, per-frame PSNR, LPIPS (pip VGG), true and shuffled actions. Baseline: the existing
    pilot/results/planB/eval/baseline_10000.npz (same code, same seeds). FVD: repo I3D path + formula (fvd_planB), real and
    baseline features from pilot/results/planB/i3d_features.npz.
  * gate statistics (100 dev clips, true actions, eval mode): per layer mean gate, fraction < 0.5, fraction > 1.5.
  * attention sinks (50 dev clips, eager attention via output_attentions): per layer mean attention mass on position 0
    (averaged over heads and query positions 1..510), gated and baseline.
  * paired bootstrap CIs (10,000 clip resamples, seed 0) for every gated - baseline difference; section 6 verdict.
Writes pilot/results/gated/{eval/,videos/,i3d_features.npz}, pilot/results/gated_results.json, 3 GIFs pilot/results/gifs/gated/.
"""
import argparse
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import imageio
import numpy as np
import torch

G = os.path.dirname(os.path.abspath(__file__))
PILOT_DIR = os.path.dirname(G)
for p in (G, PILOT_DIR, os.path.join(PILOT_DIR, 'planB')):
    sys.path.insert(0, p)
from eval_pilot import eval_setup, dyn_ce, CACHE  # noqa: E402  (TF32 off)
from gated_model import build_gated_model, GateCapture  # noqa: E402
from train_pilot import build_model, device  # noqa: E402
from common import REPO, PROMPT_LEN, GEN_KWARGS, load_tokenizer, set_seed, to_gif_frames  # noqa: E402
from fvd_planB import fvd_from_feats, fvd_fast, mean_cov, feats, I3D  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--ckpt_root', default=os.path.join(PILOT_DIR, 'runs', 'gated_attn'))
a = ap.parse_args()
RES = os.path.join(PILOT_DIR, 'results') if not a.smoke else os.environ['GATED_SMOKE_DIR']
OUT, VID, GIF = os.path.join(RES, 'gated', 'eval'), os.path.join(RES, 'gated', 'videos'), os.path.join(RES, 'gifs', 'gated')
for d in (OUT, VID, GIF):
    os.makedirs(d, exist_ok=True)
STEPS = [2500, 5000, 10000]
NB = 10000 if not a.smoke else 50
cap = GateCapture()


def setup():
    files, sub, perm, top = eval_setup()
    if a.smoke:
        sub, top, perm = sub[:a.smoke], top[:a.smoke], np.roll(np.arange(a.smoke), 1)
    return files, sub, perm, top


files, sub, perm, top = setup()
n = len(sub)
tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(device)
act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(device)
L_free = np.load(os.path.join(CACHE, 'dev_L_free.npy'))[sub]


def load_gated(step):
    m = build_gated_model(cap)
    m.load_state_dict(load_file(os.path.join(a.ckpt_root, f'ckpt_{step}', 'model.safetensors')), strict=True)
    return m.eval()


def ce_metrics(model):
    ce_t, ce_s = dyn_ce(model, tok, act), dyn_ce(model, tok, act[perm])
    m = lambda x, mask: (x * mask).sum(1) / mask.sum(1)  # noqa: E731
    full = np.ones_like(top)
    return dict(loss_top20=m(ce_t, top), loss_rest=m(ce_t, ~top), loss_all=m(ce_t, full), gain_all=m(L_free - ce_t, full),
                gain_top20=m(L_free - ce_t, top), shuf_gap_all=m(ce_s - ce_t, full), shuf_gap_top20=m(ce_s - ce_t, top))


def generate(model, name):
    tokenizer = load_tokenizer()
    import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    per, vids = {}, {}
    for mode, aa in (('true', act), ('shuf', act[perm])):
        set_seed(0)
        mse_f, lps_f, outs = [], [], []
        for i in range(0, n, 100):
            with torch.no_grad():
                gen = model.generate(tok[i:i + 100, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=aa[i:i + 100])
                v = torch.cat([tokenizer.detokenize(gen[j:j + 20], 1).clamp(0, 1) for j in range(0, len(gen), 20)])
                real = torch.stack([torch.from_numpy(np.load(files[k])['aux1_image'][:16]).float().permute(0, 3, 1, 2) / 255
                                    for k in sub[i:i + 100]]).to(device)
                mse_f.append(((v[:, 1:] - real[:, 1:]) ** 2).mean((2, 3, 4)).cpu())
                lps_f.append(torch.stack([lp(v[:, t] * 2 - 1, real[:, t] * 2 - 1).flatten() for t in range(1, 16)], 1).cpu())
            outs.append((v * 255).round().byte().cpu())
            if mode == 'true' and i == 0:
                vids['real'] = (real[:3] * 255).round().byte().cpu()
        mse_f, lps_f = torch.cat(mse_f).double().numpy(), torch.cat(lps_f).numpy()
        vids[mode] = torch.cat(outs)
        per[f'psnr_{mode}'] = 10 * np.log10(1 / mse_f.mean(1))
        per[f'psnr_framemean_{mode}'] = (10 * np.log10(1 / np.maximum(mse_f, 1e-8))).mean(1)
        per[f'lpips_{mode}'] = lps_f.mean(1)
        if mode == 'true':
            per['psnr_per_frame_true'] = 10 * np.log10(1 / np.maximum(mse_f, 1e-8))
        np.save(os.path.join(VID, f'{name}_{mode}_uint8.npy'), vids[mode].numpy())
    for k in range(3):
        fr = [np.concatenate([x, y, z], 1) for x, y, z in zip(to_gif_frames(vids['real'][k].float() / 255),
              to_gif_frames(vids['true'][k].float() / 255), to_gif_frames(vids['shuf'][k].float() / 255))]
        imageio.mimsave(os.path.join(GIF, f'{name}_clip{k}.gif'), fr, fps=4, loop=0)
    return per


@torch.no_grad()
def gate_stats(model):
    cap.vals, cap.on = {}, True
    for i in range(0, min(100, n), 25):
        model(input_ids=tok[i:i + 25], action=act[i:i + 25])
    cap.on = False
    out = []
    for li in sorted(cap.vals):
        g = torch.cat([x.flatten() for x in cap.vals[li]])
        out.append(dict(layer=li, mean=float(g.mean()), frac_below_0_5=float((g < 0.5).float().mean()),
                        frac_above_1_5=float((g > 1.5).float().mean()), min=float(g.min()), max=float(g.max()), std=float(g.std())))
    cap.vals = {}
    return out


@torch.no_grad()
def sink_mass(model, n_clips=50):
    """mean attention mass on position 0 per layer (eager path via output_attentions=True)."""
    mass = None
    cnt = 0
    for i in range(0, min(n_clips, n), 10):
        t, aa = tok[i:i + 10], act[i:i + 10]
        emb = model.get_input_embeddings(t)
        ae = model.action_linear(aa)[:, model.context - 1:-1, :]
        e = emb.clone()
        si = model.prelude_tokens_num + torch.arange(model.segment_length - model.context) * (model.tokens_num_per_dyna + 1)
        e[:, si, :] += ae
        o = model.llm(inputs_embeds=e, output_attentions=True)
        m = torch.stack([att[:, :, 1:, 0].float().mean((1, 2)) for att in o.attentions], 1)   # [b, layers]
        mass = m.sum(0) if mass is None else mass + m.sum(0)
        cnt += len(t)
    return (mass / cnt).cpu().tolist()


def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


res = dict(label='PILOT ONLY - gated attention, dev split only', n_clips=n, curve={}, differences={})
# CE at 2.5k / 5k / 10k
for s in STEPS:
    p = os.path.join(OUT, f'gated_attn_{s}.npz')
    if not os.path.exists(p):
        model = load_gated(s); np.savez(p, clip_idx=sub, **ce_metrics(model)); del model; torch.cuda.empty_cache()
    Gd = np.load(p); B = np.load(os.path.join(PILOT_DIR, 'results', 'eval', f'baseline_{s}.npz'))
    assert (B['clip_idx'][:n] == Gd['clip_idx']).all()
    res['curve'][s] = dict(gated={k: float(Gd[k].mean()) for k in Gd.files if k != 'clip_idx'},
                           baseline={k: float(B[k][:n].mean()) for k in Gd.files if k != 'clip_idx'},
                           diff={k: ci(Gd[k] - B[k][:n]) for k in Gd.files if k != 'clip_idx'})
# generation + gate stats + sinks at 10k
model = load_gated(10000)
gp = os.path.join(OUT, 'gated_attn_10000_gen.npz')
if not os.path.exists(gp):
    np.savez(gp, clip_idx=sub, **generate(model, 'gated_attn_10000'))
res['gate_stats_10k'] = gate_stats(model)
res['attention_sink_pos0_mass'] = dict(gated_10k=sink_mass(model))
del model; torch.cuda.empty_cache()
base = build_model(); base.load_state_dict(load_file(os.path.join(PILOT_DIR, 'runs', 'baseline', 'ckpt_10000', 'model.safetensors')), strict=True)
res['attention_sink_pos0_mass']['baseline_10k'] = sink_mass(base.eval())
res['attention_sink_pos0_mass']['note'] = 'mean over 50 dev clips, heads and query positions 1..510 of attention weight on key position 0 (eager)'
del base; torch.cuda.empty_cache()
Gg = np.load(gp); Bg = np.load(os.path.join(PILOT_DIR, 'results', 'planB', 'eval', 'baseline_10000.npz'))
keys = [k for k in Gg.files if k not in ('clip_idx', 'psnr_per_frame_true')]
res['gen_10k'] = dict(gated={k: float(Gg[k].mean()) for k in keys}, baseline={k: float(Bg[k][:n].mean()) for k in keys},
                      gated_per_frame_psnr=Gg['psnr_per_frame_true'].mean(0).tolist(), baseline_per_frame_psnr=Bg['psnr_per_frame_true'][:n].mean(0).tolist())
res['differences'] = {k: ci(Gg[k] - Bg[k][:n]) for k in keys}
# FVD
ref = np.load(os.path.join(PILOT_DIR, 'results', 'planB', 'i3d_features.npz'))
i3d = torch.jit.load(os.path.join(REPO, I3D), map_location=device).eval()
FT = {f'gated_{m}': feats(i3d, np.load(os.path.join(VID, f'gated_attn_10000_{m}_uint8.npy'), mmap_mode='r')) for m in ('true', 'shuf')}
real, bt, bs_ = ref['real'][:n], ref['baseline_10000_true'][:n], ref['baseline_10000_shuf'][:n]
np.savez(os.path.join(RES, 'gated', 'i3d_features.npz'), **FT)
fv = dict(gated_true=fvd_from_feats(real, FT['gated_true']), gated_shuf=fvd_from_feats(real, FT['gated_shuf']),
          baseline_true=fvd_from_feats(real, bt), baseline_shuf=fvd_from_feats(real, bs_))
r = np.random.default_rng(0); bd = []
for _ in range(NB):
    idx = r.integers(0, n, n); mu, sig = mean_cov(real[idx])
    bd.append(fvd_fast(mu, sig, FT['gated_true'][idx]) - fvd_fast(mu, sig, bt[idx]))
lo, hi = np.percentile(bd, [2.5, 97.5])
fv['diff_true'] = dict(point=fv['gated_true'] - fv['baseline_true'], ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0), n_boot=NB, seed=0)
res['fvd_10k'] = fv
# verdict (section 6)
dce = res['curve'][10000]['diff']['loss_all']; dps, dlp = res['differences']['psnr_true'], res['differences']['lpips_true']
ps_worse = dps['excludes_0'] and dps['mean'] < 0; lp_worse = dlp['excludes_0'] and dlp['mean'] > 0
ps_better = dps['excludes_0'] and dps['mean'] > 0; lp_better = dlp['excludes_0'] and dlp['mean'] < 0
if (dce['excludes_0'] and dce['mean'] > 0) or ps_worse or lp_worse:
    v = 'Hurts'
elif dce['excludes_0'] and dce['mean'] < 0:
    v = 'Strong' if (ps_better or lp_better) else 'Promising'
elif not dce['excludes_0'] and not (ps_better or lp_better):
    v = 'No effect'
else:
    v = 'Inconclusive (CE CI includes 0, but PSNR/LPIPS significantly better)'
gaps = [res['curve'][s]['diff']['loss_all']['mean'] for s in STEPS]
res['verdict'] = v
res['learning_curve_gap_all'] = dict(steps=STEPS, gated_minus_baseline=gaps,
                                     trend='growing' if abs(gaps[2]) > abs(gaps[0]) * 1.2 and np.sign(gaps[2]) == np.sign(gaps[0])
                                     else ('shrinking' if abs(gaps[2]) < abs(gaps[0]) * 0.8 else 'stable'))
json.dump(res, open(os.path.join(RES, 'gated_results.json'), 'w'), indent=1)
print('verdict:', v, '| CE all gap by step:', [round(g, 4) for g in gaps])
print(json.dumps({k: (round(d['mean'], 4), [round(c, 4) for c in d['ci95']]) for k, d in res['differences'].items()}))
print('FVD', {k: (round(v_, 2) if isinstance(v_, float) else v_) for k, v_ in fv.items()})
