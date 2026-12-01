"""FULL RUN evaluation, dev split only (never the test set).

Usage (from anywhere):
    python runs_full/scripts/eval_full.py --run Aprime_own_lam0.5            # CE at 25k/50k/75k/100k, gen + FVD at 100k, summary
    python runs_full/scripts/eval_full.py --run baseline_resumed             # same for the resumed baseline (when it exists)
    python runs_full/scripts/eval_full.py --summary                          # only rebuild full_results.json + plots (+ CIs if both runs)
Teacher-forced metrics exactly as pilot/eval_pilot.py (same 1,000 dev clips, top-20% by the OFFICIAL dev g -- eval only,
fp32, TF32 off): loss top-20 / rest / all, action gain (official act-free CE - model CE), shuffled-action gap.
Generation at 100k exactly as pilot/planB/eval_planB.py: all 1,000 clips, 1 rollout, top-k 100, T 1.0, seed 0 reset per
mode, batches of 100; PSNR (clip MSE), frame-mean PSNR, per-frame PSNR, LPIPS (pip lpips VGG); videos saved as uint8.
FVD as pilot/planB/fvd_planB.py (repo I3D path + formula, 16 frames). Reference rows (read-only): pilot baseline_10000
(CE: pilot/results/eval; generation + FVD on the same 1,000 clips: pilot/results/planB).
Outputs: runs_full/results/{eval/,videos/,gifs/,full_results.json,training_curve.png}.
"""
import argparse
import glob
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import imageio
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'diagnostics')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
sys.path.insert(0, os.path.join(ROOT, 'pilot', 'planB'))
from eval_pilot import eval_setup, dyn_ce, CACHE  # noqa: E402  (TF32 off)
from train_pilot import build_model, device  # noqa: E402
from common import REPO, PROMPT_LEN, GEN_KWARGS, load_tokenizer, set_seed, to_gif_frames  # noqa: E402
from fvd_planB import fvd_from_feats, fvd_fast, mean_cov, feats, I3D, KW  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

FULL = os.path.join(REPO, 'runs_full')
RES = os.path.join(FULL, 'results')
SMOKE = int(os.environ.get('FULL_EVAL_SMOKE', '0'))          # test mode: N clips, outputs to $FULL_EVAL_SMOKE_DIR
if SMOKE:
    RES = os.environ['FULL_EVAL_SMOKE_DIR']
EV, VID, GIF = os.path.join(RES, 'eval'), os.path.join(RES, 'videos'), os.path.join(RES, 'gifs')
CE_STEPS = [25000, 50000, 75000, 100000]
GEN_STEP = 100000
GEN_BS = 100
FULL_DIR_OVERRIDE = os.environ.get('FULL_EVAL_CKPT_ROOT')
for d in (EV, VID, GIF):
    os.makedirs(d, exist_ok=True)


def setup():
    files, sub, perm, top = eval_setup()
    if SMOKE:
        sub, top, perm = sub[:SMOKE], top[:SMOKE], np.roll(np.arange(SMOKE), 1)
    return files, sub, perm, top


def load(run, step):
    model = build_model()
    model.load_state_dict(load_file(os.path.join(FULL_DIR_OVERRIDE or FULL, run, f'ckpt_{step}', 'model.safetensors')), strict=True)
    return model.eval()


def eval_ce(run, step):
    name = f'{run}_{step}'
    if os.path.exists(os.path.join(EV, f'{name}.json')):
        return
    files, sub, perm, top = setup()
    model = load(run, step)
    tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(device)
    act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(device)
    L_free = np.load(os.path.join(CACHE, 'dev_L_free.npy'))[sub]
    ce_true, ce_shuf = dyn_ce(model, tok, act), dyn_ce(model, tok, act[perm])
    m = lambda x, mask: (x * mask).sum(1) / mask.sum(1)  # noqa: E731
    full = np.ones_like(top)
    per = dict(loss_top20=m(ce_true, top), loss_rest=m(ce_true, ~top), loss_all=m(ce_true, full),
               gain_all=m(L_free - ce_true, full), gain_top20=m(L_free - ce_true, top),
               shuf_gap_all=m(ce_shuf - ce_true, full), shuf_gap_top20=m(ce_shuf - ce_true, top))
    res = {k: float(v.mean()) for k, v in per.items()}
    res.update(label='FULL RUN', name=name, run=run, step=step, n_eval=len(sub), eval_subset_seed=0, shuffle_perm_seed=0)
    np.savez(os.path.join(EV, f'{name}.npz'), clip_idx=sub, **per)
    json.dump(res, open(os.path.join(EV, f'{name}.json'), 'w'), indent=1)
    print(json.dumps(res), flush=True)


def eval_gen(run, step):
    name = f'{run}_{step}_gen'
    if os.path.exists(os.path.join(EV, f'{name}.json')):
        return
    files, sub, perm, top = setup()
    n = len(sub)
    model = load(run, step)
    tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(device)
    act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(device)
    tokenizer = load_tokenizer()
    import lpips
    lp = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    per, vids = {}, {}
    for mode, a in (('true', act), ('shuf', act[perm])):
        set_seed(0)
        mse_f, lps_f, outs = [], [], []
        for i in range(0, n, GEN_BS):
            with torch.no_grad():
                gen = model.generate(tok[i:i + GEN_BS, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=a[i:i + GEN_BS])
                v = torch.cat([tokenizer.detokenize(gen[j:j + 20], 1).clamp(0, 1) for j in range(0, len(gen), 20)])
                real = torch.stack([torch.from_numpy(np.load(files[k])['aux1_image'][:16]).float().permute(0, 3, 1, 2) / 255
                                    for k in sub[i:i + GEN_BS]]).to(device)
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
    for mode in ('true', 'shuf'):
        np.save(os.path.join(VID, f'{run}_{step}_{mode}_uint8.npy'), vids[mode].numpy())
    for k in range(3):
        fr = [np.concatenate([x, y, z], 1) for x, y, z in zip(
            to_gif_frames(vids['real'][k].float() / 255), to_gif_frames(vids['true'][k].float() / 255),
            to_gif_frames(vids['shuf'][k].float() / 255))]
        imageio.mimsave(os.path.join(GIF, f'{run}_{step}_clip{k}.gif'), fr, fps=4, loop=0)
    res = {k: (v.mean(0).tolist() if k == 'psnr_per_frame_true' else float(v.mean())) for k, v in per.items()}
    res.update(label='FULL RUN', name=name, n_gen=n, gen_seed=0, gen_batch=GEN_BS, sampling=GEN_KWARGS,
               lpips_impl='pip lpips 0.1.4 vgg', gif_layout='real | true actions | shuffled actions')
    np.savez(os.path.join(EV, f'{name}.npz'), clip_idx=sub, **per)
    json.dump(res, open(os.path.join(EV, f'{name}.json'), 'w'), indent=1)
    print(json.dumps(res), flush=True)


def eval_fvd(run, step):
    out = os.path.join(EV, f'{run}_{step}_fvd.json')
    if os.path.exists(out):
        return
    fp = os.path.join(RES, 'i3d_features.npz')
    F = dict(np.load(fp)) if os.path.exists(fp) else {}
    i3d = torch.jit.load(os.path.join(REPO, I3D), map_location=device).eval()
    if 'real' not in F:
        files, sub, _, _ = setup()
        F['real'] = feats(i3d, np.stack([np.load(files[k])['aux1_image'][:16].transpose(0, 3, 1, 2) for k in sub]))
    for mode in ('true', 'shuf'):
        F[f'{run}_{step}_{mode}'] = feats(i3d, np.load(os.path.join(VID, f'{run}_{step}_{mode}_uint8.npy'), mmap_mode='r'))
    np.savez(fp, **F)
    ref = np.load(os.path.join(REPO, 'pilot', 'results', 'planB', 'i3d_features.npz'))
    res = dict(label='FULL RUN', fvd_true=fvd_from_feats(F['real'], F[f'{run}_{step}_true']),
               fvd_shuf=fvd_from_feats(F['real'], F[f'{run}_{step}_shuf']),
               ref_pilot_baseline_10000_true=fvd_from_feats(F['real'], ref['baseline_10000_true']),
               ref_pilot_baseline_10000_shuf=fvd_from_feats(F['real'], ref['baseline_10000_shuf']),
               real_features_match_planB=float(np.abs(F['real'] - ref['real']).max()) if len(F['real']) == len(ref['real']) else None,
               i3d=dict(path=I3D, sha256='bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2', kwargs=KW),
               note='generated videos quantised to uint8 before I3D; 1,000 dev clips, 16 frames')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res), flush=True)


def ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0))


def fvd_diff_ci(a_key, b_key, n_boot=int(os.environ.get("FULL_EVAL_NBOOT", "10000"))):
    F = dict(np.load(os.path.join(RES, 'i3d_features.npz')))
    rng = np.random.default_rng(0)
    n = len(F['real']); d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        mu, sig = mean_cov(F['real'][idx])
        d.append(fvd_fast(mu, sig, F[a_key][idx]) - fvd_fast(mu, sig, F[b_key][idx]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(point=fvd_from_feats(F['real'], F[a_key]) - fvd_from_feats(F['real'], F[b_key]), boot_mean=float(d.mean()),
                ci95=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0), n_boot=n_boot, seed=0)


def curve(run):
    p = os.path.join(FULL, run, 'train_log.jsonl')
    if not os.path.exists(p):
        return []
    return [r for r in map(json.loads, open(p)) if 'step' in r and 'train_ce_unweighted' in r]


def summary():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    runs = sorted({os.path.basename(f).rsplit('_', 1)[0] for f in glob.glob(os.path.join(EV, '*_[0-9]*.json'))
                   if not f.endswith(('_gen.json', '_fvd.json'))})
    out = dict(label='FULL RUN (not pilot). Dev split only. Weights g_own from official ACTION-FREE ckpt + own baseline ckpt_10000.',
               g_own=json.load(open(os.path.join(FULL, 'weights', 'g_own_meta.json'))),
               step0=dict(dead_code_rate=json.load(open(os.path.join(RES, 'dead_code_rate.json')))
                          if os.path.exists(os.path.join(RES, 'dead_code_rate.json')) else None,
                          resumability=json.load(open(os.path.join(RES, 'resumability.json')))
                          if os.path.exists(os.path.join(RES, 'resumability.json')) else None),
               runs={}, reference={})
    for run in runs:
        r = dict(ce={s: json.load(open(os.path.join(EV, f'{run}_{s}.json'))) for s in CE_STEPS
                     if os.path.exists(os.path.join(EV, f'{run}_{s}.json'))})
        for k, suf in (('gen_100k', 'gen'), ('fvd_100k', 'fvd')):
            p = os.path.join(EV, f'{run}_{GEN_STEP}_{suf}.json')
            r[k] = json.load(open(p)) if os.path.exists(p) else None
        tl = os.path.join(FULL, run, 'train_log.jsonl')
        if os.path.exists(tl):
            recs = list(map(json.loads, open(tl)))
            c = curve(run)
            r['train'] = dict(meta=[x['meta'] for x in recs if 'meta' in x], loss_check=[x['loss_check'] for x in recs if 'loss_check' in x],
                              first_batches=[x['first_batches'] for x in recs if 'first_batches' in x],
                              curve_every_1000=[dict(step=x['step'], train_ce=x['train_ce_unweighted'], train_obj=x['train_objective'],
                                                     lr=x['lr'], grad_norm_mean=x['grad_norm_mean'], wall=x.get('wall'))
                                                for x in c if x['step'] % 1000 == 0],
                              mean_step_time=float(np.mean([x['step_time'] for x in c])) if c else None)
        out['runs'][run] = r
    pe = os.path.join(REPO, 'pilot', 'results', 'eval')
    pb = os.path.join(REPO, 'pilot', 'results', 'planB', 'eval', 'baseline_10000.json')
    out['reference']['pilot_baseline_10000'] = dict(ce=json.load(open(os.path.join(pe, 'baseline_10000.json'))),
                                                    gen_1000clips=json.load(open(pb)),
                                                    fvd_true=json.load(open(os.path.join(REPO, 'pilot', 'results', 'planB', 'fvd.json')))['fvd']['baseline_10000_true'])
    out['reference']['pilot_weighted_lam0.5_10000'] = dict(ce=json.load(open(os.path.join(pe, 'weighted_lam0.5_10000.json'))))
    # paired CIs when a full baseline exists
    PAIRS = [('Aprime_own_lam0.5', 'baseline_resumed'), ('Aprime_aug_lam0.5', 'baseline_aug')]
    diffs = {}
    for run, bref in [(x, y) for x, y in PAIRS if x in runs and y in runs]:
        if True:
            for s in CE_STEPS:
                a, b = os.path.join(EV, f'{run}_{s}.npz'), os.path.join(EV, f'{bref}_{s}.npz')
                if os.path.exists(a) and os.path.exists(b):
                    A, B = np.load(a), np.load(b)
                    diffs[f'{run}-{bref}@{s}'] = {k: ci(A[k] - B[k]) for k in A.files if k != 'clip_idx'}
            a, b = os.path.join(EV, f'{run}_{GEN_STEP}_gen.npz'), os.path.join(EV, f'{bref}_{GEN_STEP}_gen.npz')
            if os.path.exists(a) and os.path.exists(b):
                A, B = np.load(a), np.load(b)
                d = {k: ci(A[k] - B[k]) for k in A.files if k not in ('clip_idx', 'psnr_per_frame_true')}
                d['fvd_true'] = fvd_diff_ci(f'{run}_{GEN_STEP}_true', f'{bref}_{GEN_STEP}_true')
                diffs[f'{run}-{bref}@{GEN_STEP}_gen'] = d
    if diffs:
        out['differences'] = diffs
    json.dump(out, open(os.path.join(RES, 'full_results.json'), 'w'), indent=1)
    # training curve
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = ['#2a78d6', '#e8613c', '#1aa37a']
    for i, run in enumerate([r for r in runs if curve(r)]):
        c = curve(run)
        st = np.array([x['step'] for x in c]); ce = np.array([x['train_ce_unweighted'] for x in c])
        k = 20; sm = np.convolve(ce, np.ones(k) / k, mode='valid')
        ax.plot(st[k - 1:], sm, lw=2, color=cols[i % 3], label=f'{run} (train CE, unweighted)')
    pc = [r for r in map(json.loads, open(os.path.join(REPO, 'pilot', 'runs', 'baseline', 'train_log.jsonl'))) if 'train_ce_unweighted' in r]
    st = np.array([x['step'] for x in pc]); ce = np.array([x['train_ce_unweighted'] for x in pc])
    ax.plot(st[19:], np.convolve(ce, np.ones(20) / 20, mode='valid'), lw=2, color='#888888', label='pilot baseline (0-10k)')
    for run in runs:
        xs = [s for s in CE_STEPS if s in out['runs'][run]['ce']]
        ax.plot(xs, [out['runs'][run]['ce'][s]['loss_all'] for s in xs], 'o', ms=8, color='black', label=f'{run} dev CE (all)')
    ax.set_xlabel('step'); ax.set_ylabel('CE (nats)'); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_title('Training curve (1,000-step moving average of 50-step means)', loc='left', fontsize=10)
    fig.text(0.01, 0.01, 'FULL RUN, dev only.', fontsize=7, color='#555555')
    fig.tight_layout(); fig.savefig(os.path.join(RES, 'training_curve.png'), dpi=130)
    print('summary written', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.run:
        for s in CE_STEPS:
            if os.path.exists(os.path.join(FULL_DIR_OVERRIDE or FULL, a.run, f'ckpt_{s}', 'DONE')):
                eval_ce(a.run, s)
            else:
                print(f'missing ckpt_{s} for {a.run}; skipped', flush=True)
        if os.path.exists(os.path.join(FULL_DIR_OVERRIDE or FULL, a.run, f'ckpt_{GEN_STEP}', 'DONE')):
            eval_gen(a.run, GEN_STEP)
            eval_fvd(a.run, GEN_STEP)
    summary()
