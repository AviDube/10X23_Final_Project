"""FULL RUN (not a pilot): A' action-focused loss weighting for the full 100k-step schedule, own weights g_own.

Usage (from anywhere):  python runs_full/scripts/train_full.py [--steps 100000]
Run dir: runs_full/Aprime_own_lam0.5/. Resumes automatically from the latest complete checkpoint.

Identical to the pilot baseline except the loss (reuses pilot/train_pilot.py UNCHANGED: build_model, build_optimizer,
Data (data order rng([0, epoch])), HP, token_weights, per_token_ce):
  init: OXE act-free transformer into model.llm, zero action layer; AdamW lr 1e-4, wd 0.01, embed_no_wd;
  cosine, 5k warmup, 100k total; batch 64 = micro 32 x 2; bf16 autocast; dropout seed 1_000_000 + step; no aug.
Loss: w = 1 + (lambda_own/2) * max(0, g_own) on dynamics tokens, 1 on separators, normalised to mean 1 over the
labelled tokens of the 64-sequence batch; loss = sum(w * CE) / sum(w)  (== pilot `weighted_lam0.5`, other weights).
g_own = runs_full/weights/g_own.npy (official action-FREE ckpt minus own baseline ckpt_10000; never the official
action-conditioned ckpt). If g_own_meta.json's decision is the fallback, uses L_free_train.npy instead.
Checkpoints: every 10k plus 25k and 75k, with model, optimizer, scheduler, step, data-sampler position and all RNG
states. Sampler and dropout RNG are pure functions of the step, so resume is exact either way.
Kept: 10k, 25k, 50k, 75k, 100k; the others are deleted only if free disk drops below 20 GB.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'pilot'))
from train_pilot import build_model, build_optimizer, Data, HP, token_weights, per_token_ce, TGT, device  # noqa: E402
from transformers import get_scheduler  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

FULL = os.path.join(ROOT, 'runs_full')
WDIR = os.path.join(FULL, 'weights')
SAVE_AT = set(range(10000, 100001, 10000)) | {25000, 75000}
KEEP = {10000, 25000, 50000, 75000, 100000}
MICRO = 32
CHECKSUM = 19384798


def save_full_ckpt(out, step, model, opt, sched, data):
    d = os.path.join(out, f'ckpt_{step}')
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, 'model.safetensors'))
    e, j = divmod(step, data.spe)
    torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                    sampler=dict(kind='deterministic: rng([data_seed=0, epoch]) permutation + offsets', epoch=e,
                                 batch_in_epoch=j, steps_per_epoch=data.spe),
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                             numpy=np.random.get_state(), python=random.getstate(),
                             note='dropout RNG is reseeded every step with 1_000_000 + step')),
               os.path.join(d, 'train_state.pt'))
    open(os.path.join(d, 'DONE'), 'w').close()
    if shutil.disk_usage(out).free < 20e9:
        for s in sorted(int(x.split('_')[1]) for x in os.listdir(out) if x.startswith('ckpt_')):
            if s not in KEEP and s != step:
                shutil.rmtree(os.path.join(out, f'ckpt_{s}')); print(f'low disk: deleted ckpt_{s}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=100000)
    args = ap.parse_args()
    gm = json.load(open(os.path.join(WDIR, 'g_own_meta.json')))
    use_own = gm['weight_quality']['decision'] == 'g_own'
    wfile = 'g_own.npy' if use_own else 'L_free_train.npy'
    lam_full = gm['lambda_own'] if use_own else gm['L_free_train']['lambda_']
    lam = 0.5 * lam_full
    name = 'Aprime_own_lam0.5' if use_own else 'Aprime_Lfree_lam0.5'
    out = os.path.join(FULL, name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a')

    data = Data()
    data.g = torch.from_numpy(np.load(os.path.join(WDIR, wfile)))   # replaces the pilot's official g entirely
    assert data.g.shape == (len(data.tokens), 240) and data.g.dtype == torch.float16
    model = build_model()
    opt, opt_info = build_optimizer(model)
    sched = get_scheduler(HP['schedule'], optimizer=opt, num_warmup_steps=HP['warmup'], num_training_steps=HP['total_steps'])
    start = 0
    ckpts = sorted(int(d.split('_')[1]) for d in os.listdir(out)
                   if d.startswith('ckpt_') and os.path.exists(os.path.join(out, d, 'DONE')))
    if ckpts:
        start = ckpts[-1]
        d = os.path.join(out, f'ckpt_{start}')
        model.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=True)
        st = torch.load(os.path.join(d, 'train_state.pt'), map_location=device, weights_only=False)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        print(f'resumed from step {start}', flush=True)
    meta = dict(label='FULL RUN (not pilot); weights from own baseline ckpt_10000 + official action-free ckpt',
                name=name, weights_file=f'runs_full/weights/{wfile}', lambda_full=lam_full, lambda_used=lam, lam_scale=0.5,
                start_step=start, steps=args.steps, save_at=sorted(SAVE_AT), keep=sorted(KEEP), hp=HP, micro_batch=MICRO,
                grad_accum=HP['batch'] // MICRO, opt=opt_info, steps_per_epoch=data.spe, n_train_windows=len(data.tokens),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0), attn_impl=model.llm.config._attn_implementation,
                divergence_rule='stop if non-finite, or if after step 500 the 50-step train CE exceeds 1.5x its running minimum')
    print(json.dumps(meta), flush=True)
    log.write(json.dumps(dict(meta=meta)) + '\n'); log.flush()

    model.train()
    acc = dict(obj=0.0, ce=0.0, dyn=0.0, n=0, gn=[])
    best_ce = float('inf')
    t_last, times = time.time(), []
    step = start
    while step < args.steps:
        torch.manual_seed(HP['dropout_seed_base'] + step)
        idx = data.batch_indices(step)
        if step < start + 3:
            msg = dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum())))
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n')
            if step == 0 and int(idx.sum()) != CHECKSUM:
                raise SystemExit(f'FATAL: first-batch checksum {int(idx.sum())} != {CHECKSUM}')
        w_all, lab_all = token_weights('weighted', idx, data, step, lam)
        denom = w_all.sum().item()
        opt.zero_grad(set_to_none=True)
        obj_tot, ce_tot, dyn_tot = 0.0, 0.0, 0.0
        for m0 in range(0, HP['batch'], MICRO):
            sl = slice(m0, m0 + MICRO)
            tok = data.tokens[idx[sl]].long().to(device, non_blocking=True)
            act = data.actions[idx[sl]].to(device, non_blocking=True)
            labels = data.labels[idx[sl]].long().to(device, non_blocking=True)
            w = w_all[sl].to(device, non_blocking=True)
            check = (step == start == 0 and m0 == 0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(input_ids=tok, action=act, labels=labels if check else None)
            ce = per_token_ce(o.logits, labels[:, 1:])
            loss = (w * ce).sum() / denom
            loss.backward()
            lab = lab_all[sl].to(device)
            if check:
                ours = ce[lab].double().mean().item()
                chk = dict(builtin_loss=o.loss.item(), our_unweighted_mean=ours, abs_diff=abs(ours - o.loss.item()),
                           passed=abs(ours - o.loss.item()) < 1e-5)
                print(json.dumps(dict(loss_check=chk)), flush=True); log.write(json.dumps(dict(loss_check=chk)) + '\n')
                json.dump(chk, open(os.path.join(out, 'loss_check.json'), 'w'))
                if not chk['passed']:
                    raise SystemExit('FATAL: loss check failed')
            obj_tot += loss.item(); ce_tot += ce[lab].sum().item(); dyn_tot += ce[:, TGT.to(device)].sum().item()
            del o, ce, loss
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters()
                                                    if p.grad is not None])).item()
        acc['gn'].append(gn)
        opt.step(); sched.step(); step += 1
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['obj'] += obj_tot; acc['ce'] += ce_tot / lab_all.sum().item(); acc['dyn'] += dyn_tot / (HP['batch'] * 240); acc['n'] += 1
        if step % HP['log_every'] == 0 or step == args.steps:
            stt = np.array(times[-HP['log_every']:])
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_objective=acc['obj'] / acc['n'],
                       train_ce_unweighted=acc['ce'] / acc['n'], train_ce_dyn=acc['dyn'] / acc['n'],
                       step_time=float(stt.mean()), peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                       epoch=step / data.spe, grad_norm_mean=float(np.mean(acc['gn'])), grad_norm_max=float(np.max(acc['gn'])),
                       wall=time.strftime('%Y-%m-%d %H:%M:%S'))
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
            if step > 500 and rec['train_ce_unweighted'] > 1.5 * best_ce:
                raise RuntimeError(f"DIVERGED at step {step}: train CE {rec['train_ce_unweighted']:.3f} > 1.5 x min {best_ce:.3f}")
            best_ce = min(best_ce, rec['train_ce_unweighted'])
            acc = dict(obj=0.0, ce=0.0, dyn=0.0, n=0, gn=[])
        if not math.isfinite(obj_tot) or not math.isfinite(gn):
            raise RuntimeError(f'NaN/non-finite loss or grad norm at step {step}')
        if step in SAVE_AT:
            save_full_ckpt(out, step, model, opt, sched, data)
            print(f'saved ckpt_{step}', flush=True)


if __name__ == '__main__':
    main()
