"""PILOT ONLY - Plan B pilot: distance-aware label smoothing (B_distance) and its control (B_uniform).

Usage (from anywhere):
    python pilot/planB/train_planB.py --run B_distance     # section 3.2, eps 0.1
    python pilot/planB/train_planB.py --run B_uniform      # section 3.3, eps 0.1
    python pilot/planB/train_planB.py --run B_distance --check_only   # eps=0 sanity check, then exit
Options: --eps (default 0.1), --steps (10000), --save_at (2500,5000,10000). Resumes from pilot/runs/<run>/.

Separate code path: imports build_model / build_optimizer / Data / HP / save_ckpt from pilot/train_pilot.py
unchanged, so the baseline and A' pilots stay reproducible. Same init, optimizer, schedule, batch 64 (micro-batch
from P0), data order (rng([0, epoch])), dropout seeds (1_000_000 + step) as those pilots.

Loss (logits shifted by one, built-in targets; dynamics targets = vocab IDs 8192..16383, code c = ID - 8192):
  separators:  -log p(target)
  B_distance:  -(1-eps) log p(8192+c) - eps * sum_j pi_c(j) log p(8192+nbr_c(j))   (K=32 neighbours, neighbors.pt)
  B_uniform:   -(1-eps) log p(8192+c) - eps * mean_{k<8192} log p(8192+k)
  reduction:   sum over labelled tokens of the 64-sequence batch / number of labelled tokens (= baseline mean).
Before training (fresh start only): eps=0 check on the first micro-batch of step 0, in the same state as the
baseline's loss check (train mode, dropout seed 1_000_000, bf16 autocast): both losses must equal the built-in
loss within 1e-5, otherwise the script aborts.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PILOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PILOT_DIR)
from train_pilot import build_model, build_optimizer, Data, HP, save_ckpt, PILOT, device  # noqa: E402
from transformers import get_scheduler  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

DYN0, NDYN = 8192, 8192
NB = torch.load(os.path.join(PILOT, 'planB', 'neighbors.pt'))
NBR, PI = NB['nbr'].to(device), NB['pi'].to(device)                      # [8192, 32] int64 / float32


def planB_token_loss(logits, targets, kind, eps):
    """logits [b, 511, V] (unshifted), targets [b, 510] (labels[:, 1:]); returns per-token loss [b, 510]
    (0 where unlabelled) and the hard CE [b, 510]."""
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)                   # [b, 510, V]
    lab = targets != -100
    t = targets.clamp(min=0)
    hard = -lp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    dyn = lab & (t >= DYN0) & (t < DYN0 + NDYN)
    loss = hard.clone()
    if eps > 0 or kind:  # always build the smoothing term so the eps=0 check exercises the same code
        lpd = lp[dyn]                                                     # [n_dyn, V]
        if kind == 'B_distance':
            c = t[dyn] - DYN0
            smooth = -(PI[c] * lpd.gather(-1, DYN0 + NBR[c])).sum(-1)
        elif kind == 'B_uniform':
            smooth = -lpd[:, DYN0:DYN0 + NDYN].mean(-1)
        else:
            raise ValueError(kind)
        loss[dyn] = (1 - eps) * hard[dyn] + eps * smooth
    loss = torch.where(lab, loss, torch.zeros_like(loss))
    return loss, torch.where(lab, hard, torch.zeros_like(hard))


def eps0_check(model, data, micro):
    """Same state as train_pilot's loss check: train mode, dropout seed 1_000_000 + 0, bf16 autocast."""
    idx = data.batch_indices(0)[:micro]
    tok = data.tokens[idx].long().to(device); act = data.actions[idx].to(device)
    labels = data.labels[idx].long().to(device)
    torch.manual_seed(HP['dropout_seed_base'] + 0)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(input_ids=tok, action=act, labels=labels)
    lab = labels[:, 1:] != -100
    res = dict(builtin_loss=out.loss.item(), first_batch_checksum=int(data.batch_indices(0).sum()))
    for k in ('B_distance', 'B_uniform'):
        l, _ = planB_token_loss(out.logits, labels[:, 1:], k, 0.0)
        v = l[lab].double().mean().item()
        res[k] = dict(eps0_loss=v, abs_diff=abs(v - out.loss.item()))
    res['passed'] = all(res[k]['abs_diff'] < 1e-5 for k in ('B_distance', 'B_uniform'))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', choices=['B_distance', 'B_uniform'], required=True)
    ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--save_at', default='2500,5000,10000')
    ap.add_argument('--check_only', action='store_true')
    args = ap.parse_args()
    out = os.path.join(PILOT, 'runs', args.run)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a')
    save_at = {int(s) for s in args.save_at.split(',')}
    data = Data()
    model = build_model()
    opt, opt_info = build_optimizer(model)
    sched = get_scheduler(HP['schedule'], optimizer=opt, num_warmup_steps=HP['warmup'], num_training_steps=HP['total_steps'])
    micro = json.load(open(os.path.join(PILOT, 'runs', 'P0_profile', 'profile.json')))['micro_batch']

    start = 0
    ckpts = sorted(int(d.split('_')[1]) for d in os.listdir(out)
                   if d.startswith('ckpt_') and os.path.exists(os.path.join(out, d, 'DONE')))
    if ckpts:
        start = ckpts[-1]
        d = os.path.join(out, f'ckpt_{start}')
        model.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=True)
        st = torch.load(os.path.join(d, 'train_state.pt'), map_location=device)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        print(f'resumed from step {start}', flush=True)
    model.train()
    if start == 0:
        chk = eps0_check(model, data, micro)
        print(json.dumps(dict(eps0_check=chk)), flush=True)
        log.write(json.dumps(dict(eps0_check=chk)) + '\n'); log.flush()
        json.dump(chk, open(os.path.join(out, 'eps0_check.json'), 'w'), indent=1)
        if not chk['passed']:
            raise SystemExit('FATAL: eps=0 check failed')
        if args.check_only:
            return
    meta = dict(label='PILOT ONLY - Plan B', run=args.run, eps=args.eps, K=int(NB['K']), tau=float(NB['tau']),
                neighbors='pilot/planB/neighbors.pt (squared L2 on raw dynamics codebook)', start_step=start,
                steps=args.steps, save_at=sorted(save_at), hp=HP, micro_batch=micro, grad_accum=HP['batch'] // micro,
                opt=opt_info, torch=torch.__version__, steps_per_epoch=data.spe)
    print(json.dumps(meta), flush=True)
    log.write(json.dumps(dict(meta=meta)) + '\n'); log.flush()

    acc = dict(obj=0.0, ce=0.0, n=0, gn=[])
    t_last, times = time.time(), []
    step = start
    while step < args.steps:
        torch.manual_seed(HP['dropout_seed_base'] + step)
        idx = data.batch_indices(step)
        if step < start + 3:
            msg = dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum())))
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n')
        n_lab = int((data.labels[idx][:, 1:] != -100).sum())
        opt.zero_grad(set_to_none=True)
        obj_tot, ce_tot = 0.0, 0.0
        for m0 in range(0, HP['batch'], micro):
            sl = idx[m0:m0 + micro]
            tok = data.tokens[sl].long().to(device, non_blocking=True)
            act = data.actions[sl].to(device, non_blocking=True)
            labels = data.labels[sl].long().to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(input_ids=tok, action=act)
            l, hard = planB_token_loss(o.logits, labels[:, 1:], args.run, args.eps)
            loss = l.sum() / n_lab
            loss.backward()
            obj_tot += loss.item(); ce_tot += hard.sum().item() / n_lab
            del o, l, hard, loss
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters()
                                                    if p.grad is not None])).item()
        acc['gn'].append(gn)
        opt.step(); sched.step(); step += 1
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['obj'] += obj_tot; acc['ce'] += ce_tot; acc['n'] += 1
        if step % HP['log_every'] == 0 or step == args.steps:
            stt = np.array(times[-HP['log_every']:])
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_objective=acc['obj'] / acc['n'],
                       train_ce_unweighted=acc['ce'] / acc['n'], step_time=float(stt.mean()),
                       tokens_per_s=float(HP['batch'] * 511 / stt.mean()), peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                       grad_norm_mean=float(np.mean(acc['gn'])), grad_norm_max=float(np.max(acc['gn'])))
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
            acc = dict(obj=0.0, ce=0.0, n=0, gn=[])
        if not math.isfinite(obj_tot) or not math.isfinite(gn):
            raise RuntimeError(f'NaN/non-finite loss or grad norm at step {step}')
        if step in save_at:
            save_ckpt(out, step, model, opt, sched)
            print(f'saved ckpt_{step}', flush=True)


if __name__ == '__main__':
    main()
