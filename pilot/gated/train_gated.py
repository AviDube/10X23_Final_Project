"""PILOT ONLY - gated attention pilot training (baseline loss, gated model).

Usage (from anywhere):
    python pilot/gated/train_gated.py               # 10k steps -> pilot/runs/gated_attn/ (ckpts 2.5k / 5k / 10k), resumes
    python pilot/gated/train_gated.py --profile     # 200 steps, no checkpoints -> pilot/gated/profile.json (speed check)
Identical to pilot/train_pilot.py --run baseline (same imports, UNCHANGED: build_model init + gates, build_optimizer
(embed_no_wd rule: gate weights decay 0.01, gate biases no decay), Data order rng([0, epoch]), dropout seed 1_000_000 + step,
cosine 5k warmup / 100k total, batch 64 = micro 32 x 2, bf16 autocast, no grad clipping; loss = mean CE over labelled tokens).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

G = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, G); sys.path.insert(0, os.path.dirname(G))
from gated_model import build_gated_model, gate_params  # noqa: E402
from train_pilot import build_optimizer, Data, HP, per_token_ce, save_ckpt, PILOT, device  # noqa: E402
from transformers import get_scheduler  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

MICRO = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--profile', action='store_true')
    a = ap.parse_args()
    steps = 200 if a.profile else a.steps
    save_at = set() if a.profile else {2500, 5000, 10000}
    out = os.path.join(PILOT, 'runs', 'gated_attn_profile' if a.profile else 'gated_attn')
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a')
    data = Data()
    model = build_gated_model()
    opt, opt_info = build_optimizer(model)
    sched = get_scheduler(HP['schedule'], optimizer=opt, num_warmup_steps=HP['warmup'], num_training_steps=HP['total_steps'])
    start = 0
    ckpts = sorted(int(d.split('_')[1]) for d in os.listdir(out) if d.startswith('ckpt_') and os.path.exists(os.path.join(out, d, 'DONE')))
    if ckpts and not a.profile:
        start = ckpts[-1]; d = os.path.join(out, f'ckpt_{start}')
        model.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=True)
        st = torch.load(os.path.join(d, 'train_state.pt'), map_location=device)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        print(f'resumed from step {start}', flush=True)
    meta = dict(label='PILOT ONLY - gated attention', start_step=start, steps=steps, save_at=sorted(save_at), hp=HP, micro_batch=MICRO,
                grad_accum=HP['batch'] // MICRO, opt=opt_info, n_gate_params=sum(p.numel() for p in gate_params(model)),
                gate='attn_out * 2*sigmoid(Linear(768,768)(input_layernorm(h))), W=b=0 init', torch=torch.__version__,
                attn_impl=model.llm.config._attn_implementation, gpu=torch.cuda.get_device_name(0))
    print(json.dumps(meta), flush=True); log.write(json.dumps(dict(meta=meta)) + '\n'); log.flush()
    model.train()
    acc = dict(ce=0.0, n=0, gn=[], ggn=[])
    best, t_last, times = float('inf'), time.time(), []
    torch.cuda.reset_peak_memory_stats()
    step = start
    while step < steps:
        torch.manual_seed(HP['dropout_seed_base'] + step)
        idx = data.batch_indices(step)
        if step < start + 3:
            msg = dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum())))
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n')
            if step == 0 and int(idx.sum()) != 19384798:
                raise SystemExit('FATAL: first-batch checksum')
        lab_all = data.labels[idx][:, 1:].long() != -100
        n_lab = lab_all.sum().item()
        opt.zero_grad(set_to_none=True)
        ce_tot = 0.0
        for m0 in range(0, HP['batch'], MICRO):
            sl = idx[m0:m0 + MICRO]
            tok = data.tokens[sl].long().to(device, non_blocking=True); act = data.actions[sl].to(device, non_blocking=True)
            labels = data.labels[sl].long().to(device, non_blocking=True)
            check = (step == start == 0 and m0 == 0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(input_ids=tok, action=act, labels=labels if check else None)
            ce = per_token_ce(o.logits, labels[:, 1:])
            (ce.sum() / n_lab).backward()
            if check:
                lm = labels[:, 1:] != -100; ours = ce[lm].double().mean().item()
                chk = dict(builtin_loss=o.loss.item(), our_mean=ours, abs_diff=abs(ours - o.loss.item()), passed=abs(ours - o.loss.item()) < 1e-5)
                print(json.dumps(dict(loss_check=chk)), flush=True); log.write(json.dumps(dict(loss_check=chk)) + '\n')
            ce_tot += ce.sum().item() / n_lab
            del o, ce
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None])).item()
        ggn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in gate_params(model)])).item()
        opt.step(); sched.step(); step += 1
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['ce'] += ce_tot; acc['n'] += 1; acc['gn'].append(gn); acc['ggn'].append(ggn)
        if step % HP['log_every'] == 0 or step == steps:
            stt = np.array(times[-HP['log_every']:])
            gw = torch.stack([p.detach().float().abs().mean() for p in gate_params(model)]).mean().item()
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_ce_unweighted=acc['ce'] / acc['n'], step_time=float(stt.mean()),
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, grad_norm_mean=float(np.mean(acc['gn'])),
                       grad_norm_max=float(np.max(acc['gn'])), gate_grad_norm_mean=float(np.mean(acc['ggn'])), gate_param_absmean=gw,
                       wall=time.strftime('%Y-%m-%d %H:%M:%S'))
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
            if step > 500 and rec['train_ce_unweighted'] > 1.5 * best:
                raise RuntimeError(f'DIVERGED at step {step}')
            best = min(best, rec['train_ce_unweighted'])
            acc = dict(ce=0.0, n=0, gn=[], ggn=[])
        if not math.isfinite(ce_tot) or not math.isfinite(gn):
            raise RuntimeError(f'NaN at step {step}')
        if step in save_at:
            save_ckpt(out, step, model, opt, sched); print(f'saved ckpt_{step}', flush=True)
    if a.profile:
        st = np.array(times[20:])
        prof = dict(steps=len(times), step_time=float(st.mean()), step_time_std=float(st.std()), peak_mem_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    peak_mem_reserved_gb=torch.cuda.max_memory_reserved() / 1e9, baseline_step_time=0.343, baseline_peak_mem_gb=17.7,
                    micro_batch=MICRO, gpu=torch.cuda.get_device_name(0))
        json.dump(prof, open(os.path.join(G, 'profile.json'), 'w'), indent=1)
        print(json.dumps(dict(profile=prof)), flush=True)


if __name__ == '__main__':
    main()
