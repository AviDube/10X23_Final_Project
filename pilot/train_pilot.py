"""Pilot step 2.3: throwaway training script for the action-focused loss-weighting pilot.

Usage (from anywhere):
    python pilot/train_pilot.py --run baseline            # P1
    python pilot/train_pilot.py --run weighted            # P2 (PILOT-ONLY weights from official checkpoints)
    python pilot/train_pilot.py --run shuffled            # P3
    python pilot/train_pilot.py --run baseline --profile  # P0: 200 steps, finds the largest micro-batch, no checkpoints
Options: --steps (default 10000), --save_at (default 2500,5000,10000), --micro_batch (default: from P0 result).
Resumes automatically from the latest checkpoint in pilot/runs/<run>/.

Mirrors train_gpt.py + scripts/finetune/bair-64-act-cond.sh:
  * AutoModelForCausalLM.from_config(configs/llama/config.json), vocab_size 16386, attention_dropout 0.1,
    HeadModelWithAction(action_dim=4, prelude_tokens_num=256, tokens_num_per_dyna=16, context=1,
    segment_length=16), OXE act-free transformer loaded into model.llm (strict=True, --load_internal_llm);
    action_linear starts at zero.
  * AdamW lr 1e-4, weight decay 0.01, --embed_no_wd grouping copied verbatim (substring match);
    cosine schedule, 5,000 warmup / 100,000 total steps (official max_train_steps is 100,005);
    batch 64 (official 4 GPUs x 16), micro-batches + accumulation if needed; no grad clipping; bf16 autocast.
Data: pilot/cache/ train windows. Epoch e (seed 0): permutation of the 41,101 trajectories and one random
start offset per trajectory (np.random.default_rng([0, e])); 642 full batches of 64 per epoch (last partial
batch dropped). The batch at step s depends only on s, so all runs see identical batches and resume exactly.
Dropout RNG is reseeded per step (torch.manual_seed(1_000_000 + step)).
Loss: own per-token CE (reduction='none', logits shifted by one, built-in targets).
  baseline: mean over labelled tokens (254 per sequence: 240 dynamics + 14 separators).
  weighted: w = 1 + lambda * max(0, g) on dynamics tokens, 1 on separators, normalised to mean 1 over the
            labelled tokens of the whole 64-sequence batch; loss = sum(w * CE) / sum(w).
  shuffled: as weighted, but the dynamics-token weights are randomly permuted across all dynamics tokens
            of the batch (torch.Generator seeded 2_000_000 + step) before normalisation.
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'diagnostics'))
from common import REPO, ALL_DYN_POS  # noqa: E402  (chdirs to repo root, puts repo on sys.path)
from transformers import AutoConfig, AutoModelForCausalLM, get_scheduler  # noqa: E402
from transformers.models.llama.modeling_llama import LlamaRMSNorm  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from ivideogpt.transformer import HeadModelWithAction  # noqa: E402

PILOT = os.path.join(REPO, 'pilot')
CACHE = os.path.join(PILOT, 'cache')
OXE = os.path.join(REPO, 'pretrained_models', 'ivideogpt-oxe-64-act-free', 'transformer', 'model.safetensors')
HP = dict(lr=1e-4, weight_decay=0.01, warmup=5000, total_steps=100000, batch=64, attn_drop=0.1,
          schedule='cosine', grad_clip=None, precision='bf16 autocast', data_seed=0, dropout_seed_base=1_000_000,
          shuffle_seed_base=2_000_000, log_every=50)
device = 'cuda'


def build_model():
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained('configs/llama/config.json')
    config.attention_dropout = HP['attn_drop']
    config.vocab_size = 16386
    llm = AutoModelForCausalLM.from_config(config)
    model = HeadModelWithAction(llm, action_dim=4, prelude_tokens_num=256, tokens_num_per_dyna=16,
                                context=1, segment_length=16)
    model.llm.load_state_dict(load_file(OXE), strict=True)
    assert model.action_linear.weight.abs().sum() == 0 and model.action_linear.bias.abs().sum() == 0
    return model.to(device)


def build_optimizer(model):
    # verbatim copy of train_gpt.py --embed_no_wd logic
    no_decay = []
    for mn, m in model.named_modules():
        for pn, p in m.named_parameters():
            if pn.endswith('bias') or \
                (pn.endswith('weight') and isinstance(m, torch.nn.Embedding)) or \
                (pn.endswith('weight') and isinstance(m, torch.nn.LayerNorm)) or \
                    (pn.endswith('weight') and isinstance(m, LlamaRMSNorm)):
                fpn = '%s.%s' % (mn, pn) if mn else pn
                no_decay.append(fpn)
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": HP['weight_decay']},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=HP['lr'])
    n_nd = sum(p.numel() for p in groups[1]['params'])
    return opt, dict(n_params=sum(p.numel() for p in model.parameters()), n_no_decay_params=n_nd,
                     n_no_decay_tensors=len(groups[1]['params']))


class Data:
    def __init__(self):
        self.tokens = torch.from_numpy(np.load(os.path.join(CACHE, 'train_tokens.npy')))      # int16 [W, 511]
        self.labels = torch.from_numpy(np.load(os.path.join(CACHE, 'train_labels.npy')))
        self.actions = torch.from_numpy(np.load(os.path.join(CACHE, 'train_actions.npy')))
        self.n_traj = len(self.tokens) // 15
        self.spe = self.n_traj // HP['batch']
        self._epoch, self._order = None, None
        gp = os.path.join(CACHE, 'train_g_pilot_official.npy')
        self.g = torch.from_numpy(np.load(gp)) if os.path.exists(gp) else None                # fp16 [W, 240]

    def batch_indices(self, step):
        e, j = divmod(step, self.spe)
        if e != self._epoch:
            rng = np.random.default_rng([HP['data_seed'], e])
            perm = rng.permutation(self.n_traj)
            offs = rng.integers(0, 15, self.n_traj)
            self._order, self._epoch = perm * 15 + offs[perm], e
        return self._order[j * HP['batch']:(j + 1) * HP['batch']]


TGT = torch.from_numpy(ALL_DYN_POS.ravel() - 1)  # positions in the shifted (510-long) target array


def token_weights(run, idx, data, step, lam, normalise=True):
    """[B, 510] weights over shifted targets (0 where unlabelled), normalised to mean 1 over labelled
    (normalise=False: raw weights, separators and unweighted tokens stay exactly 1)."""
    lab = data.labels[idx][:, 1:].long() != -100
    w = lab.float()
    if run != 'baseline':
        wd = 1 + lam * data.g[idx].float().clamp(min=0)                     # [B, 240]
        if run == 'shuffled':
            gen = torch.Generator().manual_seed(HP['shuffle_seed_base'] + step)
            wd = wd.flatten()[torch.randperm(wd.numel(), generator=gen)].view_as(wd)
        w[:, TGT] = wd
    return (w / w[lab].mean() if normalise else w), lab


def per_token_ce(logits, targets):
    return F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction='none', ignore_index=-100)


def save_ckpt(out, step, model, opt, sched):
    d = os.path.join(out, f'ckpt_{step}')
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, 'model.safetensors'))
    torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), step=step), os.path.join(d, 'train_state.pt'))
    open(os.path.join(d, 'DONE'), 'w').close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', choices=['baseline', 'weighted', 'shuffled'], required=True)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--save_at', default='2500,5000,10000')
    ap.add_argument('--micro_batch', type=int, default=None)
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--lam_scale', type=float, default=1.0, help='lambda = lam_scale / mean(g+); run dir gets a suffix if != 1')
    ap.add_argument('--unnorm', action='store_true',
                    help='V1: no weight normalisation, loss = sum(w*CE) / N_labelled (rest tokens get the baseline gradient)')
    ap.add_argument('--anneal_to', type=int, default=0,
                    help='V2: lambda multiplier decays linearly from lambda at step 0 to 0 at this step (0 = off)')
    args = ap.parse_args()
    name = 'P0_profile' if args.profile else args.run
    if args.lam_scale != 1.0:
        assert args.run != 'baseline'
        name = f'{args.run}_lam{args.lam_scale:g}'
    if args.unnorm or args.anneal_to:
        assert args.run == 'weighted' and not (args.unnorm and args.anneal_to)
        name = f"{args.run}_{'unnorm' if args.unnorm else 'anneal'}_lam{args.lam_scale:g}"
    out = os.path.join(PILOT, 'runs', name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a')
    save_at = set() if args.profile else {int(s) for s in args.save_at.split(',')}

    data = Data()
    lam = None
    if args.run != 'baseline':
        lam = json.load(open(os.path.join(CACHE, 'g_meta.json')))['lambda'] * args.lam_scale
    model = build_model()
    opt, opt_info = build_optimizer(model)
    sched = get_scheduler(HP['schedule'], optimizer=opt, num_warmup_steps=HP['warmup'],
                          num_training_steps=HP['total_steps'])

    start = 0
    ckpts = sorted([int(d.split('_')[1]) for d in os.listdir(out)
                    if d.startswith('ckpt_') and os.path.exists(os.path.join(out, d, 'DONE'))])
    if ckpts and not args.profile:
        start = ckpts[-1]
        d = os.path.join(out, f'ckpt_{start}')
        model.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=True)
        st = torch.load(os.path.join(d, 'train_state.pt'), map_location=device)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        print(f'resumed from step {start}', flush=True)

    micro = args.micro_batch or HP['batch']
    if args.micro_batch is None and os.path.exists(os.path.join(PILOT, 'runs', 'P0_profile', 'profile.json')):
        micro = json.load(open(os.path.join(PILOT, 'runs', 'P0_profile', 'profile.json')))['micro_batch']
    meta = dict(run=args.run, name=name, start_step=start, steps=args.steps, save_at=sorted(save_at), hp=HP,
                micro_batch=micro, grad_accum=HP['batch'] // micro, lam=lam, lam_scale=args.lam_scale, unnorm=args.unnorm, anneal_to=args.anneal_to,
                divergence_rule='stop if non-finite, or if after step 500 the 50-step train CE exceeds 1.5x its running minimum', opt=opt_info,
                steps_per_epoch=data.spe, n_train_windows=len(data.tokens), torch=torch.__version__,
                attn_impl=model.llm.config._attn_implementation,
                weights_label='PILOT ONLY: g from official BAIR checkpoints' if args.run != 'baseline' else None)
    print(json.dumps(meta), flush=True)
    log.write(json.dumps(dict(meta=meta)) + '\n'); log.flush()

    model.train()
    acc = dict(obj=0.0, ce=0.0, dyn=0.0, n=0, gn=[])
    best_ce = float('inf')
    t_last, times = time.time(), []
    torch.cuda.reset_peak_memory_stats()
    step = start
    while step < args.steps:
        torch.manual_seed(HP['dropout_seed_base'] + step)
        idx = data.batch_indices(step)
        if step < start + 3:
            msg = dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum())))
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n')
        lam_t = lam * max(0.0, 1 - step / args.anneal_to) if (args.anneal_to and lam is not None) else lam
        w_all, lab_all = token_weights(args.run, idx, data, step, lam_t, normalise=not args.unnorm)
        denom = lab_all.sum().item() if args.unnorm else w_all.sum().item()
        opt.zero_grad(set_to_none=True)
        obj_tot, ce_tot, dyn_tot = 0.0, 0.0, 0.0
        for m0 in range(0, HP['batch'], micro):
            sl = slice(m0, m0 + micro)
            tok = data.tokens[idx[sl]].long().to(device, non_blocking=True)
            act = data.actions[idx[sl]].to(device, non_blocking=True)
            labels = data.labels[idx[sl]].long().to(device, non_blocking=True)
            w = w_all[sl].to(device, non_blocking=True)
            check = (step == start == 0 and m0 == 0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out_m = model(input_ids=tok, action=act, labels=labels if check else None)
            ce = per_token_ce(out_m.logits, labels[:, 1:])                      # [b, 510], 0 where ignored
            loss = (w * ce).sum() / denom
            loss.backward()
            lab = lab_all[sl].to(device)
            if check:
                ours = (ce[lab].double().mean()).item()
                chk = dict(builtin_loss=out_m.loss.item(), our_unweighted_mean=ours, abs_diff=abs(ours - out_m.loss.item()),
                           passed=abs(ours - out_m.loss.item()) < 1e-5)
                print(json.dumps(dict(loss_check=chk)), flush=True); log.write(json.dumps(dict(loss_check=chk)) + '\n')
                json.dump(chk, open(os.path.join(out, 'loss_check.json'), 'w'))
            obj_tot += loss.item()
            ce_tot += ce[lab].sum().item()
            dyn_tot += ce[:, TGT.to(device)].sum().item()
            del out_m, ce, loss
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters()
                                                    if p.grad is not None])).item()
        acc['gn'].append(gn)
        opt.step()
        sched.step()
        step += 1
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['obj'] += obj_tot; acc['ce'] += ce_tot / lab_all.sum().item(); acc['dyn'] += dyn_tot / (HP['batch'] * 240); acc['n'] += 1
        if step % HP['log_every'] == 0 or step == args.steps:
            st = np.array(times[-HP['log_every']:])
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_objective=acc['obj'] / acc['n'],
                       train_ce_unweighted=acc['ce'] / acc['n'], train_ce_dyn=acc['dyn'] / acc['n'],
                       step_time=float(st.mean()), tokens_per_s=float(HP['batch'] * 511 / st.mean()),
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, epoch=step / data.spe,
                       grad_norm_mean=float(np.mean(acc['gn'])), grad_norm_max=float(np.max(acc['gn'])), grad_norm_last=gn,
                       lam_t=lam_t)
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
            if step > 500 and rec['train_ce_unweighted'] > 1.5 * best_ce:
                raise RuntimeError(f"DIVERGED at step {step}: train CE {rec['train_ce_unweighted']:.3f} > 1.5 x min {best_ce:.3f}")
            best_ce = min(best_ce, rec['train_ce_unweighted'])
            acc = dict(obj=0.0, ce=0.0, dyn=0.0, n=0, gn=[])
        if not math.isfinite(obj_tot) or not math.isfinite(gn):
            raise RuntimeError(f'NaN/non-finite loss or grad norm at step {step}')
        if step in save_at:
            save_ckpt(out, step, model, opt, sched)
            print(f'saved ckpt_{step}', flush=True)
    if args.profile:
        st = np.array(times[20:]) if len(times) > 40 else np.array(times)
        prof = dict(micro_batch=micro, grad_accum=HP['batch'] // micro, steps=len(times), step_time=float(st.mean()),
                    step_time_std=float(st.std()), tokens_per_s=float(HP['batch'] * 511 / st.mean()),
                    peak_mem_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    peak_mem_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                    hours_per_10k_steps=float(st.mean() * 10000 / 3600),
                    hours_full_100k_run=float(st.mean() * 100000 / 3600), gpu=torch.cuda.get_device_name(0))
        json.dump(prof, open(os.path.join(out, 'profile.json'), 'w'), indent=1)
        print(json.dumps(dict(profile=prof)), flush=True)


if __name__ == '__main__':
    main()
