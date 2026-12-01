"""FULL RUN on the AUGMENTED cache: baseline (or A') for the 100k schedule, 1 GPU or several (torchrun DDP).

Usage (from the repo root):
    python runs_full/scripts/train_aug.py --name baseline_aug --loss baseline --K 6 --micro 32           # 1 GPU
    torchrun --nproc_per_node 2 runs_full/scripts/train_aug.py --name baseline_aug --loss baseline --K 6 --micro 16
    ... --loss aprime --weights_dir runs_full/weights_aug --lam L                                          # A' (w on dynamics)
Everything as the pilot baseline / runs_full A' run (pilot/train_pilot.py UNCHANGED: build_model, build_optimizer, HP,
per_token_ce, TGT, data order Data.batch_indices) except the data: window `row` of step s, position b is read from
augmented copy k = default_rng([5, s]).integers(0, K, 64)[b] (runs_full/cache_aug/train_tokens_aug{k}.npy, official
default augmentation, see build_aug_cache.py). Labels = tokens with the 257 context positions -100 (as the cached labels).
Batch 64 = world x (64 / world) per rank, micro-batches of --micro, grads averaged by DDP; loss per rank =
sum(w * CE) / sum over the WHOLE 64-batch of w (x world, undoing DDP's average) -> identical objective to 1 GPU.
Dropout seed per rank: 1_000_000 + step * world + rank (== pilot for 1 GPU).
Checkpoints every 10k + 25k / 75k with optimizer, scheduler, sampler position, RNG; resume automatically.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'pilot'))
import train_pilot as TP  # noqa: E402
from train_pilot import build_model, build_optimizer, HP, per_token_ce, TGT  # noqa: E402
from transformers import get_scheduler  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

FULL = os.path.join(ROOT, 'runs_full')
SAVE_AT = set(range(10000, 100001, 10000)) | {25000, 75000}
CHECKSUM = 19384798


class AugData:
    def __init__(self, K, weights_dir=None):
        self.K = K
        self.tok = [np.load(os.path.join(os.environ.get('CACHE_AUG_DIR', os.path.join(FULL, 'cache_aug')), f'train_tokens_aug{k}.npy'), mmap_mode='r') for k in range(K)]
        self.actions = torch.from_numpy(np.load(os.path.join(ROOT, 'pilot', 'cache', 'train_actions.npy')))
        self.n_traj = sum(1 for l in open(os.path.join(ROOT, 'pilot', 'cache', 'train_files.txt')) if l.strip())
        assert all(len(t) == self.n_traj * 15 == len(self.actions) for t in self.tok)
        self.spe = self.n_traj // HP['batch']
        self._epoch, self._order = None, None
        self.g = [np.load(os.path.join(weights_dir, f'g_aug{k}.npy'), mmap_mode='r') for k in range(K)] if weights_dir else None

    def batch_indices(self, step):
        return TP.Data.batch_indices(self, step)                     # identical data order to every earlier run

    def copies(self, step):
        return np.random.default_rng([5, step]).integers(0, self.K, HP['batch'])

    def batch(self, step):
        idx, ks = self.batch_indices(step), self.copies(step)
        tok = torch.from_numpy(np.stack([self.tok[k][r] for k, r in zip(ks, idx)]).astype(np.int64))
        lab = tok.clone(); lab[:, :257] = -100
        g = torch.from_numpy(np.stack([self.g[k][r] for k, r in zip(ks, idx)]).astype(np.float32)) if self.g else None
        return idx, ks, tok, self.actions[idx], lab, g


def save_ckpt(out, step, model, opt, sched, data):
    d = os.path.join(out, f'ckpt_{step}')
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, 'model.safetensors'))
    e, j = divmod(step, data.spe)
    torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                    sampler=dict(kind='deterministic: rng([0, epoch]) order + rng([5, step]) copy choice', epoch=e, batch_in_epoch=j, K=data.K),
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state(),
                             python=random.getstate(), note='dropout reseeded every step: 1_000_000 + step * world + rank')),
               os.path.join(d, 'train_state.pt'))
    open(os.path.join(d, 'DONE'), 'w').close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--loss', choices=['baseline', 'aprime'], required=True)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--micro', type=int, default=32)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--weights_dir', default=None)
    ap.add_argument('--lam', type=float, default=None)
    a = ap.parse_args()
    world, rank, lrank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lrank)
    if world > 1:
        dist.init_process_group('nccl')
    per_rank = HP['batch'] // world
    assert per_rank % a.micro == 0 and (a.loss == 'baseline') == (a.weights_dir is None) == (a.lam is None)
    out = os.path.join(FULL, a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a') if rank == 0 else None

    def logw(rec):
        if rank == 0:
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()

    data = AugData(a.K, a.weights_dir)
    model = build_model()
    opt, opt_info = build_optimizer(model)
    sched = get_scheduler(HP['schedule'], optimizer=opt, num_warmup_steps=HP['warmup'], num_training_steps=HP['total_steps'])
    start = 0
    ckpts = sorted(int(d.split('_')[1]) for d in os.listdir(out) if d.startswith('ckpt_') and os.path.exists(os.path.join(out, d, 'DONE')))
    if ckpts:
        start = ckpts[-1]; d = os.path.join(out, f'ckpt_{start}')
        model.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=True)
        st = torch.load(os.path.join(d, 'train_state.pt'), map_location='cuda', weights_only=False)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        logw(dict(resumed_from=start))
    dmodel = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lrank]) if world > 1 else model
    logw(dict(meta=dict(label='FULL RUN on AUGMENTED cache', name=a.name, loss=a.loss, K=a.K, lam=a.lam, weights_dir=a.weights_dir,
                        world=world, per_rank=per_rank, micro=a.micro, grad_accum_per_rank=per_rank // a.micro, start_step=start,
                        steps=a.steps, save_at=sorted(SAVE_AT), hp=HP, opt=opt_info, torch=torch.__version__,
                        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        copy_rule='k = default_rng([5, step]).integers(0, K, 64)', dropout_seed='1_000_000 + step * world + rank')))
    model.train()
    acc = dict(obj=0.0, ce=0.0, n=0, gn=[])
    best_ce, t_last, times = float('inf'), time.time(), []
    step = start
    while step < a.steps:
        torch.manual_seed(HP['dropout_seed_base'] + step * world + rank)
        idx, ks, tok_all, act_all, lab_all, g_all = data.batch(step)
        if step < start + 3:
            logw(dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum()),
                                         copies_head=ks[:8].tolist(), copy_counts=np.bincount(ks, minlength=a.K).tolist())))
            if step == 0 and int(idx.sum()) != CHECKSUM:
                raise SystemExit(f'FATAL: first-batch checksum {int(idx.sum())} != {CHECKSUM}')
        labm = lab_all[:, 1:] != -100
        w_all = labm.float()
        if a.loss == 'aprime':
            w_all[:, TGT] = 1 + a.lam * g_all.clamp(min=0)
            w_all = w_all / w_all[labm].mean()
        denom = w_all.sum().item()
        sl0 = slice(rank * per_rank, (rank + 1) * per_rank)
        opt.zero_grad(set_to_none=True)
        obj_r, ce_r = 0.0, 0.0
        n_micro = per_rank // a.micro
        for mi in range(n_micro):
            s = slice(sl0.start + mi * a.micro, sl0.start + (mi + 1) * a.micro)
            tok, act, labels, w = tok_all[s].cuda(), act_all[s].cuda(), lab_all[s].cuda(), w_all[s].cuda()
            check = (step == start == 0 and mi == 0 and rank == 0)
            ctx = dmodel.no_sync() if (world > 1 and mi < n_micro - 1) else torch.enable_grad()
            with ctx:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o = dmodel(input_ids=tok, action=act, labels=labels if check else None)
                ce = per_token_ce(o.logits, labels[:, 1:])
                loss = (w * ce).sum() / denom
                (loss * world).backward()
            if check:
                lm = labels[:, 1:] != -100
                ours = ce[lm].double().mean().item()
                chk = dict(builtin_loss=o.loss.item(), our_unweighted_mean=ours, abs_diff=abs(ours - o.loss.item()),
                           passed=abs(ours - o.loss.item()) < 1e-5)
                logw(dict(loss_check=chk)); json.dump(chk, open(os.path.join(out, 'loss_check.json'), 'w'))
                if not chk['passed']:
                    raise SystemExit('FATAL: loss check failed')
            obj_r += loss.item(); ce_r += ce[labels[:, 1:] != -100].sum().item()
            del o, ce, loss
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None])).item()
        opt.step(); sched.step(); step += 1
        sums = torch.tensor([obj_r, ce_r], device='cuda', dtype=torch.float64)
        if world > 1:
            dist.all_reduce(sums)
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['obj'] += sums[0].item(); acc['ce'] += sums[1].item() / labm.sum().item(); acc['n'] += 1; acc['gn'].append(gn)
        if step % HP['log_every'] == 0 or step == a.steps:
            stt = np.array(times[-HP['log_every']:])
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_objective=acc['obj'] / acc['n'], train_ce_unweighted=acc['ce'] / acc['n'],
                       step_time=float(stt.mean()), peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, epoch=step / data.spe,
                       grad_norm_mean=float(np.mean(acc['gn'])), grad_norm_max=float(np.max(acc['gn'])), wall=time.strftime('%Y-%m-%d %H:%M:%S'))
            logw(rec)
            if step > 500 and rec['train_ce_unweighted'] > 1.5 * best_ce:
                raise RuntimeError(f"DIVERGED at step {step}")
            best_ce = min(best_ce, rec['train_ce_unweighted'])
            acc = dict(obj=0.0, ce=0.0, n=0, gn=[])
        if not math.isfinite(sums[0].item()) or not math.isfinite(gn):
            raise RuntimeError(f'NaN/non-finite at step {step}')
        if step in SAVE_AT and rank == 0:
            save_ckpt(out, step, model, opt, sched, data); print(f'saved ckpt_{step}', flush=True)
        if step in SAVE_AT and world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
