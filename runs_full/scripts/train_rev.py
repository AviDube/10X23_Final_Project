"""Q4 experiment (2026-12-01): REVERSED decoding order of the 16 dynamics tokens inside every future frame.

Question: does the action-gain heat map (g = L_free - L_cond per token position) depend on the decoding order?
Two models, both 100k steps on the augmented cache, both REVERSED:
    cond: action-conditioned, exactly as baseline_aug (train_aug.py --loss baseline): HeadModelWithAction, OXE
          act-free transformer loaded into model.llm, zero action layer
    free: action-free, as the official bair-64-act-free recipe (scripts/finetune/bair-64-act-free.sh): plain
          LlamaForCausalLM from configs/llama/config.json (vocab 16386, attention dropout 0.1), OXE act-free weights
          (strict), no actions. Official act-free used 70k steps; here 100k so both reversed models share one schedule.
Everything else is train_aug.py unchanged (AugData data order + copy choice, HP, optimizer groups, cosine 5k/100k,
batch 64, bf16 autocast, dropout seeds, checkpoints, resume, loss check), imported from it.

Reversal: sequence = 256 context tokens, then per future frame f (0..14): separator, 16 dynamics tokens (4x4 grid,
raster order). REV is a permutation of the 511 positions that reverses the 16 dynamics positions of every frame and
fixes the context and separator positions. Applied to tokens and labels of every batch, so the model reads and predicts
each frame's tokens bottom-right first. REV is its own inverse: generated sequences are put back in raster order with
seq[:, REV] before detokenising. Actions enter at the separator positions (HeadModelWithAction), unaffected.

Usage (repo root):
    python runs_full/scripts/train_rev.py --name rev_cond --model cond --micro 32                       # 5090
    torchrun --nproc_per_node 2 runs_full/scripts/train_rev.py --name rev_free --model free --micro 16  # 2x 5080
    --out_root DIR --steps N for smoke tests.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'runs_full', 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
import train_aug as TA  # noqa: E402
import train_pilot as TP  # noqa: E402
from train_pilot import build_model, build_optimizer, HP, per_token_ce  # noqa: E402
from common import ALL_DYN_POS, SEP_POS, SEQ_LEN  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, get_scheduler  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

REV = np.arange(SEQ_LEN)
for f in range(ALL_DYN_POS.shape[0]):
    REV[ALL_DYN_POS[f]] = ALL_DYN_POS[f][::-1]
assert (REV[REV] == np.arange(SEQ_LEN)).all() and (REV[:256] == np.arange(256)).all() and (REV[SEP_POS] == SEP_POS).all()
REV_T = torch.from_numpy(REV)


def build_free():
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(os.path.join(ROOT, 'configs', 'llama', 'config.json'))
    config.attention_dropout = HP['attn_drop']
    config.vocab_size = 16386
    llm = AutoModelForCausalLM.from_config(config)
    llm.load_state_dict(load_file(TP.OXE), strict=True)
    return llm.to('cuda')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--model', choices=['cond', 'free'], required=True)
    ap.add_argument('--K', type=int, default=6)
    ap.add_argument('--micro', type=int, default=32)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--out_root', default=os.path.join(ROOT, 'runs_full'))
    a = ap.parse_args()
    world, rank, lrank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lrank)
    if world > 1:
        dist.init_process_group('nccl')
    per_rank = HP['batch'] // world
    assert per_rank % a.micro == 0
    out = os.path.join(a.out_root, a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train_log.jsonl'), 'a') if rank == 0 else None

    def logw(rec):
        if rank == 0:
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()

    data = TA.AugData(a.K)
    model = build_model() if a.model == 'cond' else build_free()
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
    logw(dict(meta=dict(label='Q4 REVERSED decoding order (within each future frame), augmented cache', name=a.name, model=a.model,
                        order='reversed 16 dynamics tokens per frame; context + separators fixed', rev_head=REV[256:275].tolist(),
                        K=a.K, world=world, per_rank=per_rank, micro=a.micro, grad_accum_per_rank=per_rank // a.micro, start_step=start,
                        steps=a.steps, save_at=sorted(TA.SAVE_AT), hp=HP, opt=opt_info, torch=torch.__version__,
                        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        copy_rule='k = default_rng([5, step]).integers(0, K, 64)', dropout_seed='1_000_000 + step * world + rank')))
    model.train()
    acc = dict(ce=0.0, n=0, gn=[])
    best_ce, t_last, times = float('inf'), time.time(), []
    step = start
    while step < a.steps:
        torch.manual_seed(HP['dropout_seed_base'] + step * world + rank)
        idx, ks, tok_raster, act_all, lab_raster, _ = data.batch(step)
        tok_all, lab_all = tok_raster[:, REV_T], lab_raster[:, REV_T]
        if step < start + 3:
            logw(dict(first_batches=dict(step=step, window_idx_head=idx[:8].tolist(), checksum=int(idx.sum()),
                                         copies_head=ks[:8].tolist(), copy_counts=np.bincount(ks, minlength=a.K).tolist())))
            if step == 0 and int(idx.sum()) != TA.CHECKSUM:
                raise SystemExit(f'FATAL: first-batch checksum {int(idx.sum())} != {TA.CHECKSUM}')
            f0 = ALL_DYN_POS[0]
            rchk = dict(first_frame_reversed=bool((tok_all[:, f0] == tok_raster[:, f0[::-1].copy()]).all()),
                        context_and_separators_unchanged=bool((tok_all[:, :257] == tok_raster[:, :257]).all() and (tok_all[:, SEP_POS] == tok_raster[:, SEP_POS]).all()),
                        undo_restores_raster=bool((tok_all[:, REV_T] == tok_raster).all()),
                        labels_match_tokens=bool(((lab_all == tok_all) | (lab_all == -100)).all() and (lab_all[:, :257] == -100).all()))
            logw(dict(reversal_check=rchk))
            if not all(rchk.values()):
                raise SystemExit(f'FATAL: reversal check failed {rchk}')
        labm = lab_all[:, 1:] != -100
        denom = labm.sum().item()
        sl0 = slice(rank * per_rank, (rank + 1) * per_rank)
        opt.zero_grad(set_to_none=True)
        ce_r = 0.0
        n_micro = per_rank // a.micro
        for mi in range(n_micro):
            s = slice(sl0.start + mi * a.micro, sl0.start + (mi + 1) * a.micro)
            tok, act, labels = tok_all[s].cuda(), act_all[s].cuda(), lab_all[s].cuda()
            check = (step == start == 0 and mi == 0 and rank == 0)
            ctx = dmodel.no_sync() if (world > 1 and mi < n_micro - 1) else torch.enable_grad()
            with ctx:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    kw = dict(action=act) if a.model == 'cond' else {}
                    o = dmodel(input_ids=tok, labels=labels if check else None, **kw)
                ce = per_token_ce(o.logits, labels[:, 1:])
                loss = ce.sum() / denom
                (loss * world).backward()
            if check:
                lm = labels[:, 1:] != -100
                ours = ce[lm].double().mean().item()
                chk = dict(builtin_loss=o.loss.item(), our_mean=ours, abs_diff=abs(ours - o.loss.item()),
                           tolerance='relative 1e-5 (step-0 loss is ~4.6 here, so absolute 1e-5 is bf16-tight)',
                           passed=abs(ours - o.loss.item()) < 1e-5 * max(1.0, abs(o.loss.item())))
                logw(dict(loss_check=chk)); json.dump(chk, open(os.path.join(out, 'loss_check.json'), 'w'))
                if not chk['passed']:
                    raise SystemExit('FATAL: loss check failed')
            ce_r += ce[labels[:, 1:] != -100].sum().item()
            del o, ce, loss
        gn = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None])).item()
        opt.step(); sched.step(); step += 1
        sums = torch.tensor([ce_r], device='cuda', dtype=torch.float64)
        if world > 1:
            dist.all_reduce(sums)
        torch.cuda.synchronize()
        now = time.time(); times.append(now - t_last); t_last = now
        acc['ce'] += sums[0].item() / labm.sum().item(); acc['n'] += 1; acc['gn'].append(gn)
        if step % HP['log_every'] == 0 or step == a.steps:
            stt = np.array(times[-HP['log_every']:])
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_ce=acc['ce'] / acc['n'], step_time=float(stt.mean()),
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, epoch=step / data.spe,
                       grad_norm_mean=float(np.mean(acc['gn'])), grad_norm_max=float(np.max(acc['gn'])), wall=time.strftime('%Y-%m-%d %H:%M:%S'))
            logw(rec)
            if step > 500 and rec['train_ce'] > 1.5 * best_ce:
                raise RuntimeError(f'DIVERGED at step {step}')
            best_ce = min(best_ce, rec['train_ce'])
            acc = dict(ce=0.0, n=0, gn=[])
        if not math.isfinite(sums[0].item()) or not math.isfinite(gn):
            raise RuntimeError(f'NaN/non-finite at step {step}')
        if (step in TA.SAVE_AT or step == a.steps) and rank == 0:
            TA.save_ckpt(out, step, model, opt, sched, data); print(f'saved ckpt_{step}', flush=True)
        if (step in TA.SAVE_AT or step == a.steps) and world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
