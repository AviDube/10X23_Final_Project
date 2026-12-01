"""PILOT ONLY - gated attention, section 3 checks (all must pass before training).

Usage (from anywhere):  python pilot/gated/check_gated.py [--device cpu|cuda] [--speed]
  1. exact no-op at init: fixed dev batch (first 8 clips of the eval subset, true actions), fp32, eval mode:
     logits and built-in loss of the gated vs un-gated model (same build_model() init) agree within 1e-6 max-abs.
  2. gradients reach the gates: one backward (train mode, dropout seed 1_000_000) -> every layer's gate-weight grad norm > 0.
  3. first-batch checksum of the training data order (19384798).
  4. parameter counts: base, gates, total; optimizer group membership of gate weights / biases.
  5. (--speed, GPU) step time and peak memory over 200 training steps, micro 32 x 2, bf16 (written by train_gated.py --profile).
Writes pilot/gated/checks.json (merged across calls).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

G = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, G); sys.path.insert(0, os.path.dirname(G))
import train_pilot as TP  # noqa: E402
from gated_model import build_gated_model, gate_params  # noqa: E402
from train_pilot import build_model, build_optimizer, HP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cpu')
a = ap.parse_args()
TP.device = a.device
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out_p = os.path.join(G, 'checks.json')
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
res['label'] = 'PILOT ONLY - gated attention checks'

CACHE = os.path.join(TP.PILOT, 'cache')
files = [l.strip() for l in open(os.path.join(CACHE, 'dev_files.txt')) if l.strip()]
sub = np.sort(np.random.default_rng(0).choice(len(files), 1000, replace=False))[:8]
tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[sub].astype(np.int64)).to(a.device)
act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[sub]).to(a.device)
lab = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_labels.npy'))[sub].astype(np.int64)).to(a.device)

base = build_model().to(a.device).eval()
gated = build_gated_model().to(a.device).eval()
missing = [k for k in base.state_dict() if not torch.equal(base.state_dict()[k], gated.state_dict()[k])]
with torch.no_grad():
    ob = base(input_ids=tok, action=act, labels=lab)
    og = gated(input_ids=tok, action=act, labels=lab)
d_logit = (ob.logits.float() - og.logits.float()).abs().max().item()
d_loss = abs(ob.loss.item() - og.loss.item())
res['check1_noop'] = dict(device=a.device, dtype='fp32', n_clips=8, clips='first 8 of the 1,000-clip eval subset (default_rng(0))',
                          max_abs_logit_diff=d_logit, loss_base=ob.loss.item(), loss_gated=og.loss.item(), abs_loss_diff=d_loss,
                          base_params_identical=len(missing) == 0, passed=bool(d_logit <= 1e-6 and d_loss <= 1e-6 and not missing))
print(json.dumps(res['check1_noop']), flush=True)
del base

gated.train()
torch.manual_seed(HP['dropout_seed_base'])
gated(input_ids=tok, action=act, labels=lab).loss.backward()
gn = [layer.self_attn.attn_gate.weight.grad.norm().item() for layer in gated.llm.model.layers]
gb = [layer.self_attn.attn_gate.bias.grad.norm().item() for layer in gated.llm.model.layers]
res['check2_grads'] = dict(gate_weight_grad_norm_per_layer=gn, gate_bias_grad_norm_per_layer=gb, passed=bool(min(gn) > 0))
print(json.dumps(res['check2_grads']), flush=True)

n_traj = sum(1 for l in open(os.path.join(CACHE, 'train_files.txt')) if l.strip())
dd = type('D', (), {})(); dd.n_traj, dd.spe, dd._epoch, dd._order = n_traj, n_traj // HP['batch'], None, None
cs = int(TP.Data.batch_indices(dd, 0).sum())
res['check3_checksum'] = dict(first_batch_checksum=cs, passed=cs == 19384798)

opt, info = build_optimizer(gated)
gp = {id(p) for p in gate_params(gated)}
names = {id(p): n for n, p in gated.named_parameters()}
grp = {names[id(p)]: gi for gi, g in enumerate(opt.param_groups) for p in g['params'] if id(p) in gp}
n_gate = sum(p.numel() for p in gate_params(gated)); n_all = sum(p.numel() for p in gated.parameters())
res['check4_params'] = dict(base=n_all - n_gate, gates=n_gate, total=n_all, gate_frac_of_base=n_gate / (n_all - n_gate),
                            gate_weights_in_decay_group=all(grp[n] == 0 for n in grp if n.endswith('weight')),
                            gate_biases_in_no_decay_group=all(grp[n] == 1 for n in grp if n.endswith('bias')),
                            group_weight_decay=[g['weight_decay'] for g in opt.param_groups], opt_info=info)
res['check4_params']['passed'] = res['check4_params']['gate_weights_in_decay_group'] and res['check4_params']['gate_biases_in_no_decay_group']
res['versions'] = dict(torch=torch.__version__, transformers=__import__('transformers').__version__,
                       attn_impl=gated.llm.config._attn_implementation, attention_class=type(gated.llm.model.layers[0].self_attn).__name__)
print(json.dumps({k: res[k] for k in ('check3_checksum', 'check4_params', 'versions')}), flush=True)
json.dump(res, open(out_p, 'w'), indent=1)
