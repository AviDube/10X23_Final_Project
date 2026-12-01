"""Full run, step 0.2: how often does sampling pick a DEAD dynamics code? (report only; sampling unchanged)

Usage (from anywhere):  python runs_full/scripts/dead_code_rate.py
Dead code = dynamics code with zero occurrences in the training cache (pilot/planB/code_counts_train.npy; 5,459 of 8,192).
Model: pilot/runs/baseline/ckpt_10000. 200 new dev rollouts = the first 200 clips of the pilot eval subset
(eval_pilot.eval_setup), true actions, official sampling (top-k 100, T 1.0), seed 0, batches of 100.
Writes runs_full/results/dead_code_rate.json: fraction of generated dynamics tokens that are dead, per future frame
(1..15) and overall; same for the real dev tokens of those clips; tokens outside the dynamics range are counted apart.
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'diagnostics')); sys.path.insert(0, os.path.join(ROOT, 'pilot'))
from eval_pilot import eval_setup, CACHE  # noqa: E402
from train_pilot import build_model, device  # noqa: E402
from common import REPO, ALL_DYN_POS, PROMPT_LEN, GEN_KWARGS, set_seed  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

counts = np.load(os.path.join(REPO, 'pilot', 'planB', 'code_counts_train.npy'))
dead = counts == 0
files, sub, perm, top = eval_setup()
gsub = sub[:200]
tok = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_tokens.npy'))[gsub].astype(np.int64)).to(device)
act = torch.from_numpy(np.load(os.path.join(CACHE, 'dev_actions.npy'))[gsub]).to(device)
model = build_model()
model.load_state_dict(load_file(os.path.join(REPO, 'pilot', 'runs', 'baseline', 'ckpt_10000', 'model.safetensors')), strict=True)
model.eval()
set_seed(0)
gens = []
with torch.no_grad():
    for i in range(0, 200, 100):
        gens.append(model.generate(tok[i:i + 100, :PROMPT_LEN], **GEN_KWARGS, pad_token_id=50256, action=act[i:i + 100]).cpu())
gen = torch.cat(gens).numpy()


def rates(seq):
    d = seq[:, ALL_DYN_POS]                                   # [N, 15, 16] vocab ids
    in_dyn = (d >= 8192) & (d < 16384)
    code = np.where(in_dyn, d - 8192, 0)
    isdead = in_dyn & dead[code]
    return dict(overall=float(isdead.mean()), per_frame=[float(x) for x in isdead.mean((0, 2))],
                frac_not_dynamics_id=float((~in_dyn).mean()), n_tokens=int(d.size),
                n_distinct_dead_codes=int(len(np.unique(code[isdead]))))


res = dict(label='FULL RUN step 0 (report only)', model='pilot/runs/baseline/ckpt_10000', n_clips=200,
           clips='first 200 of eval_pilot.eval_setup() subset (dev)', sampling=GEN_KWARGS, seed=0,
           n_dead_codes=int(dead.sum()), n_used_codes=int((~dead).sum()),
           generated=rates(gen), real_dev_tokens=rates(tok.cpu().numpy()),
           check_prompt_equal=bool((gen[:, :PROMPT_LEN] == tok.cpu().numpy()[:, :PROMPT_LEN]).all()))
os.makedirs(os.path.join(REPO, 'runs_full', 'results'), exist_ok=True)
json.dump(res, open(os.path.join(REPO, 'runs_full', 'results', 'dead_code_rate.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
