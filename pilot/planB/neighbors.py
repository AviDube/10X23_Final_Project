"""PILOT ONLY - Plan B step 3.1: codebook neighbours of every dynamics code.

Usage (from anywhere):  python pilot/planB/neighbors.py
Distance: the dynamics quantizer (diffusers VectorQuantizer, used by CompressiveVQModel) picks codes with
torch.argmin(torch.cdist(z, E)) = plain Euclidean L2 on the raw, unnormalised codebook, so we use squared L2.
Writes pilot/planB/neighbors.pt: nbr [8192, 32] int64 (excluding self, nearest first), d2 [8192, 32] float32,
pi [8192, 32] float32, tau, and pilot/planB/neighbors.json (summary).
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'diagnostics'))
from common import REPO, load_tokenizer, device  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False
K, TAU_RANK = 32, 10
E = load_tokenizer().dynamics_quantize.embedding.weight.detach().double().to(device)       # [8192, D]
d2 = torch.cdist(E, E).pow(2)                                                             # fp64, exact
d2.fill_diagonal_(float('inf'))
d2k, nbr = d2.topk(K, dim=1, largest=False)                                               # nearest first
tau = d2k[:, TAU_RANK - 1].mean().item()
pi = torch.softmax(-d2k / tau, dim=1)
neff = torch.exp(-(pi * pi.clamp_min(1e-30).log()).sum(1)).cpu().numpy()
n_dup = int((d2k[:, 0] == 0).sum())
summ = dict(label='PILOT ONLY', distance='squared L2 on raw dynamics codebook (quantizer uses torch.cdist L2 argmin, no normalisation)',
            n_codes=int(E.shape[0]), dim=int(E.shape[1]), K=K, tau_def=f'mean squared distance to {TAU_RANK}th-nearest neighbour',
            tau=tau, d2_nn1_median=float(d2k[:, 0].median()), d2_nn10_median=float(d2k[:, 9].median()),
            d2_nn32_median=float(d2k[:, -1].median()), d2_random_pair_median=float(d2[d2.isfinite()].median()),
            n_codes_with_exact_duplicate=n_dup,
            neff=dict(median=float(np.median(neff)), p10=float(np.percentile(neff, 10)), p90=float(np.percentile(neff, 90)),
                      min=float(neff.min()), max=float(neff.max())),
            pi_top1_median=float(pi[:, 0].median()))
summ['neff_flag'] = (summ['neff']['median'] < 2 or summ['neff']['median'] > 25)
torch.save(dict(nbr=nbr.cpu(), d2=d2k.float().cpu(), pi=pi.float().cpu(), tau=tau, K=K), os.path.join(REPO, 'pilot', 'planB', 'neighbors.pt'))
json.dump(summ, open(os.path.join(REPO, 'pilot', 'planB', 'neighbors.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
