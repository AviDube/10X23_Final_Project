"""Sanity checks 1-4: GPU, tokenizer hashes, token layout, reconstruction GIFs.

Usage (from iVideoGPT/):  python diagnostics/check_setup.py
Writes diagnostics/results/sanity/setup_checks.json and recon_clip{0,1}.gif
(left = real frames, right = detokenized ground-truth tokens).
"""
import hashlib
import json
import os

import imageio
import numpy as np
import torch

from common import (CKPT_COND, CKPT_FREE, RESULTS, SEP_POS, ALL_DYN_POS, SEQ_LEN, CONTEXT,
                    load_tokenizer, make_dataset, set_seed, to_gif_frames, device)

EXPECTED_SHA = 'f29ac860b2ab88552d504d94e1aac0c39dcee45ea90856a7f44dc1a7e46dd1ec'
out_dir = os.path.join(RESULTS, 'sanity')
os.makedirs(out_dir, exist_ok=True)
checks = {}

# 1. GPU
torch.zeros(1).cuda()
checks['gpu'] = dict(passed=True, torch=torch.__version__, cuda=torch.version.cuda,
                     device=torch.cuda.get_device_name(0))
print('[1] GPU', checks['gpu'])

# 2. tokenizer hashes
hashes = {}
for p in (CKPT_COND, CKPT_FREE):
    h = hashlib.sha256()
    with open(os.path.join(p, 'tokenizer', 'diffusion_pytorch_model.safetensors'), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    hashes[os.path.basename(p)] = h.hexdigest()
checks['tokenizer_hash'] = dict(passed=all(v == EXPECTED_SHA for v in hashes.values()), hashes=hashes)
print('[2] hashes', checks['tokenizer_hash'])
assert checks['tokenizer_hash']['passed'], 'tokenizer hash mismatch: stop and report'

# 3. token layout
set_seed(0)
tok = load_tokenizer()
ds = make_dataset('test')
video, action = ds[0]
with torch.no_grad():
    tokens, labels = tok.tokenize(video.unsqueeze(0).to(device), CONTEXT)
t, l = tokens[0].cpu().numpy(), labels[0].cpu().numpy()
sep = np.where(t == 16385)[0]
ctx_ids, dyn_ids = t[:256], t[ALL_DYN_POS.ravel()]
layout = dict(
    seq_len=int(t.shape[0]), expected_seq_len=SEQ_LEN,
    separator_positions=sep.tolist(), expected_separator_positions=SEP_POS.tolist(),
    context_id_range=[int(ctx_ids.min()), int(ctx_ids.max())],
    dynamics_id_range=[int(dyn_ids.min()), int(dyn_ids.max())],
    other_special_ids=sorted(set(t.tolist()) & {16384}),
    label_minus100_positions=[int(np.where(l == -100)[0].min()), int(np.where(l == -100)[0].max())],
    separators_with_loss=[int(p) for p in sep if l[p] != -100],
    labels_equal_tokens_after_256=bool((l[257:] == t[257:]).all()),
    video_shape=list(video.shape), video_range=[float(video.min()), float(video.max())],
    action_shape=list(action.shape),
)
layout['passed'] = bool(
    layout['seq_len'] == SEQ_LEN and sep.tolist() == SEP_POS.tolist()
    and 0 <= ctx_ids.min() and ctx_ids.max() < 8192
    and 8192 <= dyn_ids.min() and dyn_ids.max() < 16384)
checks['token_layout'] = layout
print('[3] layout', json.dumps(layout, indent=1))

# 4. reconstruction GIFs for 2 clips
mse = []
for i in range(2):
    video, _ = ds[i]
    v = video.unsqueeze(0).to(device)
    with torch.no_grad():
        tk, _ = tok.tokenize(v, CONTEXT)
        rec = tok.detokenize(tk, CONTEXT).clamp(0, 1)
    mse.append(float(((rec - v) ** 2).mean()))
    frames = [np.concatenate([a, b], axis=1) for a, b in zip(to_gif_frames(video), to_gif_frames(rec[0]))]
    imageio.mimsave(os.path.join(out_dir, f'recon_clip{i}.gif'), frames, fps=4, loop=0)
checks['reconstruction'] = dict(mse=mse, psnr=[float(-10 * np.log10(m)) for m in mse],
                                gifs=['recon_clip0.gif', 'recon_clip1.gif'],
                                note='pass/fail judged visually; PSNR given for reference')
print('[4] recon', checks['reconstruction'])

json.dump(checks, open(os.path.join(out_dir, 'setup_checks.json'), 'w'), indent=1)
