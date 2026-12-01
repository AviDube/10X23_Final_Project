"""Shared helpers for the frame-repetition diagnostic.

Not a script. Imported by the other files in diagnostics/. Run everything from
the repo root (iVideoGPT/) so that DATASET.yaml and pretrained_models/ resolve.
"""
import os
import random
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)  # EvalDataset reads 'DATASET.yaml' relative to cwd

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from ivideogpt.vq_model import CompressiveVQModel  # noqa: E402
from ivideogpt.transformer import HeadModelWithAction  # noqa: E402
from ivideogpt.data.simple_dataloader import EvalDataset  # noqa: E402

DIAG = os.path.join(REPO, 'diagnostics')
RESULTS = os.path.join(DIAG, 'results')
CKPT_COND = os.path.join(REPO, 'pretrained_models', 'ivideogpt-bair-64-act-cond')
CKPT_FREE = os.path.join(REPO, 'pretrained_models', 'ivideogpt-bair-64-act-free')
DEV_SPLIT = os.path.join(DIAG, 'dev_split.txt')

# BAIR settings from scripts/evaluation/bair-64-act-cond.sh
CONTEXT = 1
SEGMENT = 16
RES = 64
ACTION_DIM = 4
N_FUT = SEGMENT - CONTEXT          # 15 future frames
CTX_TOKENS = 256                   # 16x16 context grid
DYN = 16                           # 4x4 dynamics grid per future frame
BLOCK = DYN + 1                    # separator + 16 dynamics tokens
SEQ_LEN = CTX_TOKENS + N_FUT * BLOCK   # 511
PROMPT_LEN = CONTEXT * (CTX_TOKENS + 1)  # 257
MAX_NEW = BLOCK * N_FUT - 1        # 254
GEN_KWARGS = dict(do_sample=True, temperature=1.0, top_k=100, max_new_tokens=MAX_NEW)

device = 'cuda'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dyn_positions(f):
    """Sequence positions of the 16 dynamics tokens of future frame f (0..14)."""
    s = CTX_TOKENS + 1 + BLOCK * f
    return np.arange(s, s + DYN)


ALL_DYN_POS = np.stack([dyn_positions(f) for f in range(N_FUT)])  # [15, 16]
SEP_POS = np.array([CTX_TOKENS + BLOCK * f for f in range(N_FUT)])  # 256, 273, ...


def dyn_grid(tokens):
    """tokens [..., 511] -> dynamics tokens [..., 15, 16]."""
    return tokens[..., ALL_DYN_POS]


def load_tokenizer(path=CKPT_COND):
    tok = CompressiveVQModel.from_pretrained(path, subfolder='tokenizer', low_cpu_mem_usage=False).to(device).eval()
    assert tok.context_length == CONTEXT
    return tok


def load_cond_model(path=CKPT_COND):
    config = AutoConfig.from_pretrained(path, subfolder='transformer')
    llm = AutoModelForCausalLM.from_config(config)
    model = HeadModelWithAction(llm, action_dim=ACTION_DIM, prelude_tokens_num=(256 + 1) * CONTEXT - 1,
                                tokens_num_per_dyna=16, context=CONTEXT, segment_length=SEGMENT)
    model.load_state_dict(load_file(os.path.join(path, 'transformer', 'model.safetensors')), strict=True)
    return model.to(device).eval()


def load_free_model(path=CKPT_FREE):
    return AutoModelForCausalLM.from_pretrained(path, subfolder='transformer', low_cpu_mem_usage=False).to(device).eval()


def make_dataset(split):
    """Official EvalDataset (start=0, first 16 frames, aux1_image key, actions).

    split='test' uses the bair_test_dataset path from DATASET.yaml exactly as the
    official eval. split='dev' uses the same class with its file list replaced by
    diagnostics/dev_split.txt (held-out train trajectories), so windowing is identical.
    """
    ds = EvalDataset('bair_robot_pushing', segment_length=SEGMENT, image_size=RES, load_action=True)
    if split == 'dev':
        with open(DEV_SPLIT) as f:
            ds.filenames = [l.strip() for l in f if l.strip()]
        ds.size = len(ds.filenames)
    elif split != 'test':
        raise ValueError(split)
    return ds


def to_gif_frames(video):
    """video [T, C, H, W] in [0,1] -> list of uint8 HWC arrays."""
    v = (video.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    return list(v)
