# Q4: reversed decoding order (started 2026-12-01 13:52)

**Question:** does the action-gain heat map (g = L_free − L_cond per token) depend on the order in which each frame's 16 tokens are decoded?

## Runs

| Run | Machine | Model | Speed | Expected finish |
|---|---|---|---|---|
| `runs_full/rev_cond` | 5090, tmux `rev_cond` | action-conditioned, reversed order (same as baseline_aug otherwise) | 0.343 s/step | ~23:30 |
| `runs_full/rev_free` (on the airstation) | 2× 5080 DDP, `setsid` | action-free, reversed order (official act-free recipe, 100k instead of 70k) | 0.348 s/step | ~23:45 |

- **Shared settings:** both runs start from the OXE action-free weights and use the augmented cache (K = 6), batch 64, learning rate 1e-4 with a cosine schedule and 5k warm-up, and 100k steps. The first-batch checksum is 19384798.
- **Code:** `runs_full/scripts/train_rev.py`. The reversal reverses the 16 dynamics positions of every future frame; the context and separator tokens stay in place. It is its own inverse.
- **Checks passed at step 0 on both machines:**
  - reversal correct;
  - context and separators unchanged;
  - un-reversing restores the original order;
  - labels match the tokens;
  - loss check, with a relative 1e-5 tolerance. The absolute 1e-5 limit failed by 4.9e-7 at the high step-0 loss of 4.59.
- **Pre-launch tests:**
  - a 30-step smoke test of each model;
  - a resume test from step 30.
- **Airstation launch:** the first attempt failed because `../venv/bin/torchrun` has a shebang copied from this machine. It was relaunched with `python -m torch.distributed.run`.

## Overnight chain

`runs_full/scripts/chain_rev.sh` runs in tmux `rev_chain`. Status is in `runs_full/logs/rev_chain.status`.

1. Wait for both `ckpt_100000/DONE` files. It stops if a training log is silent for more than 1 hour.
2. Pull `rev_free`'s model weights and logs. `train_state.pt` stays on the airstation.
3. When the 5090 has no python job: run `eval_rev.py --smoke 16`, then the full eval only if the smoke test passes. Results go to `runs_full/results/rev/`.

`eval_rev.py` was not run before the launch, because both GPUs are busy training. The chain's smoke test is its first run.

## eval_rev.py

- **g maps:** official raster pair; our baseline_aug with the official action-free model; reversed pair. Each is averaged by spatial cell, by frame and by decoding index.
- **Comparisons with the official map:** correlation, and overlap of the top-20% tokens.
- **rev_cond CE:** top-20%, rest and all, paired against baseline_aug.
- **Generation:** generated sequences are put back in raster order before decoding to pixels. Metrics are PSNR, SSIM, LPIPS, delta_shuf and FVD, paired against baseline_aug.
