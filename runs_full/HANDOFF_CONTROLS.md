# A′ controls: position-only and shuffled-gain (started 2026-12-02 21:04)

Both runs match `Aprime_aug_lam0.5` exactly: same trainer, data order, copies, seeds, λ = 1.7994786337588942 and normalization. Only the g in w = 1 + λ·max(0, g) is replaced. The code is `runs_full/scripts/train_control.py`, a wrapper around `train_aug.py`.

| Run | Machine | What it keeps | Log | Expected finish |
|---|---|---|---|---|
| `ctrl_shuffled_lam0.5` | 5090, tmux `ctrl_shuf` | the weight distribution only: the batch's g is permuted across all 64×240 tokens, seed 2,000,000 + step | `runs_full/logs/train_ctrl_shuffled.log` | ~06:55, 12-03 |
| `ctrl_position_lam0.5` | airstation 2× 5080, setsid | position only: per-position mean of max(0, g) (`runs_full/weights_control/gpos_plus.npy`), the same for every clip | airstation `runs_full/logs/train_ctrl_position.log` | ~06:50, 12-03 |

## Checks passed

- **Data level:**
  - The checksum is 19384798 for both runs.
  - Position-only gives identical rows with mean max(0, g) 0.2779, equal to A′'s.
  - Shuffled keeps the same set of values, with correlation −0.005 to their original positions.
- **Smoke tests (30 steps, single GPU and DDP):**
  - The loss check is within 8.6e-6.
  - The DDP objective matches the single-GPU objective (4.3653 vs 4.3657).
- **Live runs:** the checksum and loss checks pass. At step 150, unweighted train CE is 3.678 (shuffled), 3.674 (position-only) and 3.687 (A′).

## Not yet done

- **Evaluation:** use the same pipeline as A′-aug: dev CE (top-20%, rest, all), generation on 1,000 dev clips, PSNR, SSIM, LPIPS, delta_shuf and FVD, paired against `baseline_aug` and `Aprime_aug_lam0.5`.
- **Copy the airstation checkpoint here:** `ctrl_position` ckpt_100000 has to be pulled from the airstation first.
