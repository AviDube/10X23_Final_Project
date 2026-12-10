# A′ controls: position-only and shuffled-gain (dev, 1,000 clips, 100k steps; 2026-12-03)

**Question:** A′ up-weights each token's loss by w = 1 + λ·max(0, g), where g is the action gain from our own model. What do these weights capture? There are three candidates:
1. how large the weights are (their distribution);
2. where the high-gain tokens are on average (position);
3. which specific tokens of each clip need the action (per-clip information).

**Setup:** both controls are identical to A′-aug (`Aprime_aug_lam0.5`): same trainer, data order, augmented copies, seeds, λ = 1.80 and normalization. Only g is replaced.
- **Shuffled-gain:** each batch's g values are randomly permuted across all of its 64×240 tokens. This keeps (1) and removes (2) and (3).
- **Position-only:** every clip gets the per-position mean of max(0, g), averaged over all training windows. This keeps (2) and A′'s mean weight per position, and removes (3).

**Methods:**
- **Scripts:**
  - training: `runs_full/scripts/train_control.py`;
  - evaluation: `eval_full.py` (via `eval_controls.py`);
  - comparison: `compare_controls.py`, with numbers in `results.json` and `per_clip.npz`.
- **Metrics:** CE is teacher-forced. Generation uses 1 rollout per clip (top-k 100, T 1.0, seed 0), with true and with shuffled actions.
- **CIs:** 95% paired bootstrap over clips.
- **Check:** recomputing baseline_aug's metrics from its saved videos reproduces the earlier numbers exactly.

## Results

| Model | CE top-20% ↓ | CE rest ↓ | CE all ↓ | CE shuf gap ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δshuf PSNR ↑ | FVD ↓ | Δshuf FVD ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_aug | 2.578 | 1.836 | 1.984 | 0.785 | 22.39 | 0.861 | 0.0642 | 4.99 | 31.4 | 10.6 |
| A′ (per-clip g) | **2.559** | 1.935 | 2.059 | 0.815 | 22.13 | 0.854 | 0.0671 | 4.76 | 31.6 | 8.5 |
| Shuffled-gain | 2.583 | **1.829** | **1.980** | 0.739 | 22.29 | 0.858 | 0.0653 | 4.89 | **30.9** | 8.4 |
| Position-only | 2.574 | 1.837 | 1.984 | **0.826** | **22.50** | **0.863** | **0.0632** | **5.09** | 31.8 | 10.4 |

### Paired differences against baseline_aug (95% CI)

| Model − baseline_aug | Δ CE top-20% | Δ CE rest | Δ CE all | Δ CE shuf gap | Δ PSNR | Δ SSIM | Δ Δshuf PSNR |
|---|---|---|---|---|---|---|---|
| A′ | **−0.019** [−0.026, −0.011] | **+0.099** [+0.095, +0.102] | **+0.075** | **+0.030** | **−0.26** [−0.37, −0.16] | **−0.006** | **−0.23** [−0.33, −0.12] |
| Shuffled-gain | +0.005 [+0.001, +0.009] | −0.007 [−0.009, −0.005] | −0.004 | **−0.046** | −0.10 [−0.18, −0.02] | −0.002 | −0.09 [−0.18, −0.01] |
| Position-only | −0.004 [−0.008, −0.000] | +0.001 [−0.000, +0.003] | +0.000 (n.s.) | **+0.042** | **+0.11** [+0.04, +0.19] | +0.002 | **+0.11** [+0.03, +0.18] |

### Paired differences against A′ (95% CI)

| Model − A′ | Δ CE all | Δ PSNR | Δ Δshuf PSNR |
|---|---|---|---|
| Shuffled-gain | −0.079 [−0.082, −0.077] | +0.16 [+0.06, +0.26] | +0.13 [+0.03, +0.24] |
| Position-only | −0.075 [−0.078, −0.072] | **+0.37** [+0.27, +0.48] | **+0.33** [+0.23, +0.44] |

## What this says

1. **A′'s quality drop comes from the per-clip part of g.** Neither the weight distribution (shuffled) nor the average position pattern (position-only) reproduces it.
   - Both controls stay close to the baseline on CE, while A′ is +0.075 nats worse overall and +0.099 on the non-targeted tokens.
   - Only A′ loses about 0.26 dB PSNR.
2. **A′'s small gain on the high-gain tokens is also per-clip.** Position-only gets only −0.004 of A′'s −0.019 top-20% improvement, and shuffled-gain gets none (+0.005).
3. **Position-only is the best of all four on generation.** It matches baseline CE (+0.000), and is slightly better on PSNR (+0.11 dB), SSIM, LPIPS and Δshuf (+0.11 dB). It also has the largest CE shuffled-action gap (0.826).
   - Emphasizing the early-decoded top-row tokens on average, which is mostly where the action information enters in raster order, helps a little. Doing it per clip hurts.
   - The effects are small and come from a single training seed, so treat this as suggestive.
4. **Does A′ (R1) rely more on actions? Not in what it generates.**
   - Its CE shuffled-action gap is slightly larger (+0.030), but its pixel Δshuf is lower (−0.23 dB) and its Δshuf FVD is lower (8.5 vs 10.6).
   - The only run where both CE and pixel action-sensitivity go up is position-only.
5. **Shuffled-gain is roughly a baseline with noise added to the weights.** It is neutral on CE, very slightly worse on PSNR and Δshuf, and has a smaller CE shuffle gap. So random reweighting is not what produces A′'s effects either.
- **Interpretation (not tested):**
  - Per-clip g is high on tokens that are hard for the action-free model, many of which stay hard even with the action. Up-weighting them per clip shifts model capacity toward hard, noisy targets, which costs the other 80% of tokens and makes rollouts worse.
  - Averaging over clips (position-only) keeps the useful emphasis on where actions enter without chasing per-clip noise.

## Caveats

- **Single training seed per arm, dev only.** The test set was not used for these controls.
- **Generation uses one rollout per clip.**
- **The top-20% split is defined by the official model's g,** as in all earlier reports.
- **Multiple comparisons:** several of the CIs (PSNR, Δshuf, ±0.1 dB) only just exclude zero. The big effects are A′'s CE-rest cost and PSNR loss, and those are clear.
