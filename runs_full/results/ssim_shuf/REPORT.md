# SSIM, action-token CE and delta_shuf (2026-12-01)

Computed from the saved videos: no new generation, no new training. The script is `runs_full/scripts/eval_ssim_shuf.py`, the numbers are in `results.json`, and the per-clip arrays are in `per_clip.npz`. Rows marked PILOT are 10k-step feasibility checks, not method results.

## Definitions

- **Videos:** the saved rollouts, 1 per clip (top-k 100, T 1.0, seed 0), with the true actions and with shuffled actions (a fixed derangement, `default_rng(0)`).
  - Dev: 1,000 clips. Test: 256 clips.
  - Frames 1–15 are scored; frame 0 is the given context frame.
- **SSIM:** the same formula as the repo's evaluator (`piqa.SSIM`: Gaussian window 11, σ 1.5). Averaged over channels, pixels and frames.
- **delta_shuf:** per clip, the metric with true actions minus the metric with shuffled actions, so positive means the model uses the actions.
  - Δ PSNR = PSNR(true) − PSNR(shuf); Δ SSIM likewise.
  - Δ LPIPS = LPIPS(shuf) − LPIPS(true).
  - Δ FVD = FVD(shuf) − FVD(true). It is computed over the whole set, so it has no CI.
- **CE on action tokens:** CE on the 48 of 240 tokens per clip with the largest action gain (top 20%), as in the earlier reports.
- **CIs:** 95% paired bootstrap over clips, 10,000 resamples, seed 0.

## Checks

- **SSIM implementation:** it matches an independent 2-D NumPy/SciPy version to within 3e-6, and identical frames give exactly 1.
- **Video rounding:** PSNR recomputed from the uint8 videos is within 0.0035 dB per clip of the earlier float values, and 0.001 dB on average. LPIPS is within 0.0001.
- **FVD:** the test FVDs reproduce the reported values: 80.3, 78.8, 81.0, 82.2 and 85.7.

## Test set (256 clips)

| Model | CE top-20% ↓ | CE all ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δshuf PSNR | Δshuf SSIM | Δshuf LPIPS | Δshuf FVD |
|---|---|---|---|---|---|---|---|---|---|
| Official act-cond | 2.150 | 2.083 | 21.64 | 0.857 | 0.0697 | 5.28 [4.99, 5.57] | 0.111 | 0.079 | 31.5 |
| **baseline_aug 100k** | 2.509 | **2.068** | **21.72** | **0.858** | **0.0691** | **5.30** [5.02, 5.59] | 0.111 | 0.079 | 31.8 |
| A′-aug 100k | 2.460 | 2.126 | 21.23 | 0.847 | 0.0747 | 4.92 [4.63, 5.20] | 0.103 | 0.076 | 33.0 |
| A′-own, no aug, 100k | 3.358 | 2.687 | 21.01 | 0.844 | 0.0761 | 4.68 [4.41, 4.96] | 0.100 | 0.075 | 27.4 |
| PILOT baseline 10k | – | – | 20.51 | 0.834 | 0.0818 | 4.19 [3.93, 4.45] | 0.090 | 0.069 | 25.6 |

## Dev set (1,000 clips)

| Model | CE top-20% ↓ | CE all ↓ | CE shuf gap, all | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Δshuf PSNR | Δshuf SSIM | Δshuf LPIPS | Δshuf FVD |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline_aug 100k** | 2.578 | **1.984** | 0.785 | **22.39** | **0.861** | **0.0642** | **4.99** [4.84, 5.13] | 0.104 | 0.075 | 10.6 |
| A′-aug 100k | 2.559 | 2.059 | 0.815 | 22.13 | 0.854 | 0.0671 | 4.76 [4.62, 4.90] | 0.099 | 0.073 | 8.5 |
| A′-own, no aug, 100k | 3.392 | 2.509 | 1.242 | 21.96 | 0.851 | 0.0687 | 4.61 [4.47, 4.75] | 0.096 | 0.072 | 7.9 |
| PILOT baseline 10k | 2.894 | 2.153 | – | 21.12 | 0.835 | 0.0772 | 3.77 [3.64, 3.90] | 0.080 | 0.063 | – |
| PILOT label smoothing, distance | 2.873 | 2.186 | – | 21.14 | 0.835 | 0.0767 | 3.79 | 0.081 | 0.064 | – |
| PILOT label smoothing, uniform | 2.987 | 2.257 | – | 21.01 | 0.832 | 0.0787 | 3.64 | 0.077 | 0.062 | – |
| PILOT gated attention | 2.882 | 2.148 | 0.700 | 21.18 | 0.836 | 0.0763 | 3.82 | 0.081 | 0.064 | – |

Dev FVD uses 1,000 clips and test FVD uses 256, so their absolute FVD values are not comparable.

## Paired differences

All values are 95% CIs.

| Comparison | Δ SSIM | Δ of Δshuf PSNR | Δ of Δshuf SSIM | Δ of Δshuf LPIPS |
|---|---|---|---|---|
| Test: baseline_aug − official | +0.001 [−0.004, +0.006] | +0.02 [−0.20, +0.25] | −0.000 [−0.005, +0.005] | −0.001 [−0.003, +0.002] |
| Test: A′-aug − baseline_aug | **−0.011** [−0.016, −0.006] | **−0.38** [−0.61, −0.17] | **−0.008** [−0.013, −0.003] | −0.003 [−0.006, 0.000] |
| Dev: A′-aug − baseline_aug | **−0.006** [−0.008, −0.004] | **−0.23** [−0.33, −0.12] | **−0.005** [−0.008, −0.003] | **−0.002** [−0.003, −0.001] |
| Dev PILOT: gated − baseline | +0.002 [−0.000, +0.003] | +0.05 [−0.02, +0.12] | +0.002 [−0.000, +0.003] | +0.001 [−0.000, +0.002] |
| Dev PILOT: label smoothing, distance − baseline | +0.000 [−0.002, +0.002] | +0.02 [−0.06, +0.10] | +0.001 [−0.001, +0.003] | +0.001 [−0.000, +0.002] |
| Dev PILOT: label smoothing, uniform − baseline | **−0.002** [−0.004, −0.001] | **−0.13** [−0.21, −0.04] | **−0.003** [−0.005, −0.001] | **−0.002** [−0.003, −0.000] |

## What this says

- **Every model relies heavily on the actions.** Shuffling them costs about 5 dB PSNR and 0.10 SSIM at 100k steps.
- **Our baseline matches the official checkpoint on action use as well.** On test, Δshuf is 5.30 vs 5.28 dB, a difference of +0.02 [−0.20, +0.25]. SSIM also matches.
- **Action use grows with training.** Δshuf PSNR on dev rises from 3.77 dB at the 10k pilot to 4.99 dB at 100k.
- **A′ does not make the model use actions more in pixel space.** It has a lower Δshuf than the matched baseline, by −0.23 dB on dev and −0.38 dB on test.
  - The shuffled-action PSNR is almost the same for both models (17.37 vs 17.41 dB on dev).
  - So the drop comes from A′ generating worse video with the *true* actions, not from changes when actions are wrong.
  - This contrasts with CE: the CE shuffled-action gap is slightly *larger* for A′ (0.815 vs 0.785). A′ becomes more action-sensitive in token likelihood, but that does not translate into better action-following rollouts.
- **The pilots behave as before.**
  - Gated attention is slightly positive everywhere, but not significantly.
  - Distance-aware label smoothing has no effect.
  - Uniform label smoothing hurts, including Δshuf.
- **Caveats:**
  - 1 rollout per clip, so per-clip values include sampling noise; the paired CIs account for this.
  - Δshuf FVD is a set-level number from 256 or 1,000 clips and is noisy.
  - The top-20% tokens are defined by the official model's action gain, so CE top-20% favors the official model.
  - A′-own's large CE shuf gap comes with its much higher CE overall (overfitting without augmentation), so don't read it as stronger action use.
