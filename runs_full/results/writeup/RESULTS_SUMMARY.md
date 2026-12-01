# iVideoGPT on BAIR: baseline reproduction and ablations so far

*Status 2026-11-19. Everything below is on BAIR robot pushing, 64×64, with the iVideoGPT action-conditioned setup.*

## TL;DR

- **We reproduce the official action-conditioned checkpoint.** Our baseline is trained from the official action-free pretrained weights for 100k steps with the official augmentation. On the 256-clip BAIR test set it is indistinguishable from the official checkpoint on PSNR, LPIPS and FVD, and very slightly better on CE (−0.015 nats).
- **Augmentation is essential.** Without it, dev CE starts rising after about 25k steps (overfitting). With it, CE keeps improving to 100k.
- **None of the changes we tried beats the matched baseline overall.** Action-focused loss weighting (A′) does lower loss on the action-dependent tokens it targets. It pays for this on the other 80% of tokens and loses about 0.3–0.5 dB PSNR. Label smoothing doesn't help. Gated attention is the only change that is slightly better everywhere, but the gain is very small (−0.005 nats) and it was only run as a 10k-step pilot.

## Setup

- **Model:** the official iVideoGPT BAIR transformer (138 M parameters), initialised from the official action-free checkpoint, with the official tokenizer.
- **Training:** AdamW 1e-4, cosine schedule with 5k warm-up, batch 64, 100k steps.
- **Augmentation:** the official default (random resized crop 0.8–1.0, colour jitter ±10%, hue ±0.05). We pre-tokenised 6 fixed augmented copies of every training window; each sample reads a random copy.
- **Data:** 95% of the training trajectories for training. The other 5% (2,163 trajectories) is a dev split, used for every decision; 1,000 dev clips are evaluated. The official test set (256 clips) was used only for the final comparisons and never for tuning.
- **Metrics:**
  - teacher-forced cross-entropy (CE) on the 240 dynamics tokens per clip;
  - generation with 1 rollout per clip (top-k 100, T 1.0, seed 0): PSNR, LPIPS (VGG) and FVD (I3D);
  - "top-20% action tokens": per clip, the 48 tokens whose loss depends most on the action, measured by the official checkpoints (evaluation only).
- **CIs:** 95% paired bootstrap over clips, 10,000 resamples, seed 0.

## 1. Baseline reproduction

![Dev CE over training](fig1_dev_curves.png)

*Figure 1.* Dev CE (1,000 clips) at 25k–100k steps. The green run has no augmentation: its dev CE bottoms out at 25k and then rises while train CE keeps falling. With augmentation, both the baseline (blue) and A′ (orange) improve monotonically.

![Test set vs official](fig2_test_vs_official.png)

*Figure 2.* Test set, as the difference from the official action-conditioned checkpoint (0 = same as official; bars are 95% CIs).

| Test set, 256 clips | CE all ↓ | PSNR ↑ | LPIPS ↓ | FVD ↓ |
|---|---|---|---|---|
| Official action-conditioned checkpoint | 2.083 | 21.64 | 0.0696 | 80.3 |
| **Our baseline, augmented, 100k** | **2.068** | **21.72** | **0.0691** | **78.8** |
| A′, augmented, 100k | 2.126 | 21.24 | 0.0746 | 81.0 |
| A′, no augmentation, 100k | 2.687 | 21.01 | 0.0761 | 82.2 |

**Baseline − official:**
- CE −0.015 [−0.025, −0.005]
- PSNR +0.08 [−0.14, +0.30]
- LPIPS −0.0006 [−0.0030, +0.0019]
- FVD −1.5 [−9.4, +5.9]

The fair reading is "matches", not "beats". FVD on 256 clips is noisy, so compare the paired differences rather than absolute values.

## 2. Ablations

![Ablations](fig3_ablations.png)

*Figure 3.* Every change tried so far, each as the difference from its own matched baseline: same initialisation, data order, seeds and evaluation clips. Points are means and bars are 95% CIs; most CE CIs are narrower than the dots.
- **Grey rows** are 10k-step **pilots** on the un-augmented cache. They are feasibility checks, not final results.
- **Blue rows** are the full 100k-step augmented runs, on dev and on test.
- **PSNR** comes from 200 generated clips for the first five rows and 1,000 for the rest; there is none for the own-g 10k pilot.

| Change (vs matched baseline) | Steps | Δ CE top-20% | Δ CE rest | Δ CE all | Δ PSNR (dB) |
|---|---|---|---|---|---|
| A′ loss weighting, official g, λ = 2.26 | 10k pilot | **−0.138** | +0.137 | +0.082 | −0.20 (n.s.) |
| A′, official g, λ/2 | 10k pilot | **−0.116** | +0.080 | +0.040 | −0.12 (n.s.) |
| A′, official g, λ/2, unnormalised | 10k pilot | **−0.117** | +0.080 | +0.041 | −0.11 (n.s.) |
| A′, official g, λ/2 annealed to 0 | 10k pilot | −0.007 | +0.011 | +0.007 | +0.01 (n.s.) |
| Control: shuffled weights, λ = 2.26 | 10k pilot | +0.036 | +0.027 | +0.029 | −0.11 (n.s.) |
| A′, own g (from our 10k baseline), λ/2 | 10k pilot | +0.065 | +0.132 | +0.119 | – |
| Label smoothing, distance-aware in codebook space | 10k pilot | −0.022 | +0.047 | +0.033 | +0.02 (n.s.) |
| Label smoothing, uniform | 10k pilot | +0.093 | +0.107 | +0.104 | −0.11 |
| Gated attention (per-layer sigmoid output gate) | 10k pilot | −0.012 | −0.003 | **−0.005** | +0.06 (n.s.) |
| **A′, own g, λ/2, augmented: dev** | **100k** | **−0.019** | +0.099 | +0.075 | **−0.26** |
| **A′, own g, λ/2, augmented: test** | **100k** | **−0.048** | +0.086 | +0.059 | **−0.48** |

Values are CE in nats; lower CE is better. Every CE difference is significant; "n.s." marks PSNR CIs that include 0. All CIs are in `ablations.json`.

**What the ablations say:**
- **A′ (action-focused loss weighting).** Each token's loss is up-weighted by w = 1 + λ·max(0, g). Here g = L_free − L_own is how much easier the token becomes when the model sees the action.
  - It reliably lowers CE on the action-dependent tokens. The shuffled-weights control shows the gain comes from *which* tokens are weighted.
  - The cost on the other tokens is as large as the gain, and generation gets worse. Smaller λ and annealing shrink both the gain and the cost together.
  - With weights from our own model instead of the official ones, the targeted gain at 10k disappears. At 100k with augmentation it is small (−0.02 dev, −0.05 test), and PSNR drops significantly.
- **Label smoothing** over codebook neighbours hurts CE everywhere. That's partly by construction, since smoothing trains toward a softer target. It doesn't change generation.
- **Gated attention** is the only change that is better on every CE slice. It costs +5% step time and +7 M parameters. It hasn't been tested at 100k or with augmentation, where the baseline itself improved far more than any ablation.

## Caveats

- **The top-20% split favours the official model.** It is defined by the official checkpoints' own losses, so the official model's large advantage on the top 20% (+0.36 nats vs our baseline) is partly by construction. Overall CE, PSNR, LPIPS and FVD are unaffected.
- **The pilots are not comparable to the full runs.** They are 10k steps on an un-augmented cache, and their absolute numbers are lower than those of the 100k runs.
- **Our 6 fixed augmented copies** are a cheaper approximation of the official fresh-per-read augmentation.

## Reproducibility

- **Versions:** torch 2.11.0+cu128, transformers 4.38.2, lpips 0.1.4 (VGG).
- **Seeds:** data order `default_rng([0, epoch])`; dropout `manual_seed(1e6 + step)`; augmented-copy choice `default_rng([5, step])`; generation, evaluation subset and bootstrap all seed 0.
- **Checks:** every run's first batch has checksum 19384798.
- **Hardware:** 1× RTX 5090 (0.34 s/step, about 9.6 h per 100k run) and 2× RTX 5080 with DDP (0.36 s/step).
- **Files:**
  - code: `runs_full/scripts/`, `pilot/`
  - detailed reports: `runs_full/results/FULL_RUN_REPORT.md`, `pilot/results/PILOT_REPORT.md`
  - figures, made by `runs_full/scripts/make_writeup_figs.py`: `runs_full/results/writeup/`
