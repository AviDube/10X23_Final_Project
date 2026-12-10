# Brief for the midterm proposal: steps 1–3 (SSIM and action-token CE, delta_shuf, reversed decoding order)

Written 2026-12-02. This brief is self-contained: it is meant for an agent drafting the midterm proposal that has not seen the experiments. All numbers are final unless marked otherwise.

- **Repo:** `/home/avid/gen_air/iVideoGPT`, on GitHub at AviDube/10X23_Final_Project. Steps 1–3 are not yet committed.
- **Prior results** (baseline reproduction, A′, ablations): `runs_full/results/writeup/RESULTS_SUMMARY.md`.

---

## 0. Background the proposal needs

- **Model:** iVideoGPT on BAIR robot pushing, 64×64 video.
  - A frozen tokenizer turns each clip into 511 tokens: 256 context tokens for frame 0, then 15 future frames.
  - Each future frame is one separator token followed by 16 "dynamics" tokens, a 4×4 grid decoded in raster order (top-left to bottom-right).
  - A transformer predicts the tokens autoregressively. The 4-D action enters as an embedding added at each frame's separator token.
- **Action gain g:** per token, g = L_free − L_cond. L_free is the cross-entropy (CE) of an action-free model and L_cond the CE of an action-conditioned model, both teacher-forced. g measures how much the action helps predict that token.
  - The **top-20% "action tokens"** are the 48 of the 240 future tokens per clip with the largest g under the official model pair.
- **Our models,** all trained by us for 100k steps:
  - Initialized from the official OXE action-free pretrained weights.
  - Settings: AdamW 1e-4, cosine schedule with 5k warmup, batch 64, bf16.
  - Data: the official augmentation, pre-computed as 6 augmented copies of the training set.
- **baseline_aug:** our reproduction of the official action-conditioned recipe. On the 256-clip test set it is statistically indistinguishable from the official checkpoint on PSNR, LPIPS and FVD.
- **A′:** a method we tested. It is action-focused loss weighting: each token's loss is multiplied by w = 1 + λ·max(0, g), with g from our own model.
- **Data splits:**
  - **Dev:** 2,163 clips held out from BAIR train; development decisions use dev only.
  - **Test:** the official 256-clip BAIR test set, used only for final comparisons.
- **Rows marked PILOT** are 10k-step feasibility runs. Never present them as method results.

---

## Step 1: missing metrics (SSIM, CE on action tokens)

**What was done:** SSIM, PSNR and LPIPS were computed from the saved generated videos, along with CE on the top-20% action tokens and on the rest. There was no new training or generation.
- **SSIM:** the repo's own formula (piqa, Gaussian window 11, σ 1.5), frames 1–15.
- **Rollouts:** one per clip, top-k 100, temperature 1.0, seed 0.
- **Checks:**
  - SSIM matches an independent implementation to within 3e-6.
  - Test FVDs reproduce the previously reported values exactly (80.3, 78.8, 81.0, 82.2, 85.7).

### Test set (256 clips)

| Model | CE top-20% ↓ | CE all ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| Official action-conditioned checkpoint | 2.150 | 2.083 | 21.64 | 0.857 | 0.0697 |
| **baseline_aug, 100k (ours)** | 2.509 | **2.068** | **21.72** | **0.858** | **0.0691** |
| A′, augmented, 100k | 2.460 | 2.126 | 21.23 | 0.847 | 0.0747 |
| A′, no augmentation, 100k | 3.358 | 2.687 | 21.01 | 0.844 | 0.0761 |

- **SSIM, baseline_aug vs official:** +0.001 [−0.004, +0.006], n.s. The reproduction holds on SSIM too.
- **SSIM, A′-aug vs baseline_aug:** −0.011 [−0.016, −0.006] on test and −0.006 [−0.008, −0.004] on dev. A′ is significantly worse.
- **Caution on CE top-20%:** these tokens are defined by the *official* model's g, which favors the official model. Compare our models with each other on this column, not with the official row.

## Step 2: delta_shuf, the mean action-sensitivity result

**Definition:** each clip is generated twice, with its true actions and with shuffled actions (a fixed derangement across clips). delta_shuf = metric(true) − metric(shuffled), per clip, then averaged with a 95% paired bootstrap CI (10,000 resamples).
- For LPIPS and FVD the sign is flipped, so that **positive always means the model uses the actions.**
- FVD is computed over the whole set, so it has no CI.

### Test set (256 clips)

| Model | Δshuf PSNR (dB) | Δshuf SSIM | Δshuf LPIPS | Δshuf FVD |
|---|---|---|---|---|
| Official checkpoint | 5.28 [4.99, 5.57] | 0.111 | 0.079 | 31.5 |
| **baseline_aug, 100k** | **5.30** [5.02, 5.59] | 0.111 | 0.079 | 31.8 |
| A′, augmented, 100k | 4.92 [4.63, 5.20] | 0.103 | 0.076 | 33.0 |
| A′, no augmentation, 100k | 4.68 [4.41, 4.96] | 0.100 | 0.075 | 27.4 |

### Dev set (1,000 clips)

| Model | Δshuf PSNR (dB) |
|---|---|
| PILOT baseline, 10k | 3.77 [3.64, 3.90] |
| baseline_aug, 100k | 4.99 [4.84, 5.13] |
| A′, augmented, 100k | 4.76 [4.62, 4.90] |
| Reversed-order model, 100k (step 3) | 5.05 |

### Paired differences

| Comparison | Δ of Δshuf PSNR [95% CI] |
|---|---|
| Test: baseline_aug − official | +0.02 [−0.20, +0.25] (n.s.) |
| Test: A′-aug − baseline_aug | **−0.38** [−0.61, −0.17] |
| Dev: A′-aug − baseline_aug | **−0.23** [−0.33, −0.12] |

### Takeaways for the proposal

1. **Every model relies heavily on the actions.** Shuffling them costs about 5 dB PSNR and about 0.10 SSIM.
2. **Our baseline matches the official checkpoint on action use,** not just on quality metrics.
3. **Action use grows with training:** dev Δshuf goes from 3.77 dB at 10k steps to 4.99 dB at 100k.
4. **A′ does not increase action use in pixel space; it lowers it.**
   - With shuffled actions both models score nearly the same (17.37 vs 17.41 dB on dev), so the drop comes from A′ producing worse video with the true actions.
   - This contrasts with token likelihood, where A′'s CE shuffled-action gap is slightly *larger* (0.815 vs 0.785).
   - **Key message:** more action sensitivity in token likelihood does not translate into better action-following rollouts.

---

## Step 3: does the action-gain map depend on decoding order? (reversed-order experiment)

**Motivation:** the official g map is heavily concentrated on the top row of each frame. Is that a property of the content (where motion happens), or of the decoding order (the top row is decoded first)?

**Method:** two new models were trained for 100k steps, identical to baseline_aug except for the order of each future frame's 16 tokens, which were **reversed** (bottom-right decoded first).
- `rev_cond`: action-conditioned.
- `rev_free`: action-free, using the official action-free recipe with 100k steps instead of 70k.
- The context tokens and the separators are unchanged, so the action input is unaffected.
- g was then measured per spatial cell and per decoding position on all 2,163 dev clips.
- **Checks:**
  - The reversal and un-reversal are verified at step 0.
  - The official pair is recomputed on the same cached tokens as every other model, so all maps use identical inputs. The official action-free CE reproduces the earlier cached values to within 6e-5.
  - The official g on these tokens correlates 0.996 with the original diagnostic g.

### Mean g by spatial cell (nats; rows = top to bottom of the image)

Official pair, raster order (first decoded = top-left):
```
0.90  0.75  0.62  0.33
0.18  0.21  0.19  0.15
0.12  0.11  0.10  0.08
0.06  0.07  0.06  0.05
```
Reversed pair (first decoded = bottom-right):
```
0.13  0.20  0.28  0.28
0.14  0.29  0.33  0.35
0.16  0.20  0.21  0.25
0.14  0.19  0.17  0.19
```

### Summary statistics

| | Official, raster | Reversed (ours) |
|---|---|---|
| Mean g | 0.248 | 0.218 |
| Max/min cell ratio | ≈ 18× | ≈ 2.7× |
| Share of g+ carried by top 20% of tokens per clip | 0.72 | 0.71 |
| Correlation with official map, by cell | 1 | −0.05 |
| Correlation with official map, by decoding position | 1 | −0.32 |
| Overlap of top-20% tokens with official (chance = 0.20) | 1 | 0.29 [0.28, 0.29] |

### Reversed model vs baseline_aug (1,000 dev clips, paired 95% CIs)

**CE:**

| Metric | rev_cond − baseline_aug |
|---|---|
| All tokens | +0.044 [+0.040, +0.049] (slightly worse) |
| Top-20% (official-g) tokens | −0.096 [−0.108, −0.084] |
| Remaining tokens | +0.079 [+0.074, +0.084] |

The CE shuffled-action gap is 0.987 for rev_cond, against 0.785 for baseline_aug.

**Generation** (no metric differs significantly):

| Metric | rev_cond − baseline_aug |
|---|---|
| PSNR | +0.08 [−0.04, +0.20] |
| SSIM | +0.001 [−0.001, +0.004] |
| LPIPS | −0.001 [−0.002, +0.001] |
| Δshuf PSNR | +0.07 [−0.06, +0.19] |

**FVD:**

| | rev_cond | baseline_aug |
|---|---|---|
| FVD, true actions | 30.96 | 31.44 |
| Δshuf FVD | 9.5 | 10.6 |

### Takeaways for the proposal

1. **The official top-row concentration is mostly a decoding-order effect.** When the top row is decoded last, its gain drops from about 0.65 to about 0.22 nats.
2. **The gain does not simply move to whatever is decoded first.** The first-decoded bottom row gets only 0.14–0.19, and the reversed map follows neither the official cells nor the official decoding positions.
3. **Under reversed order the gain is much flatter** and peaks in the upper-right/middle region.
   - The total and the per-clip concentration are about unchanged: mean 0.218 vs 0.248, and 71% vs 72% of g+ in the top 20%.
   - **So decoding order decides *where* the action information is absorbed, not *how much* there is.**
4. **Hypothesis, not tested:** in raster order the first-decoded row is where each frame commits to the motion, and later tokens copy it from already-decoded neighbors. Reversed order spreads the gain toward where the arm usually is.
5. **Practical consequence for token-weighting methods like A′:** "which tokens are action tokens" is not a fixed property of the video. It depends on the generation order. Any method that targets high-g tokens is targeting an order-dependent set.
6. **Reversed order changes token likelihood but not rollout quality.** CE is slightly worse and more action-sensitive, while generated video and Δshuf are unchanged.

### Caveats (state these in the proposal)

- **The comparison is not fully matched.** The raster reference is the official pair, which the authors trained on a different schedule (action-free 70k steps). A matched raster-order action-free model on our 100k schedule has not been trained yet (about 10 h on 2× RTX 5080). It is the natural next control.
- **The by-cell maps and CE use teacher forcing on dev only.** The test set was not used for step 3.
- **Generation metrics use 1 rollout per clip.** The paired CIs account for this, but per-clip values are noisy.

---

## Possible directions to propose (from these results)

- **The matched raster control** (above), to confirm takeaway 1 against an identically trained reference.
- **Order-aware or order-agnostic weighting:** compute g under the order actually used, or under several orders, before weighting tokens.
- **Decoding-order choice as a design variable:** does an order that puts action-relevant regions first improve action-following, measured by Δshuf rather than CE?
- **Close the CE-to-pixel gap:** steps 2 and 3 both show that larger CE action sensitivity does not yield better action-following rollouts. A rollout-level objective or metric may be needed.

## Source files

All paths are relative to `/home/avid/gen_air/iVideoGPT`.

**Step 1 + 2:**
- Report: `runs_full/results/ssim_shuf/REPORT.md`
- Numbers: `results.json`, `per_clip.npz`
- Script: `runs_full/scripts/eval_ssim_shuf.py`

**Step 3:**
- Report: `runs_full/results/rev/REPORT.md`
- Numbers: `rev_results_100000.json`
- Figure: `rev_heatmaps.png` (by-cell maps and gain vs decoding index)
- Scripts: `runs_full/scripts/train_rev.py`, `eval_rev.py`, `plot_rev.py`

**Earlier results:**
- `runs_full/results/writeup/RESULTS_SUMMARY.md`
- Figures: `fig1_dev_curves.png`, `fig2_test_vs_official.png`, `fig3_ablations.png`

---

## Addendum (2026-12-03): A′ controls, position-only and shuffled-gain

These are the controls the midterm feedback asked for. Both are 100k-step runs identical to A′-aug except for the g used in the weights w = 1 + λ·max(0, g). Full report: `runs_full/results/controls/REPORT.md`. The results are on dev, 1,000 clips, with paired 95% CIs.

| Model − baseline_aug | Δ CE top-20% | Δ CE rest | Δ CE all | Δ PSNR | Δ Δshuf PSNR |
|---|---|---|---|---|---|
| A′ (per-clip g) | −0.019 [−0.026, −0.011] | +0.099 [+0.095, +0.102] | +0.075 | −0.26 [−0.37, −0.16] | −0.23 [−0.33, −0.12] |
| Shuffled-gain (same weight values, random tokens) | +0.005 | −0.007 | −0.004 | −0.10 [−0.18, −0.02] | −0.09 [−0.18, −0.01] |
| Position-only (average weight per position, same for every clip) | −0.004 | +0.001 | +0.000 | +0.11 [+0.04, +0.19] | +0.11 [+0.03, +0.18] |

**Takeaways:**
- **A′'s quality drop and its small gain on the targeted tokens both come from the per-clip part of g.** Neither the weight distribution nor the average position pattern reproduces them.
- **Position-only is slightly the best on generation.** It is also slightly the most action-sensitive, with a CE shuffled-action gap of 0.826 against 0.785 for the baseline and 0.815 for A′. Single seed, so this is suggestive only.
- **R1 / A′ does not rely more on actions when generating.** Its CE gap is slightly larger (+0.030), but its pixel Δshuf is lower (−0.23 dB).
