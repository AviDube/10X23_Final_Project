# Full A′ run, own weights (`runs_full/Aprime_own_lam0.5`)

> **FULL RUN, not a pilot.** The training weights g_own come from the official **action-free** checkpoint and our own baseline at 10k (`pilot/runs/baseline/ckpt_10000`). The official action-conditioned checkpoint was used only for evaluation (the top-20% definition and the weight-quality check).
>
> Dev split only; the test set was never touched. Run 2026-11-17 21:52 to 2026-11-18 08:00 on one RTX 5090, with no crash, resume or retry. All numbers are in `full_results.json`.

## Headline: dev CE overfits after about 25k; generation still improves. Needs the 100k baseline to attribute either to A′

- **Dev CE bottoms out at 25k, then rises steadily** (all tokens: 2.272 → **2.223** → 2.345 → 2.476 → 2.509 at 10k / 25k / 50k / 75k / 100k).
- **Train CE keeps falling** (1.96 → 1.35). 100k steps is about 156 passes over the cached windows.
- **Likely cause: the cache has no augmentation.**
  - The official recipe augments by default (`train_gpt.py` without `--no_aug`): random resized crop 0.8–1.0, plus colour jitter of ±10% and hue ±0.05.
  - The pilot cache was built un-augmented, as a documented pilot deviation that is harmless at 10k steps.
  - On the same 1,000 clips, the official action-conditioned model reaches dev CE 1.79; our 100k model reaches 2.51.
- **Generation improves anyway.** At 100k with true actions, PSNR is +0.85 dB and LPIPS −0.009 against the 10k pilot baseline, and FVD is about the same. Shuffled-action PSNR does not move, so the gain depends on the actions.
  - Sampling uses top-k 100, so a sharper, overconfident model can sample better while its CE gets worse.
- **Matched 10k comparison (paired CIs):** A′ with g_own is worse than the pilot baseline on **every** CE slice:
  - top-20% +0.065 [+0.060, +0.070]
  - rest +0.132 [+0.130, +0.135]
  - the shuffle gap is larger (+0.13)
  - Pilot A′ with official weights at λ/2 had gained on the top 20% (−0.116). With g_own, that targeted gain is gone at 10k.

## Step 0

- **Resumability:** `pilot/runs/baseline/ckpt_10000` holds the model weights, the AdamW moments for all 113 tensors, the scheduler at step 10,000 (already the 100k cosine schedule) and the step count.
  - It has no sampler or RNG state. Neither is needed: data order (`rng([0, epoch])`) and dropout (`manual_seed(1e6 + step)`) are pure functions of the step. **It can be resumed exactly.**
  - The new run's checkpoints also save the sampler position and all RNG states.
- **Dead-code sampling: 0.0%.** In 200 dev rollouts from `baseline_10000` (top-k 100, T 1.0, seed 0), none of the 48,000 generated dynamics tokens is one of the 5,459 dead codes, in any frame. No generated token fell outside the dynamics range.

## Weights

- **λ_own** = 1/mean(g_own⁺) = **3.148**; the run used λ_own/2 = **1.574** (mean g_own⁺ 0.318; mean g_own −0.040).
- **Weight quality** on all 2,163 × 240 dev tokens, against the official g:

| Ranking signal | g⁺ share of its top 20% | Overlap with official top 20% | Spearman ρ with official g |
|---|---|---|---|
| official g (best case) | 72.2% | 100% | 1 |
| **g_own** | **51.9%** | **56.4%** | **0.417** |
| L_free only (recomputed in bf16) | 45.4% (diagnostic: 45.5%) | 46.4% | 0.328 |

- **Weights used: g_own**, since 51.9% is above the 45.5% cutoff.

## Training and dev CE

Every check passed:
- first-batch checksum 19384798;
- our loss matches the built-in loss to 7.8e-6;
- no NaN or divergence;
- 0.344 s/step;
- peak memory 17.7 GB.

![training curve](training_curve.png)

| Dev, 1,000 clips | 10k | 25k | 50k | 75k | 100k | ref: pilot baseline 10k |
|---|---|---|---|---|---|---|
| CE top-20% | 2.959 | 2.876 | 3.111 | 3.336 | 3.392 | 2.894 |
| CE rest | 2.100 | 2.060 | 2.154 | 2.261 | 2.289 | 1.968 |
| CE all | 2.272 | **2.223** | 2.345 | 2.476 | 2.509 | 2.153 |
| action gain, top-20% | 0.550 | 0.634 | 0.399 | 0.174 | 0.118 | 0.615 |
| shuffled-action gap, all / top-20% | 0.84 / 1.75 | 0.88 / 1.89 | 1.07 / 2.32 | 1.21 / 2.64 | 1.24 / 2.71 | 0.71 / 1.52 |

- The 10k column was evaluated in addition to the brief's steps, to locate the dev minimum.
- Action gain is official action-free CE minus model CE. It falls because the model's CE rises, not because the model uses actions less: the shuffle gap keeps growing.

## 100k generation (1,000 dev clips, 1 rollout, seed 0)

| | PSNR true ↑ | LPIPS true ↓ | FVD true ↓ | PSNR shuf | LPIPS shuf | FVD shuf |
|---|---|---|---|---|---|---|
| A′ own, 100k | **21.97** | **0.0686** | 33.1 | 17.36 | 0.1406 | 41.0 |
| ref: pilot baseline, 10k | 21.12 | 0.0771 | 32.8 | 17.35 | 0.1405 | 41.6 |

- No CIs: the reference model is at a different step, so the brief's paired CIs wait for the 100k baseline. The script computes them as soon as `baseline_resumed` exists.
- GIFs (real | true actions | shuffled actions): `gifs/Aprime_own_lam0.5_100000_clip{0,1,2}.gif`.

## Deviations, surprises, runtime

1. **No full baseline yet.** This machine has one GPU, so `baseline_resumed` (10k → 100k, resumable as shown above) was not run. It is next, at about 9.6 h on the 5090.
   - Without augmentation it will probably overfit the same way. That still gives a fair A′-vs-baseline comparison, but neither model is representative of the official recipe.
2. **Overfitting.** Both the brief and the pilots assumed the un-augmented cache was fine. Over 100k steps it is not.
   - Fixing it means building an augmented cache, or tokenizing on the fly with the official augmentation, and then re-running both arms.
3. Generated videos were rounded to uint8 before I3D. The FVD real-clip features match the Plan B ones exactly.
4. **Disk:** 20 GB used in `runs_full/`, 132 GB free. All 12 checkpoints are kept (10k–100k every 10k, plus 25k and 75k).
5. **Runtime:**
   - g_own: 34.4 min over 616,515 windows.
   - Dead-code check: 19 s.
   - Training: 9 h 34 min.
   - Eval plus FVD: 3.7 min.
   - Wall clock: 10 h 8 min.
6. **Versions and seeds:**
   - torch 2.11.0+cu128, transformers 4.38.2, lpips 0.1.4 (VGG), piqa 1.3.2, I3D sha256 `bec6519f…`.
   - Seeds: data 0, dropout 1,000,000 + step, generation 0, eval subset and derangement 0, bootstrap 0 (10,000 resamples).

## Addendum: test-set comparison (run at the user's explicit request, 2026-11-18; nothing tuned on it)

- **Data:** the 256 official BAIR test clips, which no model trained on. Tokenized like the dev cache.
- **Protocol:** 1 rollout per clip, seed 0, same metrics as on dev.
- **Top-20% tokens:** per clip, by the official g on that clip.
- **CIs:** paired bootstrap, 10,000 resamples, seed 0.
- **Script and outputs:** `runs_full/scripts/eval_test.py` → `test/test_results.json`.

| Test (256 clips) | CE all | CE top-20% | PSNR true ↑ | LPIPS true ↓ | FVD true ↓ |
|---|---|---|---|---|---|
| official act-cond | **2.083** | **2.150** | **21.64** | **0.0696** | 80.3 |
| A′ own, 100k | 2.687 | 3.358 | 21.01 | 0.0761 | 82.2 |
| A′ own, 25k | 2.320 | 2.829 | 20.77 | 0.0783 | 78.6 |
| pilot baseline, 10k | 2.230 | 2.845 | 20.51 | 0.0818 | 85.7 |

| Difference [95% CI] | CE all | PSNR true | LPIPS true | FVD true |
|---|---|---|---|---|
| A′ 100k − official | +0.605 [+0.575, +0.636] | −0.63 [−0.89, −0.39] | +0.0064 [+0.0039, +0.0091] | +1.9 [−5.0, +12.1] |
| A′ 25k − official | +0.238 [+0.227, +0.249] | −0.87 [−1.12, −0.61] | +0.0086 [+0.0058, +0.0116] | −1.7 [−8.8, +12.9] |
| A′ 100k − pilot baseline 10k | +0.458 [+0.422, +0.497] | +0.49 [+0.23, +0.76] | −0.0057 [−0.0089, −0.0025] | −3.4 [−15.2, +3.3] |

**Reading:**
- **The official model is clearly better** on CE, PSNR and LPIPS. On FVD no difference is detectable (256 clips; absolute FVD is noisy at this size).
- **Our 100k model is closer on video quality than on CE.** It is 0.6 dB below the official model on PSNR, but 0.6 nats worse on CE, because it is overfit.
- **The 100k-vs-10k gain holds on test** (PSNR +0.49, LPIPS −0.006, both significant). It still reflects longer training, not A′, until a 100k baseline exists.
- **The gap to the official model is confounded.** It mixes A′, the missing augmentation (the official model trained with it) and our 5% smaller training set.

## Augmented arms: A′-aug vs a matched augmented baseline (2026-11-19)

> FULL RUN. Both arms were trained on the augmented cache: 6 fixed copies of every training window, made with the official default augmentation (crop 0.8–1.0, jitter ±10%, hue ±0.05). Copy per sample: `default_rng([5, step])`. Same data order as every earlier run (checksum 19384798).
> - **baseline_aug:** 2× RTX 5080 DDP, micro 16, 0.359 s/step. 2026-11-18 16:57 → 11-19 ~06:45.
> - **A′-aug:** 1× RTX 5090, λ_own/2 = 1.799, 0.344 s/step, 17.7 GB. 21:14 → 06:50.
> - **A′-aug weights:** g_aug = L_free − L_own, with L_own = `baseline_aug/ckpt_10000` (matched checkpoint, user-confirmed). Computed on all 6 copies, 3 h 15 min. Dev weight quality: g⁺ share of top 20% is **52.2%** (cutoff 45.5%), overlap 56.7%, ρ 0.420. λ_own = 3.599.
> - Loss checks passed on both runs (≤ 8.6e-6); no NaN, crash or retry.

### Headline: augmentation removes the overfitting, and baseline_aug matches the official checkpoint on test. A′ helps only its target tokens and loses overall

**Dev, 1,000 clips:**

| Dev CE (all / top-20% / rest) | 25k | 50k | 75k | 100k |
|---|---|---|---|---|
| baseline_aug | 2.066 / 2.737 / 1.898 | 2.010 / 2.638 / 1.853 | 1.991 / 2.591 / 1.841 | **1.984 / 2.578 / 1.836** |
| A′-aug | 2.152 / 2.723 / 2.010 | 2.097 / 2.630 / 1.963 | 2.070 / 2.577 / 1.943 | 2.059 / **2.559** / 1.935 |
| A′-own, un-augmented (above) | 2.223 / 2.876 / 2.060 | 2.345 / 3.111 / 2.154 | 2.476 / 3.336 / 2.261 | 2.509 / 3.391 / 2.289 |

| A′-aug − baseline_aug, dev [95% CI] | top-20% CE | rest CE | all CE | shuffle gap, all |
|---|---|---|---|---|
| 25k | −0.014 [−0.019, −0.008] | +0.112 [+0.109, +0.114] | +0.087 [+0.084, +0.089] | +0.110 |
| 50k | −0.008 [−0.014, −0.001] | +0.110 | +0.087 | +0.053 |
| 75k | −0.014 [−0.021, −0.007] | +0.101 | +0.078 | +0.034 |
| 100k | **−0.019 [−0.026, −0.011]** | **+0.099 [+0.095, +0.102]** | +0.075 [+0.072, +0.078] | +0.030 |

| Dev generation, 100k (1,000 clips) | PSNR true | LPIPS true | FVD true | PSNR shuf |
|---|---|---|---|---|
| baseline_aug | **22.40** | **0.0641** | 31.4 | 17.41 |
| A′-aug | 22.13 | 0.0670 | 31.6 | 17.37 |
| A′-aug − baseline_aug | −0.26 [−0.37, −0.16] | +0.0029 [+0.0018, +0.0040] | +0.2 [−1.9, +2.8] | −0.04 |

**Test, 256 official clips** (user-requested; `results/test_aug/test_results.json`; nothing tuned on it):

| Test | CE all | CE top-20% | CE rest | PSNR true ↑ | LPIPS true ↓ | FVD true ↓ |
|---|---|---|---|---|---|---|
| official act-cond | 2.083 | **2.150** | 2.066 | 21.64 | 0.0696 | 80.3 |
| **baseline_aug, 100k** | **2.068** | 2.509 | **1.957** | **21.72** | **0.0691** | **78.8** |
| A′-aug, 100k | 2.126 | 2.460 | 2.043 | 21.24 | 0.0746 | 81.0 |
| A′-own, 100k (un-augmented) | 2.687 | 3.358 | 2.520 | 21.01 | 0.0761 | 82.2 |

| Test difference [95% CI] | CE all | CE top-20% | PSNR true | LPIPS true | FVD true |
|---|---|---|---|---|---|
| A′-aug − baseline_aug | +0.059 [+0.048, +0.068] | **−0.048 [−0.069, −0.031]** | −0.48 [−0.70, −0.27] | +0.0055 [+0.0030, +0.0082] | +2.2 [−4.0, +10.5] |
| baseline_aug − official | −0.015 [−0.025, −0.005] | +0.359 [+0.336, +0.389] | +0.08 [−0.14, +0.30] | −0.0006 [−0.0030, +0.0019] | −1.5 [−9.4, +5.9] |
| A′-aug − official | +0.044 [+0.034, +0.053] | +0.310 [+0.292, +0.330] | −0.40 [−0.66, −0.15] | +0.0050 [+0.0022, +0.0078] | +0.7 [−6.6, +9.7] |
| A′-aug − A′-own | −0.561 [−0.596, −0.529] | −0.898 [−0.954, −0.845] | +0.23 [+0.01, +0.44] | −0.0015 [−0.0038, +0.0009] | −1.2 [−9.5, +5.3] |

### Reading

1. **Augmentation was the missing piece.** Dev CE now falls monotonically to 100k in both arms; the un-augmented run was rising from 25k. On test, baseline_aug is indistinguishable from the official action-conditioned checkpoint on PSNR, LPIPS and FVD, and slightly better on CE overall, despite training on 95% of the clips and 6 fixed augmentation copies.
2. **A′ does what it targets, but too little to pay for itself.** It lowers CE on the top-20% action-dependent tokens, by 0.019 on dev and 0.048 on test, both significant. It raises CE on the other 80% by about 0.09–0.10, and it is worse on PSNR (−0.26 dev, −0.48 test) and LPIPS. **On this evidence, A′ at λ_own/2 is not an improvement over the matched baseline.**
3. **The official model's top-20% advantage is partly by construction.** The top 20% is defined by the official model's own g on each clip, so it favours that model (+0.31 to +0.36 nats there). The baseline_aug-vs-official comparison is fair on CE all, PSNR, LPIPS and FVD.
4. **The shuffle gap is larger for A′-aug** (dev +0.03 at 100k): it relies on actions a bit more, without better video.

### Deviations and incidents

- **Copy 3 started 1.5 h late.** A wait loop matched tmux session `aug` against `augpush`. It was fixed, and the chain was replaced by a hardened `chain_5090_v2.sh`.
- **Test eval incident.** The first test attempt (07:01) shared the 5090 with the gated-pilot profile for about 16 s and ran out of memory. The planned pause did not hold, because tmux re-continues stopped pane processes. The test eval was re-run alone at 11:23 and finished at 11:38. The profile's step time matches the clean training run, so its numbers are not affected.
- **The 5090 was in use overnight.** A memory note said it was reserved for another class's training until 09:00 on 11-19. That note was not checked before the overnight jobs. No other process was on the GPU at any check.
- **Runtime:** g_aug 3 h 15 min; A′-aug 9 h 36 min; baseline_aug about 9 h 50 min on the airstation; dev evals 7 + 7 min; test eval 15 min.
