# Pilot: action-focused loss weighting (PILOT ONLY)

> **PILOT ONLY.** This is a feasibility check. The weights g come from the **official** BAIR act-free and act-cond checkpoints. **Never report these numbers as the method's results.** Everything was measured on the dev split; the test set was never touched. Run 2026-11-16/17 on one RTX 5090, with no failures or retries. Raw numbers: `pilot_results.json`. Draft written by the analysis script: `PILOT_REPORT_AUTO.md`.

## Verdict (section 5 rule): **Hurts the rest** at λ, λ/2 and V1 unnormalized; V2 annealed passes the rule, but its gain is negligible (see Follow-up 2). Plan B (label smoothing): **B no effect**

Weighting does what it targets. Loss on the top-20% action tokens drops by 0.138 nats against baseline and by 0.174 nats against the shuffled control (both CIs exclude 0). Shuffled is slightly *worse* than baseline on those tokens, so the gain comes from *which* tokens are weighted, not from reweighting as such.

The cost is too high, though. Loss on the other 80% of tokens rises by **+0.137 nats**, far over the +0.02 limit, and overall loss gets worse (+0.082). The rule says to try a smaller λ. λ/2 was run as a follow-up: the gain stays about the same size and the cost falls, but it still breaks the limit (see below).

## Follow-up: λ/2 = 1.128 (run `weighted_lam0.5`, same seeds and first batch). Verdict: still **Hurts the rest**

| λ/2 run minus … | top-20% CE | rest CE | all CE | shuffle gap top-20% | PSNR / LPIPS (true act.) |
|---|---|---|---|---|---|
| baseline | **−0.116 [−0.121, −0.112]** | +0.080 [+0.078, +0.082] | +0.041 [+0.039, +0.042] | +0.217 [+0.209, +0.225] | −0.12 [−0.36, +0.11] / +0.002 [−0.001, +0.004] |
| shuffled (trained at λ=1) | **−0.153 [−0.158, −0.147]** | +0.053 [+0.051, +0.055] | +0.012 [+0.010, +0.014] | +0.180 [+0.170, +0.191] | −0.02 [−0.28, +0.24] / +0.001 [−0.002, +0.004] |
| weighted λ=1 | +0.021 [+0.019, +0.023] | −0.057 [−0.058, −0.056] | −0.042 [−0.042, −0.041] | −0.069 [−0.074, −0.064] | +0.07 [−0.10, +0.25] / −0.001 [−0.003, +0.001] |

Halving λ keeps **84%** of the top-20% gain (−0.116 vs −0.138 nats). It cuts the penalty on the other tokens by **42%** (+0.080 vs +0.137). The trade-off improves from about 1:1 to about 1.5:1, top-20% gain per unit of rest cost.

The rest penalty is still 4× the +0.02 limit, and overall CE is still worse than baseline (+0.041). If the penalty keeps falling roughly in proportion to λ, a λ that meets the +0.02 limit would be around λ/8. It is not known whether a significant top-20% gain would survive at that size.

There is no λ/2 shuffled control. The λ=1 shuffled run is worse than baseline, so the comparison against baseline is the stricter one. Comparison script: `pilot/compare_lam.py`; output: `lam_compare.json`.

## Follow-up 2: rest-gap trend, V1 unnormalized, V2 annealed (λ/2 start; same init, data order, seeds and eval)

**Step 0: does the rest-token gap shrink or grow?** It grows, though more slowly as training goes on. The top-20% advantage stays roughly flat. Values are dev CE differences vs baseline; all CIs exclude 0 (`gap_by_step.json`).

| run | top-20% diff at 2.5k / 5k / 10k | rest diff at 2.5k / 5k / 10k |
|---|---|---|
| weighted λ | −0.132 / −0.118 / −0.138 | +0.111 / +0.128 / +0.137 |
| weighted λ/2 | −0.094 / −0.106 / −0.116 | +0.063 / +0.076 / +0.080 |
| V1 unnormalized λ/2 | −0.104 / −0.108 / −0.117 | +0.063 / +0.074 / +0.080 |
| V2 annealed λ/2 → 0 | −0.076 / −0.086 / **−0.007** | +0.055 / +0.043 / **+0.011** |

**Results at 10k steps,** as differences from baseline and from the shuffled control (trained at λ=1). Top-20% and rest columns are dev CE.

| run, minus … | top-20% CE | rest CE | all CE | shuffle gap top-20% | PSNR / LPIPS (true act.) |
|---|---|---|---|---|---|
| V1, minus baseline | **−0.117 [−0.121, −0.113]** | +0.080 [+0.078, +0.082] | +0.041 [+0.039, +0.042] | +0.216 [+0.207, +0.224] | −0.11 [−0.33, +0.12] / +0.001 [−0.002, +0.004] |
| V1, minus shuffled | **−0.153 [−0.159, −0.147]** | +0.053 [+0.051, +0.056] | +0.012 [+0.010, +0.014] | +0.179 [+0.169, +0.190] | +0.00 [−0.26, +0.25] / +0.000 [−0.003, +0.003] |
| V2, minus baseline | **−0.007 [−0.009, −0.005]** | +0.011 [+0.010, +0.012] | +0.007 [+0.007, +0.008] | +0.026 [+0.021, +0.032] | +0.01 [−0.18, +0.20] / −0.000 [−0.002, +0.002] |
| V2, minus shuffled | **−0.043 [−0.048, −0.038]** | −0.016 [−0.018, −0.014] | −0.021 [−0.023, −0.020] | −0.010 [−0.019, −0.002] | +0.11 [−0.15, +0.38] / −0.001 [−0.004, +0.002] |

Absolute values at 10k:

| run | top-20% CE | rest CE | all CE | action gain top-20% | shuffle gap top-20% | PSNR / LPIPS (true act.) |
|---|---|---|---|---|---|---|
| V1 | 2.778 | 2.048 | 2.194 | 0.732 | 1.740 | 20.69 / 0.079 |
| V2 | 2.887 | 1.979 | 2.161 | 0.622 | 1.551 | 20.80 / 0.078 |

**V1 verdict: Hurts the rest.** It is the same run as normalized λ/2 to within about 0.01 nats at every checkpoint. Training CE was also identical (2.048 at step 7k for both). AdamW scales each update by its running gradient size, so dropping the normalization only multiplies the loss by Σw/N ≈ 1.46, which is nearly constant, and the updates barely change. Rest tokens therefore did not get "the baseline update". Only the grad norm differs, at 4–7 for V1 against 2–4 for V2. There was no NaN and no divergence. A real "baseline gradient for rest tokens" would need a gradient-level method, such as projecting out the conflict, or a non-adaptive optimizer.

**V2 verdict: Mechanism works, by the letter of the rule but not in substance.** Its top-20% advantage over baseline is significant but tiny (−0.007 nats, 0.2%), and its rest cost is +0.011, inside the +0.02 limit. It does beat shuffled, but that control was trained at λ=1 and is itself worse than baseline. The model holds a real gain while λ is large (−0.086 at 5k, λ_t ≈ 0.56), then gives almost all of it back as λ falls to 0. Overall CE also ends slightly worse (+0.007). So far annealing behaves as "converge back to baseline", not "keep the gain, lose the cost". A fair test of V2 would need an annealed shuffled control, plus a schedule that stops at a nonzero λ.

## Plan B pilot: distance-aware label smoothing (PILOT ONLY). Verdict: **B no effect**

Same cache, 1,000-clip dev subset (seed 0), init, optimizer, schedule, data order and dropout seeds as the pilots above. Baseline = the existing `baseline_10000`, not retrained. New code path only (`pilot/planB/`). 10k steps per run, no crashes or retries. Raw numbers: `planB_results.json`; FVD details: `planB/fvd.json`.

**Setup.**
- **Distance:** the quantizer picks codes by `argmin cdist(z, E)`, plain L2 on the raw 8192×64 codebook with no normalization. Neighbours use squared L2.
- **Parameters:** K = 32, τ = mean d² to the 10th neighbour = **0.6084**, ε = 0.1. Smoothing applies only to dynamics tokens; separators keep plain CE.
- **Effective neighbours (flagged):**
  - All codes: median 32.0, p10 18.7, p90 32.0.
  - The 2,713 codes the training data uses: median 26.4, p10 8.8, p90 31.8.
  - Both medians are above 25, so π is close to uniform over the 32 neighbours.
- **ε = 0 check:** both losses match the built-in loss to 4.7e-8 (3.913026). First-batch checksum is 19384798 for both runs.

| 10k, dev (1,000 clips) | PSNR ↑ | LPIPS ↓ | FVD ↓ | PSNR shuf | acc exact | acc ≤10 nbr | code err (L2²) | CE top-20 / rest / all |
|---|---|---|---|---|---|---|---|---|
| baseline | 21.120 | 0.0771 | 32.8 | 17.350 | 0.4187 | 0.7341 | 0.4794 | 2.894 / 1.968 / 2.153 |
| B_distance | 21.138 | 0.0766 | 33.7 | 17.349 | 0.4194 | 0.7336 | 0.4733 | 2.872 / 2.015 / 2.186 |
| B_uniform | 21.010 | 0.0787 | 33.5 | 17.370 | 0.4200 | 0.7359 | 0.4742 | 2.987 / 2.074 / 2.257 |

| Difference [95% CI] | PSNR (dB) | LPIPS | FVD | acc ≤10 nbr | code err (L2²) |
|---|---|---|---|---|---|
| B_distance − baseline | +0.018 [−0.061, +0.098] | −0.0005 [−0.0015, +0.0005] | +0.9 [−1.4, +3.5] | −0.0005 [−0.0012, +0.0001] | **−0.0061** [−0.0082, −0.0041] |
| B_distance − B_uniform | **+0.128** [+0.042, +0.214] | **−0.0020** [−0.0031, −0.0010] | +0.2 [−2.9, +2.6] | **−0.0023** [−0.0031, −0.0016] | −0.0009 [−0.0031, +0.0014] |
| B_uniform − baseline | **−0.109** [−0.191, −0.027] | **+0.0015** [+0.0005, +0.0026] | +0.7 [−1.4, +3.9] | **+0.0018** [+0.0010, +0.0026] | **−0.0052** [−0.0076, −0.0028] |

![per-frame PSNR](planB_per_frame_psnr.png)

**Verdict (§6): B no effect.**
- B_distance beats B_uniform on both PSNR and LPIPS, but it is indistinguishable from baseline on PSNR, LPIPS and FVD.
- The gap to B_uniform is therefore B_uniform being worse, not B_distance being better.
- B_uniform is the only arm that moves generation quality, and it moves it down: −0.11 dB PSNR, every frame below the other two.
- No FVD difference excludes 0.

**Expected directions.**
- Near-miss accuracy (≤10 neighbours) did **not** rise: −0.0005, CI includes 0.
- Codebook error **did** fall (−0.006 L2², CI excludes 0). B_uniform lowers it almost as much (−0.005), so this is not a geometry effect.
- Hard CE trades top-20% (−0.022) against rest (+0.047), for reference only.

**Deviations and surprises.**
1. **Dead codebook.** 5,459 of the 8,192 dynamics codes are never used and still sit at their ±1/8192 init. Their nearest-neighbour d² is about 3.5e-7, against 4.1 for a random pair. This pulls τ down and pushes Neff to the cap.
   - Used codes have 99.8% used neighbours, so B_distance's mass lands on real codes.
   - B_uniform spreads about two-thirds of ε onto dead codes. It is a weaker control than intended and probably explains why it is the worst arm.
2. **τ kept as briefed.** A τ computed from used codes only (1.776) makes π even flatter (median Neff 31.2), so it was not used. The near-uniform π means B_distance is close to "uniform over 32 nearest codes", not a graded distance kernel.
3. **FVD.**
   - Computed with the repo's I3D path and formula on full 16-frame clips. Generated videos were rounded to uint8 first.
   - I3D came from the README's Dropbox link with user approval (sha256 `bec6519f…`). `piqa` 1.3.2 was installed for the I3D wrapper.
   - The paired bootstrap (10,000 resamples, seed 0) uses the exact eigenvalue form of the same formula (matches to < 2e-9).
   - Resampling with replacement biases bootstrap FVD upward (per-model CIs ≈ 44–52 against points of about 33), so only the paired differences are interpreted.
   - The real-vs-real split-half (500/500) is 149. It is not a noise floor for the model numbers, because generated clips share their first frame and actions with the real clip they are compared to.
4. **Other metric choices.**
   - PSNR is computed from the per-clip MSE; the per-frame mean is also in the JSON and agrees.
   - LPIPS is pip lpips 0.1.4 (VGG).
   - Near-miss accuracy and code error use the argmax over dynamics codes only; the argmax was never a non-dynamics token.
   - Generation is one rollout per clip, top-k 100, T 1.0, seed 0.
5. **Outputs.**
   - GIFs: `gifs/planB/` (3 per model).
   - Checkpoints (2.5k / 5k / 10k): `pilot/runs/B_distance/`, `pilot/runs/B_uniform/`.

## Profiling and setup

- **P0:** micro-batch 32 × accumulation 2 (batch 64). Micro-batch 64 ran out of memory.
  - 95.2k tokens/s, 0.343 s/step (std 0.0004).
  - Peak memory: 17.7 GB allocated, 20.1 GB reserved.
  - **A full 100k-step run is projected at ≈ 9.5 h.**
  - Three 10k-step runs were projected at 2.9 h, under the 6 h budget, so no runs were shortened. Each run took 57.4 min.
- **Cache:** 616,515 train windows (41,101 trajectories × 15 offsets) and 2,163 dev windows. 1.43 GB, built in 75 min.
- **g:** computed on all training windows in 32.6 min (bf16).
  - **λ = 1/mean(g+) = 2.2567** (mean g+ 0.4431, mean g 0.2595).
  - bf16 vs fp32 on 512 dev windows: g Pearson 0.9989, top-20% overlap 97.9%.
- **Checks passed:**
  - Built-in loss matches our CE: |Δ| = 7.8e-6 on the first real batch.
  - The first batches are identical across all three runs (checksum 19384798).
  - Dev cache tokens agree 99.7% with the diagnostic's tokens; dev g agrees with the diagnostic's g at Pearson 0.996.
- **Seeds:**
  - Data order: rng([0, epoch]).
  - Dropout: 1e6 + step.
  - Shuffled-weight permutation: 2e6 + step.
  - Eval subset, derangement and generation: seed 0.
  - Bootstrap: 10k resamples, seed 0, clips as the unit.
- **Versions:** torch 2.11.0+cu128, transformers 4.38.2.

## Results: 1,000 dev clips, teacher-forced fp32; generation on 200 clips

Columns 1–4 are dev CE in nats (lower is better). The two action columns show how much the model uses actions; higher means more action use.
- **Action gain:** official act-free CE minus this model's CE, on the top-20% tokens.
- **Shuffle gap:** CE with another clip's actions minus CE with the true actions, on the top-20% tokens.

| model | 1 top-20% CE | 2 rest CE | 3 all CE | 4 action gain | 5 shuffle gap | 6 PSNR / LPIPS (true act.) |
|---|---|---|---|---|---|---|
| step 0 | 5.763 | 4.016 | 4.366 | −2.254 | 0.000 | 16.00 / 0.167 |
| baseline 10k | 2.894 | **1.968** | **2.153** | 0.615 | 1.524 | **20.80 / 0.078** |
| weighted 10k | **2.757** | 2.105 | 2.235 | **0.753** | **1.810** | 20.60 / 0.081 |
| shuffled 10k | 2.931 | 1.995 | 2.182 | 0.579 | 1.561 | 20.69 / 0.079 |

**Differences, mean [95% CI].** Negative is better for CE; positive is better for action gain and shuffle gap.

| | top-20% CE | rest CE | all CE | shuffle gap top-20% | PSNR (true) | LPIPS (true) |
|---|---|---|---|---|---|---|
| weighted − baseline | **−0.138 [−0.143, −0.132]** | +0.137 [+0.134, +0.140] | +0.082 [+0.080, +0.084] | +0.285 [+0.275, +0.296] | −0.20 [−0.44, +0.05] | +0.003 [−0.000, +0.006] |
| weighted − shuffled | **−0.174 [−0.180, −0.167]** | +0.110 [+0.107, +0.113] | +0.053 [+0.051, +0.056] | +0.249 [+0.237, +0.261] | −0.09 [−0.36, +0.18] | +0.002 [−0.001, +0.005] |
| shuffled − baseline | +0.036 [+0.032, +0.041] | +0.027 [+0.025, +0.028] | +0.029 [+0.027, +0.030] | +0.037 [+0.030, +0.043] | −0.11 [−0.32, +0.11] | +0.001 [−0.001, +0.003] |

The plots are `train_curves.png` (training curves) and `dev_metrics_vs_step.png` (dev CE at steps 0, 2.5k, 5k and 10k). Weighted leads on the top-20% tokens and trails on the rest at every checkpoint, and both gaps are already present at 2.5k. GIFs are in `gifs/`; each frame shows the real clip, then true actions, then shuffled actions.

## Deviations from the brief and the official recipe

1. **No augmentation.** The cache holds un-augmented windows. The official loader randomly crops (scale 0.8–1.0) and colour-jitters every clip on the fly.
2. **Sampling.** Each epoch is a permutation of all trajectories with one random start offset each, as the brief specifies. The official loader samples trajectories with replacement.
3. **g on training windows used bf16 autocast** (dev used fp32); agreement is given above.
4. **Schedule.** Cosine schedule with 5,000 warm-up steps over 100,000 total steps (official: 100,005). 10k steps covers only the start of that schedule.
5. **Cache size.** 1.43 GB, against the 0.6–1 GB estimate, because labels are stored too (+0.63 GB). The labels are fully determined by the tokens, and that relation is asserted on every window.
6. **Metrics and shuffle.** LPIPS uses pip `lpips` 0.1.4 (VGG), not the repo's metric code. Shuffled actions use a fixed derangement, so no clip keeps its own actions.
7. **Micro-batch 32 × 2** instead of 64 × 1, because micro-batch 64 ran out of memory. The effective batch is unchanged.

## Surprises and caveats

- **The rest-token penalty is as large as the top-20% gain**, so overall loss gets worse. This is not a small side-effect: at λ = 2.26 the weights take too much of the model's capacity.
- **Weighting increases action use more broadly.** The shuffle gap grows by +0.18 nats over all tokens and +0.29 on the top 20%. In generation, the weighted model also moves further from the real video when its actions are shuffled (PSNR −0.10 [−0.18, −0.02] vs baseline).
- **Generation quality with true actions shows no measurable change.** PSNR and LPIPS CIs include 0 for every pair, on 200 clips and one rollout each.
- **The evaluation is partly circular.** The top-20% evaluation tokens and the training weights both come from the same official-checkpoint g. The real experiment uses g from the team's own early checkpoint, so evaluation will be less aligned with training.
- **No run reaches the official act-free checkpoint's overall CE after 10k steps.** Action gain over all tokens is negative for every run (baseline −0.113), which is expected this early in a 100k-step schedule.
- The shuffled control is slightly worse than baseline on every CE metric (+0.03 nats). Random weights cost a little; they don't help.

## Kept

- **Checkpoints** at 2.5k, 5k and 10k for all three runs in `pilot/runs/`. 14 GB; the baseline checkpoints are kept as required.
- **Logs** in `pilot/logs/` and `pilot/runs/*/train_log.jsonl`.
- **Weights:** every pilot weight file is labelled PILOT ONLY.

## Gated attention pilot (PILOT ONLY: not a method result)

> 10k steps on dev only, 1× RTX 5090, 2026-11-19 07:03–08:10, run after the augmented A′ run finished. Compared with `pilot/runs/baseline` at matched steps on the same un-augmented pilot cache, data order and seeds. All numbers are in `pilot/results/gated_results.json`. Checkpoints: `pilot/runs/gated_attn/ckpt_{2500,5000,10000}`. GIFs: `pilot/results/gifs/gated/`.

- **Implementation** (`pilot/gated/gated_model.py`, new code only):
  - Each layer's attention output, before `o_proj`, is multiplied element-wise by 2·σ(X·W_g + b_g), where X is the layer's attention input. That is one `Linear(768, 768)` per layer, zero-initialised.
  - The factor 2 makes the gate exactly 1 at init, so the model starts from the pretrained behaviour. Deviation from the usual σ-gate: the range is 0–2, not 0–1.
  - Built with forward pre-hooks on `self_attn` and `o_proj`; transformers 4.38.2, LlamaSdpaAttention.
- **Checks (all passed, on GPU):**
  1. **Exact no-op:** max-abs logit difference 0.0, loss difference 0.0 (3.98737 both).
  2. **Gradients:** gate-weight gradient norms 0.22–0.90 in all 12 layers.
  3. **Checksum:** 19384798.
  4. **Parameters:** 138,438,144 base + 7,087,104 gates (+5.1%). Gate weights decay, biases don't.
- **Cost:** 0.360 s/step vs 0.343 (+5%); peak memory 19.0 vs 17.7 GB; 60 min training, 7 min eval.

| Dev, 1,000 clips, gated − baseline [95% CI] | top-20% CE | rest CE | all CE | shuffle gap, all |
|---|---|---|---|---|
| 2.5k | −0.009 [−0.010, −0.008] | −0.004 | −0.005 [−0.005, −0.005] | +0.017 |
| 5k | −0.010 [−0.011, −0.009] | −0.005 | −0.006 [−0.006, −0.005] | −0.017 |
| 10k | **−0.012 [−0.013, −0.010]** | −0.004 [−0.004, −0.003] | **−0.005 [−0.006, −0.005]** | −0.009 [−0.010, −0.007] |

| 10k generation | PSNR true | LPIPS true | FVD true | PSNR shuf |
|---|---|---|---|---|
| baseline | 21.12 | 0.0771 | 32.8 | 17.35 |
| gated | 21.18 | 0.0762 | 33.4 | 17.35 |
| gated − baseline | +0.06 [−0.02, +0.13] | −0.0009 [−0.0018, −0.00001] | +0.6 [−1.8, +2.4] | +0.00 |

- **Learning curve:** the all-token CE gap is stable (−0.0050, −0.0056, −0.0052 at 2.5k, 5k, 10k). The top-20% gap widens slightly (−0.009 → −0.012).
- **Gates at 10k** (100 clips): per-layer means 0.91–1.00. The fraction below 0.5 is ≤ 2.4% (layer 0) and under 1.2% elsewhere; the fraction above 1.5 is ≤ 0.9%. Most gates stay near 1.
- **Attention sinks** (50 clips): mass on position 0 is 1.0–1.9% per layer, unchanged from baseline. The pretrained model has almost no sink to remove.
- **Verdict by the brief's rule: "Strong"** (CE better, and LPIPS CI excludes 0). In practice the effect is small: −0.005 nats overall, and an LPIPS gain that barely clears zero. PSNR and FVD show no detectable change. It is worth carrying into a full run only if +5% step time and +7 M parameters are acceptable. It is also untested with augmentation, which mattered far more here.
- **Surprise:** the shuffle gap is slightly smaller for gated at 10k, so the gain is not from using actions more.
