# Frame-repetition diagnostic: iVideoGPT on BAIR (act-cond)

**Verdict**
- **Over-copying: not detected.** Test: generated − real token-copy rate = −0.0001, 95% CI [−0.0053, +0.0053].
- **Plan A-prime: go.** The top 20% of dev tokens by g+ carry **72.2%** of total g+ (threshold ≥ 50%).
- **Plan B: go.** LPIPS ratio (a)/(c) = 0.036, 95% CI [0.029, 0.045], entirely below 1. The (a) < (b) < (c) ordering holds.
- **Recommended plan: A′.** Rule: A only if over-copying is confirmed, otherwise A′ if go, then B, then C.

**Setup.** RTX 5090 (driver 580.178.04), torch 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19), transformers 4.38.2, diffusers 0.27.0, torchvision 0.26.0, numpy 2.2.6, lpips 0.1.4 (pip, VGG).
- Deviations from `requirements.txt`: torch and torchvision use cu128 builds; `huggingface_hub` is pinned to 0.25.2 (diffusers 0.27 needs `cached_download`); preprocessing ran in a separate venv with `tensorflow-cpu==2.15.0`.
- Repo commit `d601d5c…d1fb210`. Checkpoints `thuml/ivideogpt-bair-64-act-cond` and `-act-free`. Both tokenizer SHA-256 hashes are `f29ac860…d1ec`.
- Data: rail.eecs.berkeley.edu `bair_robot_pushing_dataset_v0.tar` (32,274,964,480 B), preprocessed with the unmodified `datasets/preprocess_bair.py`, run in 24 parallel shards (`preprocess_bair_sharded.sh`). That gives 43,264 train and 256 test trajectories.
- Dev split: 2,163 trajectories (5% of train, `random.Random(0).sample`), listed in `dev_split.txt`. It was newly created because no team split existed.
- Clips come from the official `EvalDataset`: `aux1_image`, start = 0, 16 frames, real actions. Dev clips use the same class with only its file list swapped.
- Sampling: the official settings (`top_k=100`, T = 1.0), fp32, N = 10 rollouts per clip, generation seed 0. Bootstrap: 10,000 clip resamples, seed 0.
- **The 256-clip test set was used for this diagnostic.** It only characterizes the official checkpoint; nothing was tuned on it. Final evaluation numbers will use the repo's metric code, not pip lpips.
- The only edit to an existing repo file is the two BAIR paths in `DATASET.yaml` (approved).

**Results** (rates averaged over f = 1..14 vs f − 1; rollouts averaged within each clip)

| Split | Metric | Real | Generated | Gen − real [95% CI] |
|---|---|---|---|---|
| test (256) | token-copy | 0.2850 | 0.2850 | −0.0001 [−0.0053, +0.0053] |
| test | exact-repeat | 0.0011 | 0.0013 | +0.0002 [−0.0010, +0.0013] |
| dev (2,163) | token-copy | 0.2961 | 0.2927 | −0.0033 [−0.0051, −0.0015] |
| dev | exact-repeat | 0.0023 | 0.0012 | −0.0011 [−0.0017, −0.0006] |

![test](per_frame_copy_rate_test.png)

- **Action gain (dev, teacher forcing).** Mean g = 0.248 nats per token. It is 0.328 for tokens that changed from the previous frame and 0.064 for unchanged tokens. 92% of the top-20% tokens changed, against a 70% base rate. Heatmap: `action_gain_heatmap.png`.
- **Codebook (200 dev clips).** Mean LPIPS change for (a) NN-1 / (b) NN-10 / (c) random is 0.00059 / 0.00115 / 0.0163. MSE ratio (a)/(c) = 0.024, CI [0.019, 0.031]. Example grids: `codebook_example_{0,1,2}.png`.

**A-prime weight source** (dev, saved per-token arrays, CPU only; `weight_source.py` writes `weight_source.json`)

| Selector | Tokens selected | Overlap with top 20% by g (chance 20%) | Share of total g+ |
|---|---|---|---|
| Top 20% by g (oracle) | 20% | 100% | **72.2%** |
| Top 20% by L_free | 20% | 46.4% | 45.5% |
| Changed vs previous frame (f = 1..14) | 70.4% | 26.2% | 88.8% (25.2% size-matched to 20%) |

- **L_free is only a weak stand-in for g.** Spearman ρ(L_free, g) = 0.33 over all 519,120 tokens. Picking the top 20% by L_free gets 45.5% of g+, which closes about half the gap between random (20%) and the oracle (72.2%).
- **The "changed" flag barely beats chance.** Only 26.2% of changed tokens are in the top 20% by g, and point-biserial ρ = 0.15. It captures 88.8% of g+ only because it selects 70% of tokens. Scaled down to a 20% budget, that is 25.2%, close to random.
- **The f = 1..14 subset gives the same L_free numbers** (ρ = 0.33, overlap 46.6%, share 45.8%).
- **Implication:** A′ needs the action-free reference model to compute g. Neither L_free alone nor the no-model "changed" flag recovers most of the concentrated gain.

**Sanity checks.** All passed.
1. GPU check.
2. Tokenizer hashes match.
3. Token layout matches section 3. Separators are at 256, 273, …, 494; context IDs are in [0, 8192) and dynamics IDs in [8192, 16384).
4. Reconstructions look nearly identical (PSNR 23.9 / 25.6 dB).
5. Generated rollouts are plausible BAIR videos, with 0 out-of-range dynamics tokens.
6. Loss check: built-in `outputs.loss` = 1.68996, identical to our per-token CE over the same 254 labelled targets. The dynamics-only mean is 1.7885 ≈ 1.68996 × 254/240, because separator CE is about 1e-10.
7. Codebook swaps leave the other frames unchanged (max |Δ| = 3.6e-7).

**Surprises and differences from the brief**
- **The first separator has no loss.** In the code, the separator at position 256 is labelled −100, so only 14 separators carry loss.
- **BAIR frames come in near-duplicate pairs.** Mean |Δpixel| between consecutive raw frames alternates between about 3.5 and 8.5. This causes the per-frame sawtooth for real and generated data alike.
- **The one per-frame gap is at f = 1.** The model copies more there (test 0.140 vs 0.069; dev 0.138 vs 0.092). Later frames copy slightly less than real, so the overall difference averages to zero.
- **Exact repeats are rare on BAIR** (about 0.1%), compared with 48.6% reported on RT-1.
- **Dynamics tokens are not spatially local.** Only 12.7% of a swap's pixel effect falls inside its 16×16 cell (uniform would be 6.25%; `locality_check.json`). The "grid cell" is therefore a sequence slot, not an image region, and the heatmap gain on slots 0–2 means the tokens just after the action-carrying separator.
- **Tokenization is not bit-reproducible across processes and batch sizes.** 0.1–0.6% of tokens flip, from cuDNN TF32 near-ties. Within a process it is deterministic, and all numbers are recomputable from the saved `tokens_{test,dev}.npz`.
- **On dev, the model under-copies.** Note that the checkpoint was trained on dev clips.
