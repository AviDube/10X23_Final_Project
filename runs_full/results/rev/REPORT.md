# Q4: does the action-gain map depend on decoding order? (2026-12-02)

Two models were retrained for 100k steps with each future frame's 16 tokens decoded in reverse (bottom-right first): `rev_cond` (action-conditioned) and `rev_free` (action-free). Everything else matches baseline_aug. The evaluation uses the dev split only: 2,163 clips for the gain maps and 1,000 for CE and generation.

- Script: `runs_full/scripts/eval_rev.py`
- Numbers: `rev_results_100000.json`
- Figure: `rev_heatmaps.png`, made by `runs_full/scripts/plot_rev.py`

## Checks

- **Same tokens for every model.** The official pair is recomputed on the cached tokens, so all maps use identical inputs. The diagnostic npz had been tokenized with TF32 on, and about 0.3% of its tokens differ.
- **CE matches the earlier cached values.** The official action-free CE reproduces `pilot/cache/dev_L_free.npy` to within 6e-5.
- **Earlier results hold.** The official g correlates 0.996 per token with the diagnostic g, and the means agree (0.248 vs 0.248).

## Gain maps

| Pair | Mean g | Corr. with official, 240 positions | Corr. by cell | Corr. by decoding index | Top-20% overlap with official | Share of g+ in top 20% |
|---|---|---|---|---|---|---|
| Official, raster | 0.248 | 1 | 1 | 1 | 1 | 0.72 |
| Reversed (ours) | 0.218 | −0.00 | −0.05 | −0.32 | 0.29 [0.28, 0.29] (chance 0.20) | 0.71 |

- **The official map is front-loaded by decoding order.** The first row decoded (cells 0–3) carries 0.90, 0.75, 0.62 and 0.33 nats, and the gain falls steadily to about 0.05 by the last cell.
- **Under reversed order, that front-loading disappears.** The first decoded tokens (bottom row) get only about 0.14–0.19.
  - The top row, now decoded last, drops from about 0.65 to 0.22 on average.
  - The map is much flatter: max/min is about 2.7×, against 18× for the official map.
  - It peaks in the upper-right and middle (0.29–0.35, decoding positions 8–10 and 12–13).
- **So the gain map depends on decoding order, but it is not simply shifted.** The reversed map doesn't keep the official cells (correlation −0.05) and doesn't keep the official decoding positions either (−0.32).
- **The total action information is about the same; its placement changes.** Mean g is nearly unchanged (0.218 vs 0.248), and the share of g+ in each clip's top 20% is unchanged (0.71 vs 0.72). Reversed order moves which tokens carry the gain, not how concentrated it is.
- **Reading:** in raster order the top row is the first place each new frame commits to motion, so it absorbs most of the action information. Later tokens can copy it from their already-decoded neighbors. Reversed order spreads the gain toward the regions where the arm typically is, rather than onto the bottom row. This is an interpretation, not tested here.

## CE and generation (`rev_cond` vs baseline_aug, 1,000 dev clips)

| Metric | `rev_cond` − baseline_aug [95% CI] |
|---|---|
| CE top-20% (official-g tokens) | −0.096 [−0.108, −0.084] |
| CE rest | +0.079 [+0.074, +0.084] |
| CE all | +0.044 [+0.040, +0.049] |
| PSNR | +0.08 [−0.04, +0.20] |
| SSIM | +0.001 [−0.001, +0.004] |
| LPIPS | −0.001 [−0.002, +0.001] |
| Δshuf PSNR | +0.07 [−0.06, +0.19] |

- **CE shuffled-action gap:** 0.987 for `rev_cond` against 0.785 for baseline_aug.
- **FVD with true actions:** 30.96 against 31.44. Δshuf FVD: 9.5 against 10.6.

`rev_cond` is slightly worse overall in teacher-forced CE. It is better on the official top-20% tokens, because those are mostly top-row tokens, which reversed decoding predicts last with the most context. Its token likelihood is more sensitive to the actions (larger CE shuffle gap), but its generated videos are indistinguishable from baseline_aug: every pixel metric and Δshuf is n.s.

## Caveats

- **The reference pairs are not matched controls.** The raster reference is the *official* pair, trained by the authors with a different schedule (action-free 70k steps). Our raster-order mixed pair (baseline_aug + official action-free) has the same shape (by-cell corr 0.99) but a much lower mean (0.059), because the two models were trained differently.
- **The clean control is missing:** an action-free raster model trained on our 100k schedule, which would give a fully matched raster pair.
- **Generation:** 1 rollout per clip.
