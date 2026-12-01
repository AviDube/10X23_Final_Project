# Handoff: augmented-cache baseline (iVideoGPT BAIR, action-focused loss weighting A′)

Status as of 2026-11-18, about 11:30 AM EST.

## Why this exists

- **The overnight run overfit.** A′ was trained for 100k steps with weights from our own baseline (`runs_full/Aprime_own_lam0.5`). Dev CE bottomed out at 25k (2.22), then rose to 2.51 at 100k, while train CE kept falling.
- **Cause:** the official recipe augments every clip it reads (`train_gpt.py` default, no `--no_aug`), but our pre-tokenized cache (`pilot/cache/`) is un-augmented.
- **Open question:** whether A′ beats a baseline can't be answered until both arms are trained on augmented data.
- **Results so far:** `runs_full/results/FULL_RUN_REPORT.md`, including a test-set comparison against the official checkpoint that the user explicitly requested.

## What is being built: an augmented token cache with K = 6 copies

- **What a copy is:** one full augmented version of all 616,515 training windows (41,101 trajectories × 15 start offsets, 16 frames each).
- **Seed:** copy k of window `row` uses `torch.manual_seed(1_000_003 * (k + 1) + row)`.
- **Augmentation:** the repo's own `SimpleRoboticDatasetv2.data_augmentation` with `train_gpt.py`'s default arguments:
  - random resized crop, scale 0.8–1.0, ratio 0.9–1.1;
  - brightness, contrast and saturation 0.9–1.1;
  - hue ±0.05;
  - the same parameters for all 16 frames.
- **Tokenizer:** the official act-cond tokenizer, TF32 off.
- **Output:** `runs_full/cache_aug/train_tokens_aug{k}.npy` (int16 [616515, 511]) plus `aug{k}_meta.json`. Actions are unchanged and taken from `pilot/cache/train_actions.npy`.
- **Use in training:** each sample at step s reads copy `default_rng([5, s]).integers(0, K, 64)[b]`. The data order is identical to every earlier run (first-batch checksum 19384798).
- **Deviation from official:** a fixed set of 6 variants per window, not fresh augmentation on every read.
- **Builder:** `runs_full/scripts/build_aug_cache.py --copies ... --device cuda:N [--chunk 30 on 16 GB GPUs]`.

## Machines and what is running

| Machine | Job | How it runs | ETA |
|---|---|---|---|
| Local RTX 5090 (`/home/avid/gen_air/iVideoGPT`) | copies 0, 1, 2 | tmux `aug` | 0–2 by about 2:15 PM |
| Local RTX 5090 | copy 3, then pushes each finished copy to the airstation | tmux `augpush` (`runs_full/scripts/run_local_aug.sh`) | about 3:25 PM |
| Airstation `avidube@100.79.18.5`, 2× RTX 5080 16 GB (`~/gen_air/iVideoGPT`) | copy 4 on GPU 0, copy 5 on GPU 1 | detached python processes | about 1:55 PM |
| Airstation | `baseline_aug`: 100k-step baseline, DDP on both 5080s, micro-batch 16, 0.35 s/step | `runs_full/scripts/run_airstation.sh` (setsid nohup; no tmux on that machine); starts when all 6 copies exist; one automatic resume on crash | starts about 3:30 PM, done about 1:15 AM |

## Status files and logs

- **Local:** `runs_full/logs/build_aug_5090.log`, `build_aug_5090_c3.log`, `local_aug.status`.
- **Airstation:**
  - `runs_full/logs/airstation.status`
  - `build_aug_gpu{0,1}.log`
  - `train_baseline_aug.log`
  - `runs_full/baseline_aug/train_log.jsonl`
  - checkpoints `runs_full/baseline_aug/ckpt_*` (every 10k plus 25k and 75k)

## Verified so far

- **Two-GPU trainer:** `runs_full/scripts/train_aug.py` reproduces the single-GPU pilot baseline to within 0.001 nats at steps 50–200 (K = 1 test). Its loss check is within 1e-5, and the first-batch checksum matches.
- **Cross-machine tokens:** the 5080 and the 5090 produce the same augmented tokens (99.998% agreement).
- **Speeds:** the 5090 builds 147 windows/s (about 70 min per copy); one 5080 builds about 68/s (about 2.5 h per copy). The augmentation was checked visually.

## Known issues already handled

- The 5080 ran out of memory at tokenizer chunk 60, so it now uses `--chunk 30`.
- A stale airstation process was killed. Copy 4 was restarted separately, so the launcher's "build gpu0 rc=0" status line is not meaningful.

## Next steps (not started)

1. **Verify `baseline_aug` starts:** checksum 19384798, loss check passes, sane CE at step 100.
2. **A′ arm on augmented data (5090):**
   - When `baseline_aug/ckpt_10000` exists (about 4:30 PM), copy it to the 5090.
   - Compute `g_aug{k} = L_free − L_own` on all 6 copies. L_free is the official action-FREE checkpoint; L_own is `baseline_aug` ckpt_10000. This takes about 35 min per copy. Never use the official action-conditioned checkpoint for training weights.
   - Re-run the dev weight-quality check (cutoff: top-20% g⁺ share above 45.5%).
   - Train `train_aug.py --loss aprime --K 6 --weights_dir ... --lam (λ/2)`, with λ = 1/mean(max(0, g)).
   - The user confirmed using this matched checkpoint (2026-11-18).
3. **Evaluate both arms** with `runs_full/scripts/eval_full.py`:
   - dev CE at 25k/50k/75k/100k;
   - generation, PSNR/LPIPS and FVD at 100k;
   - paired bootstrap CIs.
   - Copy the airstation checkpoints back to the 5090 first.

## Guardrails

- Dev split only, unless the user explicitly asks otherwise.
- Don't edit existing repo files or pilot outputs; new work goes in `runs_full/`.
- Keep everything local: no uploads beyond the airstation.
- Record every seed, version and value.
- Pilot numbers are never reported as method results.

## Update (12:20 PM): 5090 job chain and gated-attention pilot

The tmux session `chain` runs `runs_full/scripts/chain_5090.sh`, one GPU job at a time. Status goes to `runs_full/logs/chain.status`.

| Order | Step | ETA |
|---|---|---|
| 1 | Wait for local copy 3, then pull copies 4 and 5 from the airstation | about 3:30 PM |
| 2 | Pull `baseline_aug/ckpt_10000`, then `compute_g_aug.py`: g on all 6 copies plus the dev weight-quality check (cutoff 45.5%) | about 8 PM |
| 3 | `Aprime_aug_lam0.5`: 100k steps, single 5090, λ_own/2 | about 5:40 AM |
| 4 | Pull the `baseline_aug` checkpoints, then `eval_full.py` for both augmented arms (paired CIs) | about 6 AM |
| 5 | Gated-attention pilot in `pilot/gated/`: profile, GPU checks, 10k training, eval | about 7:20 AM |

- Step 2 uses the matched augmented checkpoint (`baseline_aug` at 10k) as L_own. The user confirmed this on 2026-11-18. If the weights fail the quality check, A′-aug is skipped and logged.
- Gated-attention checks already pass on CPU: no-op max-abs difference 0.0, gate gradients > 0 in all 12 layers, checksum OK, +7,087,104 parameters.
- The airstation is only read from; nothing there is changed.

## Update (3:50 PM): copy-3 hang fixed, chain hardened

- **Bug:** `run_local_aug.sh` waited with `tmux has-session -t aug`, which prefix-matched its own session `augpush`, so copy 3 never started (lost 2:16–3:44 PM). Copy 3 now runs in tmux `aug3` (`run_local_aug3.sh`), ETA about 4:55 PM; it pushes to the airstation and writes `LOCAL_DONE`.
- **Chain replaced:** tmux `chain` (`chain_5090.sh`) was stopped at its first wait and replaced by tmux `chain2` (`runs_full/scripts/chain_5090_v2.sh`). Same steps and order, plus:
  - waits match exact lines/files or exact full command lines only (no tmux/pgrep name matching);
  - heartbeat in `runs_full/logs/chain.heartbeat` shows what it is waiting for;
  - stops with a logged reason if the copy-3 script or the airstation launcher dies before its output exists;
  - warns if the airstation train log is silent > 45 min; after ckpt_10000, a silent > 1 h log or a dead launcher makes it evaluate the checkpoints that exist (airstation untouched);
  - every rsync pull retried 5×; before each GPU job it waits until no other python job is on the 5090 (RustDesk is ignored).
- **Revised ETAs:** airstation baseline starts about 5:00 PM, ckpt_10000 about 6:00 PM, A′-aug starts about 9:30 PM and ends about 7:15 AM, aug evals about 7:30 AM, gated pilot done about 8:50 AM. Airstation baseline done about 2:45 AM.

## Update (10:30 PM): test-set comparison added (user request, 2026-11-18)

- The user asked for a second test-set run once the augmented arms are done: `runs_full/scripts/eval_test_aug.py`, a copy of `eval_test.py` with models official act-cond, A′-aug 100k, baseline_aug 100k and A′-own 100k. It reuses `results/test/cache` and writes `runs_full/results/test_aug/test_results.json`.
- Paired CIs (10k resamples, seed 0): A′-aug − baseline_aug, A′-aug − official, baseline_aug − official, A′-aug − A′-own.
- Inserted without restarting the chain: tmux `testins` (`insert_test_aug.sh`) pauses `chain_5090_v2.sh` (SIGSTOP) right after its dev evals, runs the test eval, then resumes it (SIGCONT, also on any exit). The gated pilot moves about 15–20 min later.
