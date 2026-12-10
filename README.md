# 10X23 Final Project: action conditioning in iVideoGPT on BAIR

This is a fork of [thuml/iVideoGPT](https://github.com/thuml/iVideoGPT). Our work is in three folders:

- `diagnostics/`: setup checks, the dev split (`dev_split.txt`) and BAIR preprocessing
- `pilot/`: the 10k-step pilots (A′ loss weighting, label smoothing in `planB/`, gated attention in `gated/`)
- `runs_full/`: the 100k-step runs, evaluations and results

Start with the results summary in `runs_full/results/writeup/RESULTS_SUMMARY.html`. The detailed reports are `runs_full/results/FULL_RUN_REPORT.md` and `pilot/results/PILOT_REPORT.md`.

### Getting the caches and weights (private, about 8 GB)

The tokenized caches and Augmented weights are too large for git. They are on a private Hugging Face dataset, [AviDube/10X23-data](https://huggingface.co/datasets/AviDube/10X23-data), with the same folder layout as this repo.

```bash
huggingface-cli login
huggingface-cli download AviDube/10X23-data --repo-type dataset --local-dir . --include "pilot/*" "runs_full/*"
```

This fills in:

| Folder | Contents |
|---|---|
| `pilot/cache/` | train and dev tokens, labels and actions (un-augmented), and the official-model g used by the pilots |
| `runs_full/cache_aug/` | 6 augmented, pre-tokenized copies of every training window |
| `runs_full/results/test/cache/` | test-set tokens, actions and frames |
| `runs_full/weights/`, `runs_full/weights_aug/` | A′ g weights (own model; one file per augmented copy) |

You then only need the official pretrained models in `pretrained_models/` (see the original instructions below), and your own BAIR paths in `DATASET.yaml` if you re-run preprocessing or the image evals.

\## 📜 Citation
```
@inproceedings{wu2024ivideogpt,
    title={iVideoGPT: Interactive VideoGPTs are Scalable World Models}, 
    author={Jialong Wu and Shaofeng Yin and Ningya Feng and Xu He and Dong Li and Jianye Hao and Mingsheng Long},
    booktitle={Advances in Neural Information Processing Systems},
    year={2024},
}
```

Our codebase is based on [huggingface/diffusers](https://github.com/huggingface/diffusers) and [facebookresearch/drqv2](https://github.com/facebookresearch/drqv2).
