# Submission #28: `medium_20261205_165802`

Public score: **0.68132**

- **Run output:** `kaggle_runs/20261205_181116/runs/medium_20261205_165802`
- **Notebook:** `kaggle_runs/20261205_181116/pushed_notebook.ipynb`
- **Note:** first medium-track submission (ResNet, Lab 4); kernel version 43, pushed with --accelerator NvidiaTeslaT4

## Replicate

1. Copy `eurosat_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`.
3. Section 13 checks the rebuilt CSV against the run's own `submission_medium.csv`. Compare that file with the one here (`cmp`). Training on Kaggle is deterministic for the same code and settings, so it should be byte-identical.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
