# Submission #17: `small_20261006_105134`

Public score: **0.68226**

- **Run output:** `kaggle_runs/20261006_130033/runs/small_20261006_105134`
- **Notebook:** `kaggle_runs/20261006_130033/pushed_notebook.ipynb`
- **Note:** experiment `seed-7`: Same settings, seed 7 instead of 42; submitted by experiment_queue.py

## Replicate

1. Copy `small_track_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`.
3. Section 13 checks the rebuilt CSV against the run's own `submission_small.csv`. Compare that file with the one here (`cmp`). Training on Kaggle is deterministic for the same code and settings, so it should be byte-identical.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
