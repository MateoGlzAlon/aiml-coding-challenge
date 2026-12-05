# Submission #21: `small_20261006_215417`

Public score: **0.69536**

- **Run output:** `kaggle_runs/20261007_000622/runs/small_20261006_215417`
- **Notebook:** `kaggle_runs/20261007_000622/pushed_notebook.ipynb`
- **Note:** experiment `epochs-50`: 50 epochs instead of 30; submitted by experiment_queue.py

## Replicate

1. Copy `small_track_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`.
3. Section 13 checks the rebuilt CSV against the run's own `submission_small.csv`. Compare that file with the one here (`cmp`). Training on Kaggle is deterministic for the same code and settings, so it should be byte-identical.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
