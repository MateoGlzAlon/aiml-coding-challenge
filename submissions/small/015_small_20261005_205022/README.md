# Submission #15: `small_20261005_205022`

Public score: **0.58025**

- **Run output:** `kaggle_runs/20261005_225921/runs/small_20261005_205022`
- **Notebook:** `kaggle/small_track/small_track_colab.ipynb`, with `ADABN = False`, `MATCH_PRIOR = True` set to match this CSV
- **Note:** Exact pushed notebook, with ADABN/MATCH_PRIOR set so its main CSV is the submitted variant (submission_small_adabn0_prior1.csv). Class-prior matching is not in the course.

## Replicate

1. Copy `small_track_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`.
3. Section 13 checks the rebuilt CSV against the run's own `submission_small.csv`. Compare that file with the one here (`cmp`). Training on Kaggle is deterministic for the same code and settings, so it should be byte-identical.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
