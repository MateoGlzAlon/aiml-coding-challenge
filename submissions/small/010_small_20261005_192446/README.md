# Submission #10: `small_20261005_192446`

Public score: **0.69536**

- **Run output:** `kaggle_runs/20261005_213252/runs/small_20261005_192446`
- **Notebook:** `small_track_colab.ipynb`
- **Note:** Duplicate of #9 (same CSV submitted twice by two sessions). Reconstructed: the repo notebook of 2026-10-05 23:20 with this submission's settings; the exact pushed file was not kept. Training on Kaggle is deterministic, and this code reproduced #9's CSV byte-for-byte (run small_20261005_205022).

## Replicate

1. Copy `small_track_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`.
3. Section 13 checks the rebuilt CSV against the run's own `submission_small.csv`. Compare that file with the one here (`cmp`). Training on Kaggle is deterministic for the same code and settings, so it should be byte-identical.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
