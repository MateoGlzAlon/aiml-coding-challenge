# Submission #29: `small_20261205_182903`

Public score: **0.68413**

- **Run output:** not here. Colab runs keep it in `MyDrive/eurosat/runs/small_20261205_182903/` on Google Drive.
- **Notebook:** `submissions/small/029_small_20261205_182903/eurosat_colab.ipynb`
- **Note:** Kaggle submission 59403987, 2026-12-05 18:39 UTC (Colab run).

## Settings (from the Kaggle submission description)

| Setting | Value |
|---|---|
| Parameters | 588,042 |
| NORM_MODE | `separate` |
| number of bands (USE_BANDS) | `12` |
| AUG_GAIN / AUG_OFFSET | `0.3/0.3` |
| ADD_NDVI | `False` |
| PER_IMAGE | `off` |
| OPTIMIZER | `adamw` |
| FIT_ON_ALL | `False` |
| LABEL_SMOOTHING | `0.0` |
| ADABN | `False` |
| MATCH_PRIOR | `False` |
| USE_TTA | `True` |
| validation accuracy | `0.9826` |
| class-mix gap | `0.249` |

Full description: `small track | small_20261205_182903 | 588,042 params | norm=separate | bands=12 | aug=0.3/0.3 | ndvi=False | per_image=off | opt=adamw | all=False | ls=0.0 | adabn=False | prior=False | tta=True | val_acc=0.9826 | mix_gap=0.249`

## Missing files

`config.json`, `norm_stats.npz`, `history.csv` and the weights are not here. Download `MyDrive/eurosat/runs/small_20261205_182903/` to `colab_runs/small_20261205_182903/` and run `make archive` again (it picks the files up from there).

## Replicate

1. Copy `eurosat_colab.ipynb` over the repo's notebook, or open it in Colab.
2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`; in Colab: cells ① and ②.
3. Section 13 checks the rebuilt CSV against the run's own `submission_small.csv`. Training on Kaggle is deterministic for the same code and settings, so a Kaggle rerun of a Kaggle run should be byte-identical (`cmp`); Colab's GPU differs, so a Colab run is only close.

The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this is the best submission.
