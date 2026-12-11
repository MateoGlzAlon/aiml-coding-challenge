# EuroSAT land-cover classification: final submission

ML coding challenge, HSG course 7,854,1.00 Machine Learning (Fall 2026). Kaggle competition `7-854-1-00-machine-learning-2026-coding-challenge`.

Code repository: https://github.com/MateoGlzAlon/aiml-coding-challenge (the experiment scripts and the log of all Kaggle submissions, `SUBMISSIONS.md`, are there).

| Track | Model | Parameters | Kaggle submission | Validation accuracy | Public score |
|---|---|---|---|---|---|
| Small (≤ 1M) | `SmallCNN` | 588,042 | #22, run `small_20261006_220714` | 0.983 | 0.700 |
| Medium (≤ 10M) | `ResNet` after Lab 4 | 8,866,442 | #28, run `medium_20261205_165802` | 0.981 | 0.681 |

The notebook's first cell summarises the approach; Section 14 lists all experiments and shows the training curves and confusion matrices of both models.

## Contents

| Path | Required item | Content |
|---|---|---|
| `eurosat_colab.ipynb` | Training code, inference code | One notebook for both tracks. `TRACK` in cell ② selects the track. Training: Sections 0 to 12. Inference from a checkpoint: Section 13. |
| `small/submission_small.csv` | CSV prediction file, small track | The CSV submitted to Kaggle as #22 |
| `small/small_best.pt` | Model checkpoint, small track | Weights that reproduce `submission_small.csv` |
| `medium/submission_medium.csv` | CSV prediction file, medium track | The CSV submitted to Kaggle as #28 |
| `medium/medium_best.pt` | Model checkpoint, medium track | Weights that reproduce `submission_medium.csv` |
| `small/`, `medium/`: `config.json`, `norm_stats.npz` | Needed for inference | The run's settings and per-band normalisation statistics |
| `small/`, `medium/`: `history.csv`, `curves.png`, `confusion_matrix.png` | Results | Loss and accuracy per epoch, training curves, validation confusion matrix |
| `requirements.txt` | Supporting file | Python packages besides PyTorch |

Each track folder is a complete run folder as the notebook writes it, so Section 13 can rebuild its CSV directly.

## Data

- **Training:** EuroSAT MS, the multispectral version (13 bands, Sentinel-2 Level 1C), not the RGB version. Section 1 downloads it from Zenodo (2.1 GB) and caches it as NumPy arrays.
- **Test:** the competition's 4,232 images (12 bands, Level 2A). Section 2 downloads them with the Kaggle API, which needs a Kaggle API token and access to the competition.

Both downloads happen once; later runs use the cache.

## Environment

Google Colab with a T4 GPU, or Jupyter or VS Code with Python 3, PyTorch (≥ 1.10) and the packages in `requirements.txt` (`pip install -r requirements.txt`). Both checkpoints were trained on Kaggle's GPU. Training needs a GPU; inference also runs on a CPU.

## Training

**Colab**
1. Open `eurosat_colab.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Under *Secrets* (key icon), add `KAGGLE_API_TOKEN` with your Kaggle API token and enable notebook access.
3. `SUBMIT = False` in Section 12 keeps the run from uploading its CSV to the competition; set it to `True` to upload.
4. Run cell ①. It mounts Google Drive, where data and runs are stored (`MyDrive/eurosat/`).
5. Set the first line of cell ② to `TRACK = "small"` or `TRACK = "medium"` and run cell ②. It runs Sections 0 to 13: data download (first run only), 30 epochs of training, training curves, validation report, test predictions, and the CSV check of Section 13.

**Jupyter or VS Code**
1. Set the environment variable `KAGGLE_API_TOKEN` (or place the token in `~/.kaggle/`).
2. Set `TRACK` in cell ②, then run all cells in order. Data is stored in `./eurosat/` (or in `$EUROSAT_DATA_DIR`).

Each run writes `runs/<TRACK>_<timestamp>/` with `config.json`, `norm_stats.npz`, `<track>_best.pt`, `history.csv`, `curves.png`, `confusion_matrix.png` and `submission_<track>.csv`. One epoch takes about 13 seconds (small) and 22 seconds (medium) on Kaggle's GPU.

**Reproducibility.** The seed is fixed (`SEED = 42`), and on Kaggle the same code and settings reproduced a submission byte for byte. On other hardware a retrained model differs slightly: the small-track settings retrained in Colab scored 0.684 (submission #29) instead of 0.700. The small checkpoint was trained with an earlier revision of this notebook with the same model and settings. The checkpoints in this folder are the exact models behind the submitted CSVs.

## Inference: rebuild the submitted CSVs

Section 13 (`reproduce_submission`) loads a track folder (`config.json`, `norm_stats.npz`, `<track>_best.pt`), builds the model, checks the parameter limit, predicts the 4,232 test images with test-time augmentation and compares the result with the folder's CSV. No training is needed.

**Jupyter or VS Code**
1. Start Jupyter in this folder, so that the notebook and `small/` and `medium/` sit side by side.
2. Run cell ②. Outside Colab it only defines `TRACK` and `run_sections`.
3. In a new cell, run `run_sections(0, 1, 2, 3, 4, 5, 6, 7)`. This loads the data and defines the model and the prediction code.
4. In Section 13, replace `REPRO_RUN = RUN_DIR` with `REPRO_RUN = Path("small")` (or `Path("medium")`) and run that cell.

**Colab**
1. Upload `small/` and `medium/` to Google Drive, e.g. to `MyDrive/eurosat/final/`.
2. Run cell ①. Do not run cell ②: in Colab it starts a full training run.
3. In a new cell, run `TRACK = "small"`.
4. Run the code cells of Sections 0 to 7 one after the other (Shift+Enter) and stop before Section 8.
5. In Section 13, replace `REPRO_RUN = RUN_DIR` with `REPRO_RUN = Path("/content/drive/MyDrive/eurosat/final/small")` (or `.../medium`) and run that cell.

Expected output: the parameter count (`small track: 588,042 parameters` or `medium track: 8,866,442 parameters`) and `identical to the saved CSV: True (0 labels differ)`.

## Code from other sources

- Reading the GeoTIFFs with `rasterio` and `normalize_for_display` follow the course notebook `cc_1`; the evaluation code follows Lab 2; `ResidualBlock` and the ResNet structure follow Lab 4 (`lab_04_resnets.ipynb`). The notebook marks each of these in a comment.
- Methods not taught in the course: data augmentation (flips, rotations, per-band brightness jitter), test-time augmentation, and AdamW with a cosine learning-rate schedule.

## Use of LLMs

Claude Code with Claude Opus 5.5 (Anthropic) generated the first draft of the notebook's code. It was also used to iterate submissions and propose improvements, by training the small model on Kaggle and polling the results. The notebook states this in a comment in its first code cell (cell ①).
