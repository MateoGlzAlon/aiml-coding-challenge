# CLAUDE.md

## Project

EuroSAT land-cover coding challenge for the HSG course 7,854,1.00 Machine Learning (Fall 2026). Team of three, scored on Kaggle by accuracy; the **private** leaderboard decides the ranking.

- **Training data:** EuroSAT MS: Sentinel-2 **L1C** (top of atmosphere), 13 bands, 64×64, 10 classes.
- **Test data:** 4,232 Kaggle images: **L2A** (atmosphere removed), 12 bands (no B10), `.npy`.
- **Tracks:** small ≤ 1M parameters, medium ≤ 10M. Both tracks need a Kaggle submission, the code and the model weights.
- **Dates:** mid-term check-in 9 Nov 2026; final Kaggle submission, code and slides due 13 Dec 2026, 23:59; presentation 14 Dec.
- **Brief:** `ML-2026-Lab-02-Coding-Challenge.pdf` (grading rubric on slide 21).

Files:

- `eurosat_colab.ipynb`: the pipeline for both tracks; `TRACK` (first line of cell ② at the top) picks `"small"` (`SmallCNN`) or `"medium"` (`ResNet`, Lab 4). It runs in Colab, with data cached on Google Drive (`MyDrive/eurosat/`).
- `NOTEBOOK_GUIDE.md`: section-by-section explanation of the notebook for the team. Update it when a section or a setting changes.
- `proposals/`: written improvement proposals.
- `final_submission/`: the Canvas package (README, requirements, notebook copy, CSVs and checkpoints of #22 small and #28 medium). `make final-submission` refreshes the notebook copy and builds `final_submission.zip`.
- `ML2026-Lab/`: git submodule with the official course labs. Read-only; never edit it.

## Rule: use the course's tools and methods

The notebooks must use the tools and methods taught in the course repository `ML2026-Lab/` (https://github.com/HSG-AIML-Teaching/ML2026-Lab).

- **Before adding or changing a method,** update the submodule (see below) and look up how the labs do it. Follow their API choices and style.
- **If the course doesn't cover a step yet,** keep the code standard and minimal, and note that it must be aligned once the matching lab is published.
- **Never quietly add a technique the course doesn't teach.** Name it, say the course doesn't cover it, and let the user decide.
- **When a new lab lands,** compare the notebook with it, propose alignments, and update the table below.

What the course covers so far (as of 2026-12-05: labs 101–103, `cc_1`, Labs 2–4; Labs 5–8 are published but not yet compared with the notebook):

| Step | Course tool | Where |
|---|---|---|
| Read EuroSAT GeoTIFFs | `rasterio`: `rio.open(...).read()` + `rasterio.plot.reshape_as_image` | `cc_1` |
| Display multispectral images | `normalize_for_display`: each band scaled between its 2nd and 98th percentile | `cc_1` |
| Band arithmetic | NDVI = (B8 − B4) / (B8 + B4) | `cc_1` |
| Train/evaluation split | `sklearn.model_selection.train_test_split`, `random_seed = 42` | Lab 2 |
| Feature scaling | `sklearn.preprocessing.MinMaxScaler` | Lab 2 |
| Classical classifier | `sklearn.svm.SVC` (linear / rbf / poly, `C`, `gamma`); HOG features with `skimage.feature.hog` | Lab 2 |
| Evaluation | `metrics.accuracy_score`, `classification_report`, `confusion_matrix` drawn with `sns.heatmap(mat.T, ..., cmap='BuGn_r')` | Lab 2 |
| PyTorch basics | `nn.Module` models, `nn.Linear`, `nn.ReLU`, `nn.CrossEntropyLoss`, `torch.optim.SGD` (Adam, weight decay and learning-rate schedulers are named in the text), `Dataset`/`DataLoader`, `transforms.ToTensor`, `model.train()`/`model.eval()`, `torch.save`/`torch.load` | Lab 3 |
| CNNs | `nn.Conv2d`, `nn.MaxPool2d`, `nn.ReLU`, `nn.Linear`, `nn.CrossEntropyLoss`, `optim.Adam`, confusion matrix (`lab_04_cnn`); custom `Dataset` subclass (`lab_04_custom_datasets`); `ResidualBlock` (conv-BN-ReLU-conv-BN + skip, 3×3-conv `downsample`), `nn.BatchNorm2d`, `optim.SGD` (`lab_04_resnets`) | Lab 4 |
| Libraries | numpy, pandas, matplotlib, seaborn, scipy, scikit-image, PIL, torch, torchvision, rasterio (`ML2026-Lab/requirements.txt`) | — |

Published but not reviewed here: Lab 5 RNN/LSTM; Lab 6 attention; Lab 7 k-means/EM; Lab 8 autoencoders. Planned: Lab 9 transfer learning and self-supervised learning (7 Dec), relevant to a pretrained medium-track model.

**Written before the PyTorch labs.** Notebook Sections 6–8 (Dataset/DataLoader, CNN, training loop) predate Labs 3–4. Their Dataset/DataLoader, loss and train/eval structure match Lab 3. The medium-track `ResNet` (Section 7) follows `lab_04_resnets`; the small-track `SmallCNN` uses only Lab 4 layers but has not been compared with `lab_04_cnn` in detail.

**Not seen in the course yet; flag before relying on them:**

- **In the notebook already:** data augmentation (flips, rotations, radiometric jitter) and test-time augmentation (TTA); Lab 4 does not cover them (it only uses `CenterCrop`/`Normalize`). Convolutions and BatchNorm are now covered by Lab 4. AdamW and the cosine schedule are only named in Lab 3's text, not used in its code.
- **Proposed in `proposals/score_improvements.md`:** histogram matching, AdaBN, pseudo-labelling, EMA and mixed precision.

**Known discrepancy:** `cc_1` lists the EuroSAT band order as B1–B8, B8A, B9–B12, but the data stores **B8A last**. `TRAIN_BANDS` in Section 3 was checked against the data; keep it.

## Updating the course material (weekly)

```bash
make status    # checked-out course commit, and how many new commits are available
make update    # pull the latest labs (tracks main), list what changed, stage the submodule
git commit -m "Update course material"
```

After a fresh clone, run `make setup` (or clone with `--recurse-submodules`).

## Notebook conventions

- **Section headings:** sections are markdown headings `## N. Title`. `run_sections(...)` finds cells by these numbers, so keep the format.
- **Settings:** all settings live in Section 3 and are saved to each run's `config.json`.
- **Documentation:** the notebook's markdown and comments document the submission for the graders (approach, results, reproduction), not how to use the notebook. Team instructions belong in `NOTEBOOK_GUIDE.md`.
- **Parameter limit:** Section 7 asserts the track's limit (`MAX_PARAMS`: 1,000,000 small, 10,000,000 medium). Keep it; the TAs check it.
- **Tracks:** `TRACK` is the one setting outside Section 3: it is the first line of cell ② ("Run everything") at the top, so it's the first thing to change; Section 3 only checks it. It prefixes `RUN_NAME` and the run files (`<track>_best.pt`, `submission_<track>.csv`); the scripts read the track from the run's `config.json`. A medium experiment in the queue is `"overrides": {"TRACK": "\"medium\""}`; a one-off medium run is `make submit TRACK=medium` (or `scripts/kaggle_run.py --set 'TRACK="medium"'` without `--submit`).
- **Reproducibility:** Section 13 must rebuild the submitted CSV from the run's saved files (rubric). Anything a new test-time step needs (statistics, lookup tables, adapted weights) must be saved in `RUN_DIR` and loaded there.
- **Saving `.npz` files:** write them to Drive only with `save_npz` (Section 0). A plain `np.savez` on the Drive mount corrupted `norm_stats.npz` once.
- **Band selection:** `USE_BANDS` may only contain bands listed in `TEST_BANDS`. Drop bands there, not in `KEEP_TRAIN` / `KEEP_TEST`.
- **Judging changes:** judge changes aimed at the train/test difference by the Kaggle score. Validation accuracy can't see the L1C → L2A shift. The class-mix gap in Section 11 is only a sanity check against collapsing onto one class: the test set's class mix differs from EuroSAT's (submission #15), so a lower gap does not mean a better model.
- **Determinism:** training on Kaggle is deterministic for the same code and settings (#9 was reproduced byte-for-byte). A one-setting change from the best run therefore isolates that setting's effect, up to seed luck.
- **Submissions:** every Kaggle submission gets an entry in `SUBMISSIONS.md` (what changed since the previous submission, the settings, validation accuracy, class-mix gap and public score), and a folder `submissions/<track>/NNN_<run>/` (`small/` or `medium/`) made with `make archive` right after submitting (`scripts/archive_latest.py`: downloads the submitted CSV from Kaggle, copies the notebook, writes the README and the `SUBMISSIONS.md` entry). The folder holds the notebook that produced it, the CSV, the config and the weights (weights local only), so the submission can be replicated. Kaggle runs keep their exact pushed notebook as `kaggle_runs/<stamp>/pushed_notebook.ipynb`.

## Environment

The notebook runs on Colab with a T4 GPU, and the data lives on the user's Google Drive. This machine has neither the data nor torch or pandas, so notebook changes can't be run locally. Check that edited cells parse and test pure-numpy helpers locally.

To actually run a change, push the notebook to the Kaggle GPU kernel with `.venv/bin/python scripts/kaggle_run.py` (see `KAGGLE_WORKFLOW.md`). Results land in `kaggle_runs/<timestamp>/`. There is **one shared kernel**: never push while another session's run is in progress, because both sessions then pull the same output. Submit to Kaggle only with the user's OK; the daily cap is shared by the team.

For unattended experiments, use `/submit-answers` (`.claude/commands/submit-answers.md`). It drives `scripts/experiment_queue.py`, which:

- trains each experiment in `experiments/queue.json` as a variant notebook, without touching the root notebook;
- submits within the daily budget, keeping 3 per day for teammates;
- logs to `experiments/results.csv` and `SUBMISSIONS.md`.

The notebook is stored as Colab JSON (indent 2, no trailing newline). Edit it through a JSON load and dump, not by hand.
