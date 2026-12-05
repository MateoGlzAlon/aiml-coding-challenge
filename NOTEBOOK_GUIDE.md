# Guide to `eurosat_colab.ipynb` (both tracks)

This guide explains what each part of the notebook does and why. The notebook serves both tracks: `TRACK` (first line of cell ② at the top) picks the small-track `SmallCNN` or the medium-track `ResNet`, and everything else is shared. It follows the same order as the notebook. Read it next to the notebook: every section here matches a `## N.` heading there. Results quoted here are public Kaggle scores up to submission #27 (7 Oct 2026); the full record is in [SUBMISSIONS.md](SUBMISSIONS.md).

The notebook's *(guide Step N)* references point to `claude_guide/coding_challenge_guide.pdf`, which is not in the repository. Use this file instead.

## The big picture

**The task.** Classify 64×64-pixel Sentinel-2 satellite images into 10 land-cover classes (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake). Kaggle scores the predictions by **accuracy**, the fraction of test images you label correctly. The small track allows at most **1,000,000 model parameters**, the medium track **10,000,000**. Both tracks need a Kaggle submission, the code and the weights.

**The catch: training and test images were processed differently.**

| | Training: EuroSAT | Test: Kaggle |
|---|---|---|
| Images | 27,000, with labels | 4,232, without labels |
| Product level | **L1C**: brightness measured at the top of the atmosphere | **L2A**: the atmosphere's effect has been removed |
| Bands | 13 | 12 (no B10) |

Haze makes L1C images brighter, especially in blue, so the same field looks different in the two sets. This is called a **domain shift**. A model that is 98 % accurate on EuroSAT can be close to useless on the test set: our first submission predicted 93 % of the test images as one class and scored 0.14.

**What the notebook does, in order:**

```
setup → download data → settings → look at the data → split + normalise → feed images to PyTorch
      → build the CNN → train → plot curves → validate → predict the test set → submit → reproduce
```

**Where we stand.** The best score is 0.700. The default settings average about 0.685 over three seeds (0.677–0.695). Twelve later runs (other seeds and one-setting changes) all landed between 0.672 and 0.700; the only clear outlier, label smoothing, scored 0.612. So more tuning is unlikely to help much. What limits the score is the L1C → L2A shift, not the model or the training.

### The 13 Sentinel-2 bands

Each pixel stores 13 brightness values, one per wavelength band, as reflectance × 10,000 (1,000 means 10 % of the light is reflected).

| Band | Wavelength | What it sees | Resolution |
|---|---|---|---|
| B01 | 443 nm, coastal aerosol | haze and aerosols | 60 m |
| B02, B03, B04 | blue, green, red | what your eye sees | 10 m |
| B05, B06, B07 | "red edge" | where vegetation turns bright | 20 m |
| B08, B8A | near-infrared (NIR) | very bright for healthy plants | 10 m, 20 m |
| B09 | 945 nm | water vapour | 60 m |
| B10 | cirrus | thin high clouds (missing from the test set) | 60 m |
| B11, B12 | short-wave infrared | moisture, soil, buildings | 20 m |

The 60 m and 20 m bands are stored upsampled to 64×64 pixels, so they look blurrier than the 10 m bands.

---

## Before Section 0: the two buttons (cells 0–2)

**① Drive** (cell 1) connects Google Drive and prints what is already saved in `MyDrive/eurosat/`: the data cache and the run folders. Run it once per Colab session. Section 0 mounts Drive too, so it does no harm to run both.

**② Run everything** (cell 2) starts with `TRACK = "small"` or `"medium"`, the track to train, and prints it. It runs every code cell of Sections 0–13 in order with `run_sections`, then stops. Press it again for another run: Section 3 makes a new `RUN_NAME`, so each run gets its own folder. It stops on purpose after a full run (with no error shown), so *Runtime → Run all* doesn't run every cell a second time. On Kaggle it does nothing, because Kaggle already runs every cell by itself.

**`run_sections(3, 4, 5, ...)`** runs every code cell under the given `## N.` headings in order, so you don't have to click through them. It finds the cells by their heading numbers, which is why those headings must keep the `## N.` format. It stops at the first cell that fails. Call it in a new cell for a partial rerun, e.g. `run_sections(3, 4, 5, 6, 7, 8)` after changing a setting.

---

## 0. Setup

**What it does.**
- **Imports the libraries:** NumPy, pandas and Matplotlib from the course's first labs; PyTorch from Lab 3.
- **Detects where it runs and picks the folders:**

  | Where | `DATA_DIR` | `WORK_DIR` |
  |---|---|---|
  | Colab | `MyDrive/eurosat/` on Google Drive, which survives when the session ends | `/content/work`, fast but wiped when the session ends |
  | Kaggle | `/kaggle/working`. The cached dataset is found by file name under `/kaggle/input` (`find_kaggle_input`), because Kaggle mounts it at varying depths. | `/kaggle/working/_scratch` |
  | Elsewhere | `$EUROSAT_DATA_DIR`, or `eurosat/` | `$EUROSAT_WORK_DIR`, or `work/` |

- **Chooses the GPU** (`device = "cuda"`) and warns if there is none.
- **Defines `set_seed`.** Python, NumPy and PyTorch all draw random numbers, used for the data split, the starting weights, shuffling and augmentation. Fixing the seed (`SEED = 42`) makes every run with the same settings come out the same.
- **Defines `save_npz`,** which writes `.npz` files in one piece. Writing them directly onto the Drive mount corrupted a file once.

**Why it matters: determinism.** On Kaggle, training is deterministic: the same code and settings give a byte-identical submission. So when you change one setting, the score difference comes from that setting (plus "seed luck", see Section 14).

---

## 1. EuroSAT: download once, cache it

**What it does.**
1. Downloads `EuroSAT_MS.zip` (2.1 GB) from Zenodo.
2. Checks its **MD5 checksum**, a fingerprint that detects a broken download.
3. Unpacks the 27,000 GeoTIFF files.
4. Reads each one with **`rasterio`**, the course's tool from `cc_1`. `rasterio` returns `(bands, H, W)`; `reshape_as_image` turns that into `(H, W, bands)`.
5. Saves everything as one array, `X_ms.npy` (27,000 × 64 × 64 × 13, `uint16`), plus `y.npy` (labels 0–9) and `classes.json` (label number → name).

**Why.** Loading one big `.npy` takes about a minute; reading 27,000 small files every session would take much longer. The cell skips itself when the cache exists. On Kaggle the cache comes from a pre-built private dataset (see [KAGGLE_WORKFLOW.md](KAGGLE_WORKFLOW.md)).

**Channel-last vs channel-first.** NumPy and Matplotlib store images as `(H, W, bands)` ("channel-last"); PyTorch wants `(bands, H, W)`. The notebook keeps channel-last on disk and converts in Section 6.

---

## 2. Kaggle test data: download once, cache it

**What it does.** Downloads the competition files with the Kaggle command-line tool, using your API token. `load_test_arrays` handles both possible layouts: one `.npy` for all images, or one per image. It then converts the result to channel-last `(4232, 64, 64, 12)`. The arrays and `test_ids.npy` are cached like the training data, and `sample_submission.csv` is copied for the format check in Section 11.

**Errors you may see.**
- **403 Forbidden:** you haven't accepted the competition rules.
- **401 Unauthorized:** the token is wrong.

---

## 3. Settings

Every experiment is a change in this one cell. The values are saved with each run in `config.json`, so you always know what produced a result.

### Bands

| Setting | Meaning |
|---|---|
| `TRAIN_BANDS` | Order of the 13 bands in the EuroSAT files. **B8A is stored last**, contrary to what the course's `cc_1` notebook says; the data was checked. |
| `TEST_BANDS` | Order of the 12 bands in the test files: the standard order without B10. |
| `USE_BANDS` | Bands the model actually sees. It may only contain bands from `TEST_BANDS`, so to drop a band, remove it here. |
| `KEEP_TRAIN`, `KEEP_TEST` | Computed from the above: where each used band sits in the training and test arrays. Don't edit them. |

The model must see the **same bands in the same order** in training and test. Mixing the order up is a silent, catastrophic bug.

### How test images are normalised

| Setting | Meaning |
|---|---|
| `NORM_MODE = "train"` | Test images standardised with EuroSAT's per-band mean and std. Scored **0.14**: the test values ended up far outside what the model knew. |
| `NORM_MODE = "separate"` (default) | Test images standardised with **their own** per-band mean and std, which lines up the two distributions. Scored **0.41**, the first big jump. |
| `TEST_OFFSET` | Subtracts a constant from test values. Newer Sentinel-2 products add +1000 to all values; ours don't, so it stays 0. |

### Model

| Setting | Default | Meaning |
|---|---|---|
| `TRACK` | `"small"` | Set in cell ② at the top, not here; Section 3 only checks it. `"small"` trains `SmallCNN` (≤ 1M parameters), `"medium"` trains `ResNet` (≤ 10M). It also prefixes `RUN_NAME` and the file names (`<track>_best.pt`, `submission_<track>.csv`). |
| `WIDTHS` | `(32, 64, 128, 256)` | Small track: number of filters (channels) in each of the 4 blocks. |
| `CONVS` | `(2, 2, 2, 1)` | Small track: convolutions per block. |
| `RES_WIDTHS` | `(64, 128, 256, 384)` | Medium track: channels in each of the 4 residual stages. |
| `RES_BLOCKS` | `(2, 2, 2, 2)` | Medium track: residual blocks per stage. |
| `DROPOUT` | `0.3` | Both tracks: share of features randomly switched off in training. |

The small-track defaults give 588,042 parameters, the medium-track defaults 8,866,442 (with 12 input bands).

### Training

| Setting | Default | Meaning |
|---|---|---|
| `EPOCHS` | 30 | Passes over the training set. |
| `BATCH_SIZE` | 128 | Images per gradient step. |
| `LR` | 1e-3 | Learning rate: the step size of each update. |
| `WEIGHT_DECAY` | 1e-4 | Pulls weights towards zero, a mild brake against overfitting. |
| `OPTIMIZER` | `"adamw"` | `"sgd"` = SGD with momentum, Lab 3's optimiser. |
| `FIT_ON_ALL` | `False` | `True` also trains on the validation images and keeps the last epoch. |
| `LABEL_SMOOTHING` | 0.0 | Trains towards e.g. 90 % instead of 100 % confidence. Not in the course. |

### Augmentation and extra inputs

| Setting | Default | Meaning |
|---|---|---|
| `AUG_RADIOMETRIC` | `True` | Random per-band brightness jitter during training (Section 6). **The most important setting after `NORM_MODE`.** |
| `AUG_GAIN`, `AUG_OFFSET` | 0.2, 0.3 | How strong the jitter is. |
| `ADD_NDVI` | `False` | Adds NDVI as an extra input channel (see Section 5). |
| `PER_IMAGE` | `"off"` | Feeds each band scaled by the image's own percentiles; `"add"` or `"replace"`. |

### Test-time options (not in the course)

| Setting | Default | Meaning |
|---|---|---|
| `ADABN` | `False` | Re-measures the BatchNorm statistics on the test images. |
| `MATCH_PRIOR` | `False` | Forces the predicted class mix to EuroSAT's. |
| `WRITE_VARIANTS` | `False` | Writes CSVs for all four combinations of the two options above. |
| `USE_TTA` | `True` | Test-time augmentation: average predictions over 8 flipped/rotated copies (Section 7). |

### Run control

| Setting | Meaning |
|---|---|
| `SMOKE_TEST` | `True` = 2 epochs on a small subset, to catch bugs fast. Never submit a smoke run. |
| `NUM_WORKERS` | Background processes preparing batches. |
| `RUN_NAME` | `<track>_<date>_<time>`, which names the run's folder. |
| `N_IN` | Computed: the number of input channels the model gets. |

**What the experiments showed about these settings.**

| Change from the defaults | Public score |
|---|---|
| Defaults (3 seeds) | 0.677–0.695 |
| Augmentation 0.1/0.1 | 0.67 |
| Augmentation 0.3/0.5 | 0.681 |
| Augmentation 0.2/0.4 or 0.3/0.3 | 0.700 (a tie with the defaults, given the seed spread) |
| Drop B01 and B09 | 0.58–0.61 |
| Drop only B01 | 0.672 |
| Drop only B09 | 0.691 (tie) |
| `ADD_NDVI` | 0.640 |
| `PER_IMAGE = "add"` | 0.599 |
| `ADABN` | 0.678 |
| `MATCH_PRIOR` | 0.580 |
| `LABEL_SMOOTHING = 0.1` | 0.612 |
| `FIT_ON_ALL`, 50 epochs, LR 3e-3 / 3e-4, batch size 64 | 0.677–0.695 (no change) |

---

## 4. Load and look at the data

**What it does.** Loads the cached arrays into memory (about 3.7 GB) and shows three checks. Do them every time you change bands or normalisation.

1. **Per-band statistics, training vs test.** This is where you see the domain shift in numbers. Measured in training standard deviations, the test means are off by about **−3.9 in B01**, **+3.7 in B09** and **−2.1 in B02** (blue). The other bands are within about ±1. Haze explains the visible bands: L1C includes the light scattered by the atmosphere, L2A has it removed, so test images are darker in blue.
2. **Band profile.** The median value per band for training and test. The *levels* differ (that is the shift), but the *shape* should match: both curves should rise into the near-infrared and fall at B11/B12. A spike in one curve only would mean the band order is wrong.
3. **Pictures.** True-colour composites (B04, B03, B02) of three training images per class, plus ten test images. Each band is stretched between its 2nd and 98th percentile with `normalize_for_display`, a function from the course's `cc_1` notebook. That stretch hides brightness differences, so use the pictures only to check that both sets look like normal aerial photos. Purple or green test images would mean a wrong band order.

---

## 5. Validation split and normalisation

### The split

`train_test_split` (from Lab 2) holds back 20 % of EuroSAT (5,400 images) as a **validation set**. The model never trains on these, so they show how well it does on images it hasn't seen. The split is:
- **stratified:** every class keeps its share in both parts;
- **seeded:** every run and every teammate gets the same split.

**The limit of validation.** Validation images come from EuroSAT (L1C), just like the training images, so validation accuracy **cannot see the domain shift**. It is about 98 % in every run, while public scores range from 0.14 to 0.70. Only the Kaggle score tells you whether a change helps on the test data.

### Standardisation

Per band: `z = (x − mean) / std`. After this every band has mean about 0 and spread about 1, so no band dominates just because its raw numbers are larger. Training statistics come from a sample of 3,000 training images (`band_stats`). Test statistics depend on `NORM_MODE` (Section 3).

### NDVI

The Normalised Difference Vegetation Index from `cc_1`: NDVI = (B08 − B04) / (B08 + B04).
- **Values:** it ranges from −1 to 1. It is high for vegetation (bright in near-infrared, dark in red) and around 0 or negative for water and buildings.
- **Here:** the notebook computes its statistics always, but uses it only with `ADD_NDVI`. It didn't help, probably because removing the atmosphere changes NDVI too.

---

## 6. Feeding images to PyTorch

### The Dataset

A **`Dataset`** (Lab 3) tells PyTorch how to fetch image number *k*. `EuroSATDataset.__getitem__`:

1. **Selects the bands** and subtracts `TEST_OFFSET`.
2. **Standardises** with the given mean and std. With `PER_IMAGE` or `ADD_NDVI`, it adds those channels.
3. **Converts** to a `float32` tensor of shape `(channels, 64, 64)`.
4. **For training images only (`augment=True`), applies random augmentation.** The model then sees a slightly different version of each image every epoch, which teaches it what *doesn't* matter:
   - **Flip and rotation:** a mirror image half the time, then a rotation by 0/90/180/270°. Satellite images have no "up", so a rotated forest is still a forest.
   - **Radiometric jitter:** each band is multiplied by `1 + N(0, AUG_GAIN)` and shifted by `N(0, AUG_OFFSET)`, both random per image and per band. This imitates the brightness differences between L1C and L2A. It took the score from 0.41 to 0.67, and 0.70 with the current strength. Too much (0.3/0.5) starts to wash out real differences between classes.
5. **Returns** `(image, label)`; test images have label −1.

### The DataLoader

A **`DataLoader`** groups images into mini-batches of `BATCH_SIZE` and shuffles the training set each epoch. Background worker processes prepare batches while the GPU trains. They are started with "fork" so they share the big image arrays instead of copying them.

**CHECK:** the printed test batch should have mean about 0 and std about 1.

---

## 7. The model

### Architecture

A small **convolutional neural network (CNN)**:

```
12×64×64 → [block 1] 32×32×32 → [block 2] 64×16×16 → [block 3] 128×8×8 → [block 4] 256×4×4
         → global average pooling (256 numbers) → dropout → linear layer → 10 class scores
```

**Each block** (`conv_block`) contains:
- **3×3 convolutions** (one or two, per `CONVS`). A convolution slides small learned filters over the image to detect local patterns: edges, textures, field boundaries. Deeper blocks combine these into larger patterns, such as roads or buildings.
- **BatchNorm** after each convolution: it re-centres and re-scales the activations, which makes training faster and more stable. It keeps running averages of the statistics it saw in training; AdaBN replaces those with test-set values.
- **ReLU:** sets negative values to zero, which lets the network learn non-linear patterns.
- **2×2 max pooling** at the end of the block: halves height and width, keeping the strongest response in each 2×2 patch.

**After the blocks:**
- **Global average pooling** turns each of the 256 feature maps into one number, the average over the remaining 4×4 positions.
- **Dropout** randomly zeroes 30 % of those 256 numbers during training, so the model can't rely on any single feature.
- **A linear layer** (`nn.Linear`, Lab 3) maps them to 10 **logits**, one raw score per class. The highest wins; `softmax` turns them into probabilities.

### Medium track: `ResNet`

With `TRACK = "medium"` the notebook trains a **residual network** built like Lab 4 (`lab_04_resnets.ipynb`):

```
12×64×64 → stem conv (stride 2) 64×32×32 → stage 1 64×32×32 → stage 2 128×16×16 → stage 3 256×8×8 → stage 4 384×4×4
         → global average pooling (384 numbers) → dropout → linear layer → 10 class scores
```

- **Residual block** (`ResidualBlock`): conv → BatchNorm → ReLU → conv → BatchNorm, then the block's input is **added** to the result (the *skip connection*) before a final ReLU. The block only has to learn a correction to its input, which lets much deeper networks train well (Lab 4).
- **Downsample:** where a block changes the number of channels or the size, the input goes through a 3×3 convolution with BatchNorm first so the two can be added, as in Lab 4.
- **Differences from Lab 4:** 12 input bands instead of 3 colours; a stride-2 first convolution and stride 2 at the start of stages 2–4, so the size goes 64 → 32 → 16 → 8 → 4 like the small CNN (Lab 4's CIFAR model keeps strides at 1); the stride sits on the block's first convolution only; and global average pooling replaces Lab 4's fixed `AvgPool2d(8)` + `Linear(1024)`.

`build_model(n_in, cfg)` picks the model from `cfg["TRACK"]`. Sections 8, 11 and 13 all use it, so Section 13 rebuilds whichever model a saved run used.

### Parameter count

`count_params` counts every weight. The `assert` stops the notebook above the track's limit (`MAX_PARAMS`: 1,000,000 small, 10,000,000 medium). **Keep this cell**: the TAs check it. The defaults have 588,042 (small) and 8,866,442 (medium).

### Prediction helpers

These are defined here so that Section 13 works without training:

| Helper | What it does |
|---|---|
| `predict_proba` | Puts the model in **evaluation mode** (dropout off, BatchNorm frozen; forgetting this is a classic bug) and returns class probabilities. With **TTA** it averages 8 versions of each image: 4 rotations × with/without mirror. That costs no parameters and smooths out unlucky predictions. |
| `adapt_bn` | AdaBN: re-measures BatchNorm statistics on the test images. Not in the course; it scored 0.678, below the defaults, so it is off. |
| `match_prior` | Rescales class probabilities until the average predicted mix equals EuroSAT's. Not in the course; it scored 0.580. This showed that **the test set's class mix is not EuroSAT's**. |
| `make_submission` | Turns probabilities into the `test_id,label` table Kaggle expects. |
| `class_mix_gap` | How far the predicted class mix is from EuroSAT's; a sanity check only (Section 11). |

---

## 8. Training

### One epoch

`run_epoch` makes one pass over a loader. With an optimiser it **trains**: for each batch it computes the predictions, then the loss, then the gradients (`loss.backward()`), then updates the weights (`optimizer.step()`). Without an optimiser it only **measures** loss and accuracy.

### The full training run

`fit` repeats `run_epoch` for `EPOCHS` epochs:

- **Loss:** `nn.CrossEntropyLoss`, the standard classification loss from Lab 3. It is small when the model gives the correct class a high probability.
- **Optimiser:** **AdamW** by default, an adaptive version of gradient descent with weight decay. `OPTIMIZER = "sgd"` uses SGD with momentum instead.
- **Learning-rate schedule:** **cosine annealing** lowers the learning rate smoothly from `LR` to almost 0 over the epochs. That means big steps early and fine adjustments at the end.
- **Checkpointing:** after every epoch it measures the validation set and saves the weights (`<track>_best.pt`, e.g. `small_best.pt`) whenever validation accuracy is the best so far. **That file is your model**, even if later epochs got worse. With `FIT_ON_ALL` the last epoch is kept instead, because the validation images are then part of training.

### The run folder

The last cell creates the run's folder `runs/<RUN_NAME>/`. It saves `config.json` and the normalisation statistics (`norm_stats.npz`, needed to reproduce the CSV), seeds everything, builds a fresh model, trains it and saves `history.csv`. An epoch takes about 13 s on Kaggle's GPU, so a full run takes about 8 minutes of training plus loading time.

---

## 9. Training curves

**What to look for:**
- Loss and accuracy per epoch, for training and validation. The training loss should go down.
- **Overfitting** shows as training accuracy still climbing while validation accuracy stalls or drops: the model is memorising instead of learning.
- With augmentation, training accuracy is usually *below* validation accuracy early on. That's normal, because the training images are made harder on purpose.

The rubric asks for this plot (`curves.png`) for both tracks.

---

## 10. Validation accuracy and confusion matrix

**What it does.**
1. Reloads the **best** checkpoint and predicts the validation set with TTA.
2. Reports accuracy with the Lab 2 tools: `metrics.accuracy_score`, and `classification_report` for precision, recall and F1 per class.
3. Draws the **confusion matrix**: how often each true class is predicted as each class.

**Reading the matrix.** As in Lab 2, the matrix is transposed: **true labels on the x-axis, predicted labels on the y-axis**. Correct predictions are on the diagonal; off-diagonal cells show which classes get mixed up, e.g. AnnualCrop ↔ PermanentCrop. That is good material for the slides.

**Remember:** about 98 % here says nothing about the test set (Section 5).

---

## 11. Predict the test set and write the submission CSV

**What it does.**
1. Predicts the 4,232 test images and translates label numbers back to class names with the **same** `CLASSES` list.
2. Sorts the rows by `test_id` and checks the format against `sample_submission.csv`.
3. Saves `submission_<track>.csv`.

**The class-mix table: the most useful check.** It shows how many test images went to each class.
- **Collapse:** if almost everything lands in one or two classes, something is broken, such as the band order or the normalisation.
- **The SeaLake share:** the best submissions (0.68–0.70) all put **23.5–24.5 % of test images in SeaLake**. Runs at about 22.5 % scored 0.67–0.68, and the bad ones put far fewer there: label smoothing 15.7 % (0.612), per-image scaling 16.8 % (0.599), NDVI 19.3 % (0.640). Across 17 submissions, *public score ≈ 1.03 × SeaLake share + 0.44*, with correlation 0.98. **Check the SeaLake share before submitting;** well below about 24 % predicts a drop. The overnight driver skips runs below 21 % automatically.

**Why that relation exists.** About 360 test images sit on a fragile boundary between SeaLake and HerbaceousVegetation, and they really are SeaLake. Changes that move them to HerbaceousVegetation lose about one point of accuracy per percentage point moved.

**The class-mix gap** compares the predicted mix with EuroSAT's. It is **not** a quality score: the test set's true mix differs from EuroSAT's, and forcing EuroSAT's mix dropped the score to 0.580.

With `ADABN`, the adapted weights are saved as `<track>_best_adabn.pt`. With `WRITE_VARIANTS`, the cell also writes one CSV per test-time combination.

---

## 12. Submit to Kaggle and log the experiment

**What it does.** With `SUBMIT = True`, it uploads the CSV to Kaggle with a message listing the settings, then appends a line to `experiment_log.csv`. Smoke-test runs are never submitted. On Kaggle, `SUBMIT` is forced to `False`; you submit afterwards from your machine (see [KAGGLE_WORKFLOW.md](KAGGLE_WORKFLOW.md)).

**Watch out on Colab.** The notebook ships with `SUBMIT = True`, so running it top to bottom on Colab submits automatically. The team has 15 submissions per day. Set it to `False` while experimenting.

**Every submission is documented:** an entry in [SUBMISSIONS.md](SUBMISSIONS.md), and a folder `submissions/<track>/NNN_<run>/` (`small/` or `medium/`) with the notebook, the CSV, the config and the weights, made with `make archive` right after submitting.

---

## 13. Reproduce a submission from saved weights

**What it does.** Rebuilds the test predictions of any finished run from its saved files alone (`config.json`, `norm_stats.npz`, `<track>_best.pt`; the track is read from `config.json`) and compares them with the CSV saved at the time. It should print `identical to the saved CSV: True`. The rubric requires that your code reproduces the submitted CSV, and the TAs will test the weights you hand in.

**In a fresh session:** run Sections 0–7 (no training needed), set `REPRO_RUN` to the run's folder, then run this cell.

---

## 14. What to try next

The notebook's text here dates from 5 Oct; the current state is in [SUBMISSIONS.md](SUBMISSIONS.md).

- **Seed noise is larger than the notebook says.** The same settings with seeds 42, 7 and 123 scored 0.695, 0.682 and 0.677: a spread of about 0.018. So a change has to gain more than about 0.015–0.02 before you can believe it. #9's 0.695 was a lucky draw.
- **Tuning is used up.** Twelve runs (other seeds and one-setting changes) landed between 0.672 and 0.700. Validation accuracy didn't track the public score.
- **Further gains need a better way to bring the test images to EuroSAT's distribution,** not more tuning. Histogram matching is the main candidate; it is described in [proposals/score_improvements.md](proposals/score_improvements.md) and is not taught in the course, so agree on it with the team first. Aligning the CNN with Lab 4 is the course-side task.

---

## Glossary

| Term | Meaning |
|---|---|
| L1C / L2A | Sentinel-2 processing levels: L1C is brightness at the top of the atmosphere; L2A has the atmosphere's effect removed. |
| Domain shift | Training and test data differ systematically, so a model trained on one does worse on the other. |
| Band | One wavelength range the satellite measures; each pixel has one value per band. |
| Standardise | Subtract the mean and divide by the standard deviation, per band. |
| Augmentation | Random changes to training images (flips, rotations, brightness) so the model learns to ignore them. |
| Epoch | One pass over the whole training set. |
| Batch | The group of images used for one weight update. |
| Logits | The raw class scores the model outputs; softmax turns them into probabilities. |
| Checkpoint | Saved model weights (`<track>_best.pt`). |
| Overfitting | Learning the training images by heart instead of general patterns. |
| TTA | Test-time augmentation: average predictions over flipped/rotated copies. |
| Public / private leaderboard | Kaggle scores part of the test set publicly and the rest privately. **The private score decides the final ranking**, so don't over-tune to small public gains. |

## Files a run produces

Each run writes to `runs/<RUN_NAME>/`. On Kaggle that folder ends up in `kaggle_runs/<stamp>/runs/<RUN_NAME>/` on this machine.

| File | Contents |
|---|---|
| `config.json` | All settings of the run |
| `norm_stats.npz` | Normalisation statistics (needed by Section 13) |
| `<track>_best.pt` | The best weights; `<track>_best_adabn.pt` with AdaBN |
| `history.csv`, `curves.png` | Loss and accuracy per epoch |
| `confusion_matrix.png` | Validation confusion matrix |
| `submission_<track>.csv` | The test predictions to submit |

`experiment_log.csv`, one level up, gets one line per run.
