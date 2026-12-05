# Kaggle submissions — both tracks

One entry per Kaggle submission: what changed since the previous submission, the settings, and the results. Add an entry every time you submit. Scores are **public** leaderboard accuracy; the private leaderboard decides the final ranking.

- **Track:** the run name says it: `small_…` runs are small-track (≤ 1M parameters), `medium_…` runs medium-track (≤ 10M). Both tracks submit to the same competition. #1–#27 are all small-track.
- **Run folders:** `kaggle_runs/<timestamp>/runs/<RUN_NAME>/` (Kaggle runs, on this machine) or `MyDrive/eurosat/runs/<RUN_NAME>/` (Colab runs). Each has `config.json`, the weights and the CSV.
- **Replicating a submission:** from #9 on, `submissions/<track>/NNN_<run>/` (`small/` or `medium/`) holds the notebook (outputs stripped), the submitted CSV, `config.json` and the weights (weights local only). #1–#8 can't be replicated exactly: their notebooks weren't kept, and they used older data-loading code whose random augmentation differs.
- **Archiving:** right after submitting, run `make archive` (`N=3` for the latest 3). It downloads the submitted CSV from Kaggle, copies the notebook, writes the folder's README with the settings and adds the entry here; fill in its "change / conclusion" line by hand. For Colab runs it copies the repo's notebook as it is then, and the config and weights only once the run folder is downloaded to `colab_runs/`.
- **Class-mix gap:** how far the predicted test class mix is from EuroSAT's (Section 11 of the notebook). If the test set has EuroSAT's mix, accuracy is at most 1 − gap. Lower is better.

## Overview

| # | Time (UTC) | Run | Change vs. previous submission | Val acc | Mix gap | Public |
|---|---|---|---|---|---|---|
| 1 | 10-05 07:52 | `small_20261005_072538` | First real run (`NORM_MODE="train"`) | 0.9874 | — | 0.1418 |
| 2 | 10-05 10:42 | `small_20261005_103129` | `NORM_MODE="separate"` | 0.9878 | — | 0.4076 |
| 3 | 10-05 10:55 | `small_20261005_104424` | `AUG_RADIOMETRIC=True` (gain/offset 0.1/0.1) | 0.9856 | — | 0.6654 |
| 4 | 10-05 11:28 | `small_20261005_111722` | Repeat of the 12-band setup (details not recorded) | 0.9863 | — | 0.6593 |
| 5 | 10-05 11:45 | `small_20261005_113537` | Dropped B01, B09 (10 bands) | 0.9856 | — | 0.6069 |
| 6 | 10-05 12:25 | `small_20261005_121606` | 10 bands again (details not recorded) | 0.9865 | — | 0.5770 |
| 7 | 10-05 12:50 | `small_20261005_123950` | Back to 12 bands | 0.9848 | — | 0.6729 |
| 8 | 10-05 18:38 | `small_20261005_183041` | First run on Kaggle; same settings as #3 | 0.9867 | 0.239 | 0.6701 |
| 9 | 10-05 19:32 | `small_20261005_192446` | Stronger augmentation 0.2/0.3 (see below) | 0.9819 | 0.242 | **0.6954** |
| 10 | 10-05 19:49 | `small_20261005_192446` | Duplicate of #9 (two sessions submitted the same run) | 0.9819 | 0.242 | 0.6954 |
| 11 | 10-05 19:59 | `small_20261005_195110` | Augmentation 0.3/0.5 (stronger than #9) | 0.9800 | 0.212 | 0.6809 |
| 12 | 10-05 20:12 | `small_20261005_200237` | Back to 0.2/0.3, plus NDVI channel | 0.9824 | 0.278 | 0.6401 |
| 13 | 10-05 20:47 | `small_20261005_202928` | NDVI off; per-image scaling added (`PER_IMAGE="add"`) | 0.9843 | 0.209 | 0.5994 |
| 14 | 10-05 20:59 | `small_20261005_205022` | #9's exact model + **AdaBN** at test time (not in the course) | 0.9819 | 0.176 | 0.6776 |
| 15 | 10-05 21:00 | `small_20261005_205022` | #9's exact model + **class-prior matching** (not in the course) | 0.9819 | 0.070 | 0.5803 |
| 16 | 10-06 10:50 | `small_20261006_104245` | Label smoothing 0.1 (auto, not in the course) | 0.9828 | 0.231 | 0.6121 |
| 17 | 10-06 11:00 | `small_20261006_105134` | Same settings, seed 7 instead of 42 (auto) | 0.9861 | 0.232 | 0.6823 |
| 18 | 10-06 11:14 | `small_20261006_110409` | Train on train + validation images (last epoch kept) (auto) | 0.99 | 0.228 | 0.6883 |
| 19 | 10-06 11:35 | `small_20261006_112753` | Drop only B09 (keep B01) (auto) | 0.9835 | 0.239 | 0.6907 |
| 20 | 10-06 11:43 | `small_20261006_113613` | Augmentation offset 0.4 (gain stays 0.2) (auto) | 0.9807 | 0.248 | **0.7000** |
| 21 | 10-06 22:06 | `small_20261006_215417` | 50 epochs instead of 30 (auto) | 0.9867 | 0.234 | 0.6954 |
| 22 | 10-06 22:15 | `small_20261006_220714` | Augmentation gain 0.3 (offset stays 0.3) (auto) | 0.9831 | 0.253 | **0.7000** |
| 23 | 10-07 08:20 | `small_20261006_221615` | Learning rate 3e-3 instead of 1e-3 (auto) | 0.9822 | 0.266 | 0.6940 |
| 24 | 10-07 08:31 | `small_20261007_082117` | Batch size 64 instead of 128 (auto) | 0.9839 | 0.256 | 0.6766 |
| 25 | 10-07 08:40 | `small_20261007_083302` | Drop only B01 (keep B09) (auto) | 0.9839 | 0.207 | 0.6720 |
| 26 | 10-07 08:51 | `small_20261007_084051` | Same settings, seed 123 instead of 42 (auto) | 0.9852 | 0.228 | 0.6771 |
| 27 | 10-07 09:01 | `small_20261007_085240` | Learning rate 3e-4 instead of 1e-3 (auto) | 0.9807 | 0.241 | 0.6893 |
| 28 | 12-05 17:11 | `medium_20261205_165802` | **First medium-track run:** `TRACK="medium"` (ResNet, 8.87M params), otherwise the small defaults | 0.9809 | 0.264 | 0.6813 |
| 29 | 12-05 18:39 | `small_20261205_182903` | First Colab run of `eurosat_colab.ipynb` (small track, notebook defaults) | 0.9826 | 0.249 | 0.6841 |
| 30 | 12-05 18:59 | `medium_20261205_184256` | Same notebook in Colab, `TRACK="medium"` (repeat of #28) | 0.9780 | 0.246 | 0.6804 |

**What we have learned so far:**

- **Standardising test images separately** (#1 → #2) and **brightness augmentation** (#2 → #3) gave the big jumps.
- **Dropping B01/B09 hurt** (#5, #6 vs #3, #4, #7), and **B01 is the band that matters:** dropping B01 alone cost 0.024 (#25), dropping B09 alone tied (#19).
- **Stronger augmentation helped up to a point:** 0.2/0.3 gained +0.025 (#8 → #9), but 0.3/0.5 gave back 0.015 (#11). Between those, it is flat: 0.2/0.4 (#20) and 0.3/0.3 (#22) both scored 0.700.
- **The NDVI channel hurt** (#12, −0.055 vs #9).
- **Per-image scaling hurt badly** (#13, −0.096 vs #9), even though it makes the input immune to whole-image brightness changes.
- **The test set's class mix is not EuroSAT's.** Forcing EuroSAT's mix onto #9's predictions dropped the score from 0.695 to 0.580 (#15). The test set probably really contains more SeaLake and PermanentCrop than EuroSAT.
- **So the class-mix gap is not a quality score**, only a sanity check against collapsing onto one or two classes. Lower gaps went with *lower* scores in #11, #13, #14 and #15.
- **AdaBN didn't help** (#14, −0.018).
- **Current notebook defaults = #9** (12 bands, `NORM_MODE="separate"`, augmentation 0.2/0.3, no NDVI). The highest public score is 0.7000, reached by #20 (augmentation offset 0.4) and #22 (gain 0.3), but +0.005 is within seed noise, so the defaults were not changed.
- **Hyperparameters have stopped moving the score.** Twelve runs with one-setting changes or a different seed landed between 0.672 and 0.700 (#9, #17–#27), while validation accuracy ranged 0.981–0.987 (leaving out #18, which trained on the validation images) with no relation to the public score (#21 had the best validation and an average public score). The model is limited by the L1C → L2A shift, not by training. Further gains probably need a change in how the test images are brought to EuroSAT's distribution (e.g. histogram matching, proposed in `proposals/score_improvements.md`, not in the course), not more tuning.
- **Run-to-run noise:** identical settings varied by about ±0.007 (#3, #4, #7, #8). **Three seeds of the default settings scored 0.695, 0.682 and 0.677** (#9, #17, #26): a spread of 0.018 around a mean of 0.685, so differences smaller than ~0.015–0.02 are not meaningful, and #9's 0.695 is a lucky draw rather than the defaults' true level. The seed differences are explained by the SeaLake share too (#26: 22.7 %).
- **The SeaLake / HerbaceousVegetation boundary is the fragile spot.** About 360 test images (8.5 %) that #9 calls SeaLake really are SeaLake: label smoothing moved them to HerbaceousVegetation and lost 0.083 (#16). Across the archived submissions up to #23, every one that scored 0.67 or more put **23.5–24.5 % of the test images in SeaLake** (#8, #9, #11, #14, #17–#23). Every low scorer put fewer there: NDVI 19.3 % (#12, 0.640), per-image scaling 16.8 % (#13, 0.599), prior matching 13.4 % (#15, 0.580), label smoothing 15.7 % (#16, 0.612). SGD (13.2 %) and the wider network (14.1 %) did the same, and validation accuracy (0.98 in all of them) gives no warning. **Check a new run's SeaLake share in Section 11 before submitting:** well below ~24 % predicts a large drop. SGD and the wider network were trained but not submitted for this reason (see below). **The relation is close to linear** (2026-10-07, all 17 archived submissions #9–#25): public ≈ 1.03 × SeaLake share + 0.44, correlation 0.98. Each percentage point of test images moved out of SeaLake costs about one point of accuracy, so almost every image a good run calls SeaLake is SeaLake. Even small drops show: #24 (22.4 %) and #25 (22.8 %) scored 0.672–0.677. **It predicts new runs:** made before submitting, the fit expected 0.675 for `seed-123` (#26, actual 0.677) and 0.692 for `lr-3e-4` (#27, actual 0.689). Since 2026-10-07, `scripts/experiment_queue.py` checks this itself: runs predicting less than 21 % SeaLake (`--min-sealake`, between the worst good run at 23.5 % and the best bad one at 19.3 %) are marked `skipped` instead of submitted.
- **Label smoothing 0.1 hurt badly** (#16, −0.083). **Smaller losses:** batch size 64 (#24, −0.019 vs #9), dropping only B01 (#25, −0.024 vs #9); both through a lower SeaLake share. **Ties:** `FIT_ON_ALL` (#18, −0.007), dropping only B09 (#19, −0.005), augmentation offset 0.4 (#20, +0.005), 50 epochs (#21, ±0.000 vs #9), augmentation gain 0.3 (#22, +0.005), learning rate 3e-3 (#23, −0.001 vs #9) and 3e-4 (#27, −0.006 vs #9).

## Details

### #1–#7 (Colab, before this log existed)

Reconstructed from the Kaggle submission messages. Only the band count, `NORM_MODE`, TTA and validation accuracy were recorded in those messages. The other settings are in `MyDrive/eurosat/experiment_log.csv` on Drive. #2 most likely ran without `AUG_RADIOMETRIC`, since #3 is the first run known to have it on, but this is not confirmed.

### #8 — `small_20261005_183041` (Kaggle run `kaggle_runs/20261005_203849`)

- **Settings:** 12 bands, `NORM_MODE="separate"`, `AUG_RADIOMETRIC=True` (gain 0.1, offset 0.1), TTA, 30 epochs, 588,042 parameters.
- **Result:** val 0.9867, public 0.6701. Predicted test mix: SeaLake 24 %, PermanentCrop 20 %, AnnualCrop 3 %. EuroSAT has 7–11 % per class.

### #9 / #10 — `small_20261005_192446` (Kaggle run `kaggle_runs/20261005_213252`)

Notebook changes since #8:

- **Augmentation strength is now a setting.** `AUG_GAIN` and `AUG_OFFSET` in Section 3 replace the hard-coded 0.1/0.1. This run used **gain 0.2, offset 0.3**.
- **Optional NDVI channel.** `ADD_NDVI` adds NDVI = (B08 − B04)/(B08 + B04) from the course's `cc_1` notebook as an extra input channel. It is saved with the normalisation statistics and handled by Section 13. **Off** in this run.
- **Class-mix gap.** Section 11 shows the predicted mix next to EuroSAT's and computes the gap; Section 12 logs it as `class_mix_gap`.
- **Experiment log.** It is now rewritten instead of appended to, so new settings columns can't misalign old rows.
- **Data loading.** `NUM_WORKERS = min(4, CPUs)` and persistent DataLoader workers. Epoch time on Kaggle stayed at 12–13 s, so loading wasn't the bottleneck.

Result: val 0.9819 (stronger augmentation makes training harder, −0.005), mix gap 0.242, **public 0.6954 (+0.025 vs #8)**. Section 13 reproduced the CSV exactly.

#10 is the same CSV submitted a second time: another Claude session pushed and submitted the shared kernel while this run was in progress. It cost one submission and carries no information.
- **Replicate:** `submissions/small/009_small_20261005_192446/` (also `submissions/small/010_small_20261005_192446/` for the duplicate). The notebook is reconstructed (current code with #9's settings); this code already reproduced #9's CSV byte-for-byte.

### #11 — `small_20261005_195110` (Kaggle run `kaggle_runs/20261005_215912`)

- **Change since #9:** stronger radiometric augmentation, `AUG_GAIN` 0.2 → **0.3** and `AUG_OFFSET` 0.3 → **0.5**. Everything else unchanged (12 bands, `NORM_MODE="separate"`, `ADD_NDVI=False`, TTA, 30 epochs, 588,042 parameters).
- **Result:** val 0.9800, mix gap 0.212, **public 0.6809 (−0.015 vs #9)**. Section 13 reproduced the CSV exactly.
- **Conclusion:** keep 0.2/0.3. A likely explanation is that this much jitter starts to hide real spectral differences between classes; validation accuracy also dropped.
- **Replicate:** `submissions/small/011_small_20261005_195110/` (reconstructed notebook: current code with these settings).

### #12 — `small_20261005_200237` (Kaggle run `kaggle_runs/20261005_221136`)

- **Change since #11:** augmentation back to #9's **0.2/0.3**, and **`ADD_NDVI=True`**: NDVI = (B08 − B04)/(B08 + B04), from the course's `cc_1` notebook, as a 13th input channel (588,330 parameters).
- **Result:** val 0.9824, mix gap 0.278, **public 0.6401 (−0.055 vs #9)**.
- **Conclusion:** NDVI stays off. A likely reason is that NDVI differs systematically between L1C and L2A (atmospheric correction raises it), so the extra channel adds shifted information rather than robust information.
- **Bug found:** Section 13 (reproduction) crashed in this run with `Input type (torch.cuda.DoubleTensor) and weight type (torch.cuda.FloatTensor)`. The NDVI statistics reloaded from `norm_stats.npz` are float64, and NumPy 2 then promotes the channel to float64. The CSV itself was written and format-checked before the crash. Fixed in the notebook by casting the channel to float32 and reading the statistics as plain floats.
- **Replicate:** `submissions/small/012_small_20261005_200237/` (reconstructed notebook: current code with these settings).

### #13 — `small_20261005_202928` (Kaggle run `kaggle_runs/20261005_224734`)

- **Change since #12:** NDVI off again, and **`PER_IMAGE="add"`**. Besides the 12 standardised bands, the model gets each band scaled between that image's own 2nd and 98th percentile (`normalize_for_display` from the course's `cc_1` notebook): 24 input channels, 591,498 parameters. Radiometric jitter (0.2/0.3) only on the standardised channels.
- **Result:** val 0.9843, mix gap 0.209, **public 0.5994 (−0.096 vs #9)**. Section 13 reproduced the CSV exactly. Epochs took 32 s instead of 13 s (percentiles are computed per image on the CPU).
- **Submitted by:** another Claude session (submission message `small track | 20261005_224718`), which pushes and submits the shared kernel right after this notebook changes.
- **Conclusion:** off. A likely reason is that the per-image channels throw away absolute brightness, which separates classes such as SeaLake and Forest, and that the model leans on these channels because they are never jittered. `"replace"` (only per-image channels) was not tried, because it discards even more.
- **Replicate:** `submissions/small/013_small_20261005_202928/` (reconstructed notebook: current code with these settings).

### #14 and #15 — `small_20261005_205022` (Kaggle run `kaggle_runs/20261005_225921`)

Both techniques are **not taught in the course**. The team agreed to try them on 2026-10-05.

- **Setup:** #9's settings (12 bands, `NORM_MODE="separate"`, augmentation 0.2/0.3, no NDVI, no per-image scaling), retrained. Training on Kaggle is deterministic: this run reproduced #9's model exactly (identical epoch log and val 0.9819), and its CSV without test-time options is **byte-identical** to #9's. So #14 and #15 differ from #9 only in the test-time step.
- **New notebook options:**
  - `ADABN`: re-estimates the BatchNorm statistics on the test images. The adapted weights are saved as `small_best_adabn.pt`.
  - `MATCH_PRIOR`: rescales class probabilities until the average predicted mix equals EuroSAT's.
  - `WRITE_VARIANTS`: writes all four combinations from one model.
  - `LABEL_SMOOTHING`: added for later runs.
  - Section 13 reproduces runs with any of these options; it passed.
- **#14 (AdaBN only):** mix gap 0.176, **public 0.6776 (−0.018 vs #9)**.
- **#15 (prior matching only):** mix gap 0.070, **public 0.5803 (−0.115 vs #9)**.
- **Not submitted:** both together (mix gap 0.056); it would almost certainly score below #15.
- **Conclusion:** both off. Prior matching assumed the test set has EuroSAT's class mix, and the large drop shows it doesn't. A likely reading of AdaBN's small drop is that `NORM_MODE="separate"` already aligns the input statistics, and re-measuring BatchNorm on a test set with a different class mix shifts the features in the wrong way.
- **Replicate:** `submissions/small/014_small_20261005_205022/` (#14) and `submissions/small/015_small_20261005_205022/` (#15). Both hold the exact pushed notebook; #15's copy has `ADABN = False`, `MATCH_PRIOR = True`, so its main CSV is the submitted variant.

### #16 — `small_20261006_104245` (Kaggle run `kaggle_runs/20261006_125040`, submitted by experiment_queue.py)

- **Experiment:** `label-smoothing-0.1` from `experiments/queue.json` (not in the course). Trains towards 90 % instead of 100 % confidence; often makes a model less over-confident on images unlike its training data.
- **Change from the notebook defaults at the time:** `LABEL_SMOOTHING = 0.1`.
- **Result:** val 0.9828, mix gap 0.231, **public 0.6121 (-0.0833 vs the best before it, 0.6954)**.
- **Replicate:** `submissions/small/016_small_20261006_104245/` (notebook, CSV, config, weights).
- **Conclusion:** off; don't try other strengths. Compared with #9, the predictions moved **359 test images (8.5 %) from SeaLake to HerbaceousVegetation**, which matches the score drop (0.083 ≈ 353 images). So those images really are SeaLake, and the test set's ~24 % SeaLake is real (as #15 suggested). A likely reading is that smoothing shrinks the margin between classes, so test water images that L2A processing made look unlike EuroSAT's water fall over to the other side.

### #17 — `small_20261006_105134` (Kaggle run `kaggle_runs/20261006_130033`, submitted by experiment_queue.py)

- **Experiment:** `seed-7` from `experiments/queue.json`. Measures how much the score moves from seed luck alone, so other differences can be judged.
- **Change from the notebook defaults at the time:** `SEED = 7`.
- **Result:** val 0.9861, mix gap 0.232, **public 0.6823 (-0.0131 vs the best before it, 0.6954)**.
- **Replicate:** `submissions/small/017_small_20261006_105134/` (notebook, CSV, config, weights).
- **Conclusion:** seed luck alone moves the public score by **0.013**, more than the ±0.007 assumed so far, and 6.8 % of test predictions differ from #9. A change now counts as a win only if it beats the best by at least 0.013. #9's 0.695 may itself be a lucky draw.

### #18 — `small_20261006_110409` (Kaggle run `kaggle_runs/20261006_131401`, submitted by experiment_queue.py)

- **Experiment:** `fit-on-all` from `experiments/queue.json`. 25 % more labelled images for the final model.
- **Change from the notebook defaults at the time:** `FIT_ON_ALL = True`.
- **Result:** val 0.99, mix gap 0.228, **public 0.6883 (-0.0071 vs the best before it, 0.6954)**.
- **Replicate:** `submissions/small/018_small_20261006_110409/` (notebook, CSV, config, weights).
- **Conclusion:** a tie (within the 0.013 seed noise); not adopted. The val 0.99 means little here, because the validation images were part of training. Still a reasonable choice for the final model, since it costs nothing on the public score.

### `sgd-momentum` — trained, deliberately not submitted (Kaggle run `kaggle_runs/20261006_132455`)

- **Experiment:** `OPTIMIZER = "sgd"`, `LR = 0.05` (Lab 3's optimiser, with momentum 0.9). Val 0.9794 (with TTA), mix gap 0.207; not in `results.csv`, because nothing was submitted.
- **Why not submitted:** its test predictions put only **13.2 % in SeaLake** (#9: 24.4 %) and 19.7 % in HerbaceousVegetation. 335 of the 473 SeaLake images it moved are the same images label smoothing moved in #16, which cost 0.083. That puts it at about 0.62 before its other changes, so it would almost certainly score far below 0.695. The submission went to a more informative experiment instead. To submit it anyway, set its status in `experiments/queue.json` back to `trained`.
- **Conclusion:** keep AdamW. Like label smoothing, SGD changes where the SeaLake/HerbaceousVegetation boundary falls for about 10 % of the test images. That boundary is the most fragile part of the model under the domain shift.

### #19 — `small_20261006_112753` (Kaggle run `kaggle_runs/20261006_133519`, submitted by experiment_queue.py)

- **Experiment:** `drop-b09-only` from `experiments/queue.json`. B09 has the most different test distribution (3.6x the spread); dropping B01 and B09 together hurt, but B09 alone was never tried.
- **Change from the notebook defaults at the time:** `USE_BANDS = [b for b in TEST_BANDS if b != "B09"]`.
- **Result:** val 0.9835, mix gap 0.239, **public 0.6907 (-0.0047 vs the best before it, 0.6954)**.
- **Replicate:** `submissions/small/019_small_20261006_112753/` (notebook, CSV, config, weights).
- **Conclusion:** a tie; keep all 12 bands. B09's very different test spread doesn't hurt the model, so the 0.06–0.09 loss from dropping B01 and B09 together (#5, #6) must come mostly from B01. `drop-b01-only` in the queue would confirm it.

### #20 — `small_20261006_113613` (Kaggle run `kaggle_runs/20261006_134338`, submitted by experiment_queue.py)

- **Experiment:** `aug-offset-0.4` from `experiments/queue.json`. The other half of the gain/offset split.
- **Change from the notebook defaults at the time:** `AUG_OFFSET = 0.4`.
- **Result:** val 0.9807, mix gap 0.248, **public 0.7000 (+0.0046 vs the best before it, 0.6954)**.
- **Replicate:** `submissions/small/020_small_20261006_113613/` (notebook, CSV, config, weights).
- **Conclusion:** the highest public score so far, but **a tie**: +0.005 is well below the 0.013 that a seed change alone moves the score (#17), so the defaults stay at 0.2/0.3. Together with #11 (0.3/0.5: −0.015) it suggests the offset is the safer half to raise and the gain the riskier one; `aug-gain-0.3` in the queue would test that. If a later combination needs a tie-breaker, 0.4 is the better-scoring choice.

### `wider-net` — trained, deliberately not submitted (Kaggle run `kaggle_runs/20261006_135707`)

- **Experiment:** `WIDTHS = (48, 96, 160, 256)`, 891,914 parameters. Val 0.9828, mix gap 0.248; not in `results.csv`.
- **Why not submitted:** the driver trains one experiment ahead of its submission limit, so this run was ready when the night's 5 submissions were used up. Its test predictions put only **14.1 % in SeaLake** (#9: 24.4 %) and 21.2 % in HerbaceousVegetation, the same failure as #16 (−0.083) and SGD. Expected public score about 0.61. It is marked `skipped` in `experiments/queue.json` so a later driver run doesn't submit it automatically; set it back to `trained` to submit it anyway.
- **Conclusion:** more width doesn't help: validation stays at 0.98, and the SeaLake decision moves the wrong way.

### #21 — `small_20261006_215417` (Kaggle run `kaggle_runs/20261007_000622`, submitted by experiment_queue.py)

- **Experiment:** `epochs-50` from `experiments/queue.json`. Augmented training is harder; more epochs may help.
- **Change from the notebook defaults at the time:** `EPOCHS = 50`.
- **Result:** val 0.9867, mix gap 0.234, **public 0.6954 (-0.0046 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/021_small_20261006_215417/` (notebook, CSV, config, weights).
- **Conclusion:** a tie; keep 30 epochs. The longer schedule gave the highest validation accuracy without `FIT_ON_ALL` so far (0.9867, best epoch 43 of 50), and exactly #9's public score; 232 test labels differ from #9, so the equal score is a coincidence, not a repeat. The model is not under-trained: extra training improves the EuroSAT fit but not the L2A test images.

### #22 — `small_20261006_220714` (Kaggle run `kaggle_runs/20261007_001520`, submitted by experiment_queue.py)

- **Experiment:** `aug-gain-0.3` from `experiments/queue.json`. 0.3/0.5 scored below 0.2/0.3; this separates the effect of the gain from the offset.
- **Change from the notebook defaults at the time:** `AUG_GAIN = 0.3`.
- **Result:** val 0.9831, mix gap 0.253, **public 0.7000 (+0.0000 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/022_small_20261006_220714/` (notebook, CSV, config, weights).
- **Conclusion:** a tie with #20 (234 test labels differ, same score); defaults stay at 0.2/0.3. This contradicts #20's guess that the gain is the riskier half: raising the gain alone (0.3/0.3) scored as well as raising the offset alone (0.2/0.4). Only raising both (0.3/0.5, #11, −0.015) scored lower, and that is about one seed's worth of noise. The augmentation strength is flat between 0.2/0.3 and 0.3/0.4.

### #23 — `small_20261006_221615` (Kaggle run `kaggle_runs/20261007_002519`, submitted by experiment_queue.py)

- **Experiment:** `lr-3e-3` from `experiments/queue.json`. A larger learning rate often finds flatter minima, which tend to generalise better.
- **Change from the notebook defaults at the time:** `LR = 3e-3`.
- **Result:** val 0.9822, mix gap 0.266, **public 0.6940 (-0.0060 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/023_small_20261006_221615/` (notebook, CSV, config, weights).
- **Conclusion:** a tie (−0.001 vs #9 with the same settings otherwise); keep `LR = 1e-3`. 369 test labels differ from #9, the most of any good run, mostly Forest → HerbaceousVegetation (Forest 9.4 % → 6.2 %), yet the SeaLake share stayed at 24.4 % and the score stayed put. Moving images between Forest and HerbaceousVegetation doesn't move the score; moving them out of SeaLake does.

### #24 — `small_20261007_082117` (Kaggle run `kaggle_runs/20261007_103106`, submitted by experiment_queue.py)

- **Experiment:** `batch-64` from `experiments/queue.json`. Smaller batches add gradient noise, another way to generalise better.
- **Change from the notebook defaults at the time:** `BATCH_SIZE = 64`.
- **Result:** val 0.9839, mix gap 0.256, **public 0.6766 (-0.0234 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/024_small_20261007_082117/` (notebook, CSV, config, weights).
- **Conclusion:** a loss (−0.019 vs #9, beyond the 0.013 seed noise vs the best); keep batch 128. The SeaLake share fell to 22.4 % (88 SeaLake images moved to HerbaceousVegetation, 63 AnnualCrop to PermanentCrop), and the drop matches those 88 images almost exactly (0.019 ≈ 82 images). More gradient noise moved the fragile SeaLake boundary the wrong way, like SGD did.

### #25 — `small_20261007_083302` (Kaggle run `kaggle_runs/20261007_103956`, submitted by experiment_queue.py)

- **Experiment:** `drop-b01-only` from `experiments/queue.json`. Dropping B01 and B09 together cost 0.06-0.09; together with drop-b09-only this shows which of the two bands matters.
- **Change from the notebook defaults at the time:** `USE_BANDS = [b for b in TEST_BANDS if b != "B01"]`.
- **Result:** val 0.9839, mix gap 0.207, **public 0.6720 (-0.0280 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/025_small_20261007_083302/` (notebook, CSV, config, weights).
- **Conclusion:** a loss (−0.024 vs #9); keep B01. Without it, 65 SeaLake images moved to Forest (SeaLake 22.8 %) and 60 PermanentCrop to Pasture. With #19 (dropping B09 alone: a tie) this settles it: **B01 is the band that matters**, B09 does not. The larger losses of dropping both (#5, #6: 0.58–0.61) came with older code and weaker augmentation, so they aren't directly comparable.

### #26 — `small_20261007_084051` (Kaggle run `kaggle_runs/20261007_104917`, submitted by experiment_queue.py)

- **Experiment:** `seed-123` from `experiments/queue.json`. Seed 7 scored 0.013 below seed 42 (#17), more than the +-0.007 seen before; a third seed shows whether 0.695 was a lucky draw.
- **Change from the notebook defaults at the time:** `SEED = 123`.
- **Result:** val 0.9852, mix gap 0.228, **public 0.6771 (-0.0229 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/026_small_20261007_084051/` (notebook, CSV, config, weights).
- **Conclusion:** seed luck is larger than thought. Three seeds of the same settings scored **0.695 (42), 0.682 (7), 0.677 (123)**: a spread of 0.018 and a mean of 0.685, so #9's 0.695 was the luckiest of the three draws. The score was **predicted before submitting** from the SeaLake share (22.7 % → 0.675) and came in 0.002 above it. 68 SeaLake images moved to HerbaceousVegetation compared with #9, so seed luck works through the same SeaLake boundary as every other change.

### #27 — `small_20261007_085240` (Kaggle run `kaggle_runs/20261007_110138`, submitted by experiment_queue.py)

- **Experiment:** `lr-3e-4` from `experiments/queue.json`. The other side of lr-3e-3; label smoothing and SGD both changed the SeaLake decision, so the optimisation details matter here.
- **Change from the notebook defaults at the time:** `LR = 3e-4`.
- **Result:** val 0.9807, mix gap 0.241, **public 0.6893 (-0.0107 vs the best before it, 0.7000)**.
- **Replicate:** `submissions/small/027_small_20261007_085240/` (notebook, CSV, config, weights).
- **Conclusion:** a tie (−0.006 vs #9); keep `LR = 1e-3`. With #23 (3e-3: −0.001), the learning rate is flat across a factor of 10. SeaLake stayed at 24.4 %; the SeaLake fit predicted 0.692 and the score came in 0.003 below it.

### `dropout-0.2` — trained, not submitted yet (Kaggle run `kaggle_runs/20261007_111202`)

- **Experiment:** `DROPOUT = 0.2` instead of 0.3. 24.4 % SeaLake (passes the check), and only 192 test labels differ from #9, the fewest of any run, so the SeaLake fit expects about 0.693, a tie. Not in `results.csv` yet.
- **Why not submitted:** the driver trains one experiment ahead of its submission limit; this session's 5 submissions were used by #23–#27. It is `trained` in `experiments/queue.json`, so the next driver run submits it first.

### #28 — `medium_20261205_165802` (Kaggle run `kaggle_runs/20261205_181116`, medium track)

- **Change:** first medium-track submission. `TRACK = "medium"` trains the Lab 4-style `ResNet` (widths 64/128/256/384, 2 blocks per stage, 8,866,442 parameters) instead of `SmallCNN`. All other settings are the notebook defaults (12 bands, `NORM_MODE="separate"`, augmentation 0.3/0.3, AdamW 1e-3, 30 epochs, TTA).
- **How it ran:** `make submit TRACK=medium`. The first push (kernel version 42, default accelerator) sat in Kaggle's queue for 90 minutes; re-pushed as version 43 with `--accelerator NvidiaTeslaT4`, it started within a minute. 22 s per epoch, about 14 minutes in total.
- **Result:** val 0.9809 (TTA), mix gap 0.264, SeaLake share 24.4 %, **public 0.6813**: 0.019 below the best small-track score (0.7000), about one seed-noise step (±0.018). Section 13 rebuilt the CSV exactly.
- **Replicate:** `submissions/medium/028_medium_20261205_165802/` (notebook with `TRACK = "medium"`, CSV, config, weights).
- **Numbering:** #28 continues this file's numbering, not Kaggle's. The 18 Kaggle submissions between #27 and #28 (28 Oct to 4 Nov, including five small-track runs on 4 Nov, all 0.70004) are not logged here yet.

### #29 — `small_20261205_182903` (Colab, small track)

- **Change:** none in the settings. The first run of the merged `eurosat_colab.ipynb` in Colab (cells ① and ②, `TRACK = "small"`), submitted by Section 12 (`SUBMIT = True`).
- **Settings (from the Kaggle description):** `SmallCNN`, 588,042 parameters, `NORM_MODE="separate"`, 12 bands, augmentation 0.3/0.3, no NDVI, `PER_IMAGE="off"`, AdamW, `FIT_ON_ALL=False`, label smoothing 0.0, no AdaBN, no prior matching, TTA on. These are the notebook defaults.
- **Result:** val 0.9826, mix gap 0.249, **public 0.6841**. Kaggle run #22 had the same settings and scored 0.7000; −0.016 is within seed noise (±0.018). Colab's GPU differs from Kaggle's, so the runs aren't bit-identical.
- **Replicate:** `submissions/small/029_small_20261205_182903/`: notebook, the submitted CSV (downloaded from Kaggle) and a README with the settings. The config and weights are still in `MyDrive/eurosat/runs/small_20261205_182903/`; download that folder to `colab_runs/` and run `make archive N=2` to add them.

### #30 — `medium_20261205_184256` (Colab, medium track)

- **Change:** none in the settings vs #28. The same notebook in Colab with `TRACK = "medium"`, submitted by Section 12.
- **Settings (from the Kaggle description):** `ResNet`, 8,866,442 parameters; everything else as #29 (`NORM_MODE="separate"`, 12 bands, augmentation 0.3/0.3, AdamW, TTA on, no NDVI/AdaBN/prior matching/label smoothing).
- **Result:** val 0.9780, mix gap 0.246, **public 0.6804**: a tie with #28 (0.6813), so the medium track sits at about 0.68 on both Kaggle and Colab. It is still 0.020 below the best small-track score.
- **Replicate:** `submissions/medium/030_medium_20261205_184256/`: notebook, the submitted CSV (downloaded from Kaggle) and a README with the settings. The config and weights are in `MyDrive/eurosat/runs/medium_20261205_184256/`.

---

## Template for new entries

```markdown
### #N — `RUN_NAME` (Kaggle run `kaggle_runs/<timestamp>` or Colab)

Change since the previous submission: ...
Settings: bands, NORM_MODE, AUG_GAIN/AUG_OFFSET, ADD_NDVI, epochs, parameters
Result: val ..., mix gap ..., public ...
```

Also add a row to the overview table.
