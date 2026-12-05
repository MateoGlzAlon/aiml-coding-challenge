---
description: Overnight Kaggle loop. Trains queued experiments, submits them within the daily budget, logs and archives every submission, and adapts the queue between batches.
argument-hint: "<number of submissions> [stop time HH:MM] [reserve=N]"
---

# Submit answers overnight

Arguments: `$ARGUMENTS`. Read them in any order:

| Argument | Meaning | Default |
|---|---|---|
| a bare number, e.g. `8` | **total submissions to make in this run** | `12` |
| `HH:MM`, e.g. `07:00` | local stop time | `08:30` |
| `reserve=N` | daily submissions left untouched for teammates | `3` |

Example: `/submit-answers 8 07:00`. Before starting, state how you read the arguments.

Kaggle allows 15 submissions per UTC day, so at most `15 − reserve` per day are possible. If the number asked for is larger, say so up front. The extra submissions wait for the next reset at 00:00 UTC, so they only happen if the stop time allows.

The goal is the highest public Kaggle score for the small track, with every submission documented. Nobody is watching, so never stop to ask questions; make the sensible choice and note it in `SUBMISSIONS.md`.

## How it works

`scripts/experiment_queue.py` does the mechanical work. For each pending experiment in `experiments/queue.json` it:

1. **Builds a variant notebook** with that experiment's Section 3 overrides. The root notebook is never touched.
2. **Trains it on the shared Kaggle kernel** and checks that the pulled run really is this experiment.
3. **Submits it** while the daily budget allows: 15 per UTC day, minus a reserve for teammates.
4. **Logs the result** in `experiments/results.csv`, and appends a row and an entry to `SUBMISSIONS.md`.
5. **Archives everything needed to replicate the submission** in `submissions/<track>/NNN_<run>/`: the exact pushed notebook (outputs stripped), the submitted CSV, `config.json`, and the weights (kept locally only). It does this through `scripts/archive_submission.py`.

When the budget is used up it trains ahead and sleeps until 00:00 UTC (02:00 local in summer). It never submits a CSV that is already on Kaggle, including ones submitted by another session.

**Your job** is to run it in batches and, between batches, interpret the results, document them and adapt the queue.

## Steps

1. **Read the state:** `CLAUDE.md`, `SUBMISSIONS.md` (the overview table and "What we have learned so far"), `experiments/queue.json` and `experiments/results.csv` if it exists. The current notebook defaults in Section 3 are the baseline every experiment is compared with. Note the best public score so far.

2. **Preflight:** run `.venv/bin/python scripts/experiment_queue.py --dry-run`. It builds the pending variants, prints the remaining budget and the kernel status, and refuses to run if another driver holds `experiments/.lock`. Fix any variant that fails to build (a typo in an override) before going on.

3. **Top up the queue** so it holds at least as many `pending` experiments as the submissions still to make (strategy below).

4. **Launch one batch** in the background with `run_in_background: true`, keeping the machine awake while it runs. The batch size is `min(3, submissions still to make)`:
   ```bash
   systemd-inhibit --what=idle:sleep --who=claude --why="Kaggle experiments" \
     .venv/bin/python scripts/experiment_queue.py --until <stop time> --max-submissions <batch size> --reserve <reserve>
   ```
   Don't poll it; wait for the completion notification. A batch can take hours if it has to wait for the budget reset.

   **Count submissions.** Count the submissions made since this command started: the rows of `experiments/results.csv` with `submitted_by = experiment_queue.py` and a later `time_utc`. Stop launching batches once the requested number is reached.

5. **After each batch:**
   - **Document each new submission.** The script wrote factual entries (`submitted by experiment_queue.py`). Add a one-line **Conclusion** to each and update the "What we have learned so far" bullets. If a run failed (`"status": "failed"` with `last_error` in the queue), say why in your notes; retry only if the error was transient.
   - **Decide what to adopt.** An experiment is a **winner** if it beats the current best by at least `max(0.01, |seed-7 − baseline|)`. Smaller differences are ties; don't adopt them.
   - **Adopt a winner** by making its overrides the new notebook defaults: edit Section 3 of `eurosat_colab.ipynb` through a JSON load and dump, keeping the comments, and update the scores in the Section 3 and Section 14 text. Then rewrite the `change`/`why` of the remaining pending experiments if they assumed the old defaults.
   - **Combine winners.** If two or more experiments won on their own, queue their combination.
   - **Check the archive.** Every new submission must have its `submissions/<track>/NNN_<run>/` folder. If one is missing (e.g. another session submitted with `scripts/kaggle_run.py --submit`), create it with `.venv/bin/python scripts/archive_submission.py --no N --run kaggle_runs/<stamp>/runs/<RUN_NAME> --score <score>`. For a Colab submission whose run folder is only on Drive, pass `--description "<the Kaggle submission description>"` instead of `--run`.
   - **Top up the queue and launch the next batch** (step 4), until the stop time, the requested number of submissions or the ideas run out.

6. **Finish:**
   - Make sure the notebook defaults equal the best configuration found, and that `SUBMISSIONS.md` and `submissions/` cover every submission.
   - Give a short summary: the night's submissions with their scores, the best configuration, and what to try next.
   - Don't commit or push to git.

## Strategy

- **You maintain the queue, not the user.** At the start of every run and after every batch, add experiments to `experiments/queue.json` yourself. Each needs a unique `name`, a `change`, a `why`, `overrides`, `non_course` and `"status": "pending"`. The user may also add entries by hand; keep those as they are.
- **Never re-queue something already tried.** Check every entry in `queue.json` (any status) and `experiments/results.csv`. Two experiments with the same overrides relative to the same defaults are the same experiment. The idea and failure lists below are only a starting point as of 2026-10-05; the up-to-date record is `SUBMISSIONS.md`.
- **One change per experiment** relative to the current defaults, except combinations of confirmed winners.
- **Training on Kaggle is deterministic** for the same code and settings, so a seed change alone shows how much luck moves the score (`seed-7`).
- **Don't chase tiny public gains.** The private leaderboard decides the ranking; prefer changes with a reason behind them.
- **Course rule** (`CLAUDE.md`): prefer course methods. Techniques not taught in the course are allowed for experiments (agreed on 2026-10-05) but need `"non_course": true` so `SUBMISSIONS.md` flags them.
- **Ideas not tried yet,** to draw on when topping up:
  - learning rate 3e-4, or 2e-3 with 40 epochs
  - epochs 40 or 60
  - `WIDTHS (32, 64, 128, 320)`; `CONVS (2, 2, 3, 1)`
  - `DROPOUT 0.2`
  - augmentation 0.15/0.3, 0.2/0.2 or 0.25/0.35
  - label smoothing 0.05 or 0.2 (non-course)
  - `FIT_ON_ALL` combined with the best settings
  - drop B01 only
  - `USE_TTA False`, as a check that TTA helps
- **Known failures; don't retry:**

  | Setting | Score (best 0.695) |
  |---|---|
  | `NORM_MODE "train"` | 0.14 |
  | dropping B01 and B09 | 0.58–0.61 |
  | `ADD_NDVI` | 0.640 |
  | `PER_IMAGE "add"` | 0.599 |
  | `ADABN` | 0.678 |
  | `MATCH_PRIOR` | 0.580 |
  | augmentation 0.3/0.5 | 0.681 |

- **New code** (e.g. histogram matching, pseudo-labelling, mixup): add it only when the parameter ideas are used up. Make it a Section 3 setting that defaults to off. Check that every cell parses, then run one smoke test between batches with `scripts/kaggle_run.py` and `SMOKE_TEST = True`, while the driver is **not** running, before queueing it.

## Safety

- **Submit only through the driver.** It enforces the budget, the teammates' reserve and duplicate checks.
- **Don't push the kernel yourself while the driver runs.** If another session pushes in between, the driver notices and retries (up to 3 tries).
- **Stop on repeated failures.** If runs keep failing (e.g. the weekly 30-hour Kaggle GPU quota is used up; each run takes about 16 minutes), stop and report instead of retrying in a loop.
- **Hands off:** never modify `ML2026-Lab/`, delete `kaggle_runs/`, or commit and push to git.
