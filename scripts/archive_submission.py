#!/usr/bin/env python3
"""Save everything needed to replicate one Kaggle submission in submissions/<track>/NNN_<run>/.

    .venv/bin/python scripts/archive_submission.py --no 16 --run kaggle_runs/<stamp>/runs/<RUN_NAME> \\
        [--description TEXT] [--notebook PATH] [--csv PATH] [--set NAME=VALUE ...] [--score 0.7012] [--note TEXT]

Writes into submissions/<track>/<no>_<RUN_NAME>/ (<track> = small or medium, from the run's config.json):
  eurosat_colab.ipynb       the notebook that produced the CSV (older folders: small_track_colab.ipynb), outputs stripped. With --set, those
                            settings are changed first, e.g. to turn a variant CSV into the main CSV.
  submission_<track>.csv    the exact file that was submitted (track from the run's config.json)
  config.json, norm_stats.npz, history.csv   from the run
  *.pt                      the run's weights (gitignored: large, and kept locally)
  README.md                 where it came from and how to replicate it

--notebook defaults to the run's pushed_notebook.ipynb (saved by kaggle_run.py and
experiment_queue.py since 2026-10-05). --csv defaults to the run's submission_<track>.csv.

Colab runs submit from the notebook (Section 12) and keep their files on Drive. Without them, pass the
Kaggle submission description instead of --run; the README then lists the settings it records:

    .venv/bin/python scripts/archive_submission.py --no 30 --score 0.68039 \\
        --description "medium track | medium_20261205_184256 | 8,866,442 params | norm=separate | ..."

The notebook is then the repo's notebook with TRACK set (or --notebook). Once the run folder is downloaded,
run again with --run (and --description, to keep the settings table) to add the CSV, config and weights.
"""
import argparse
import ast
import json
import re
import shutil
from pathlib import Path

from kaggle_run import NOTEBOOK, submission_csv   # the notebook's file name; the run's submission_<track>.csv

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "submissions"


def apply_overrides(nb, overrides):
    # Replace top-level `NAME = value  # comment` lines (Section 3 settings, or e.g. SEED in Section 0),
    # keeping the comments. Each name is changed in the first code cell that assigns it.
    for name, value in overrides.items():
        pattern = re.compile(rf"^({re.escape(name)}\s*=\s*)(.*?)(\s*#.*)?$", re.M)
        for c in nb["cells"]:
            src = "".join(c["source"])
            if c["cell_type"] == "code" and pattern.search(src):
                src = pattern.sub(lambda m: m.group(1) + value + (m.group(3) or ""), src, count=1)
                ast.parse(src)
                c["source"] = src.splitlines(keepends=True)
                break
        else:
            raise KeyError(f"setting {name} not found in the notebook")
    return nb


def strip_outputs(nb):
    # Keep code and text, drop outputs: a few hundred kB instead of several MB per copy.
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return nb


# Section 12's description keys -> the notebook settings they record.
DESCRIPTION_KEYS = {"norm": "NORM_MODE", "bands": "number of bands (USE_BANDS)", "aug": "AUG_GAIN / AUG_OFFSET",
                    "ndvi": "ADD_NDVI", "per_image": "PER_IMAGE", "opt": "OPTIMIZER", "all": "FIT_ON_ALL",
                    "ls": "LABEL_SMOOTHING", "adabn": "ADABN", "prior": "MATCH_PRIOR", "tta": "USE_TTA",
                    "self_train": "SELF_TRAIN", "val_acc": "validation accuracy", "mix_gap": "class-mix gap"}


def parse_description(desc):
    # Section 12's message: "<track> track | <RUN_NAME> | <N> params | key=value | ...".
    parts = [p.strip() for p in desc.split("|")]
    if len(parts) < 3 or not parts[0].endswith(" track") or not parts[2].endswith(" params"):
        raise ValueError(f"not a Section 12 submission description: {desc!r}")
    info = {"track": parts[0].split()[0], "run": parts[1], "params": parts[2].split()[0]}
    info.update(p.split("=", 1) for p in parts[3:] if "=" in p)
    return info


def settings_table(info):
    rows = [f"| Parameters | {info['params']} |"] + [
        f"| {DESCRIPTION_KEYS.get(k, k)} | `{v}` |" for k, v in info.items() if k not in ("track", "run", "params")]
    return "| Setting | Value |\n|---|---|\n" + "\n".join(rows) + "\n"


def archive(no, run_dir=None, notebook=None, csv=None, overrides=None, score=None, note="", description=None):
    info = parse_description(description) if description else None
    if run_dir is None and info is None:
        raise ValueError("need the run folder (--run) or the Kaggle description (--description)")
    overrides = dict(overrides or {})
    if run_dir:
        run_dir = Path(run_dir)
        main_csv = submission_csv(run_dir)
        track, run_name = main_csv.stem.split("_")[1], run_dir.name      # submission_<track>.csv
        notebook = Path(notebook) if notebook else run_dir.parent.parent / "pushed_notebook.ipynb"
    else:
        track, run_name = info["track"], info["run"]
        notebook = Path(notebook) if notebook else NOTEBOOK
    if notebook.resolve() == NOTEBOOK.resolve():         # the repo's notebook: set the run's track in the copy
        overrides.setdefault("TRACK", f'"{track}"')
    dest = ARCHIVE / track / f"{int(no):03d}_{run_name}"
    dest.mkdir(parents=True, exist_ok=True)

    nb = json.loads(notebook.read_text(encoding="utf-8"))
    nb = strip_outputs(apply_overrides(nb, overrides))
    (dest / NOTEBOOK.name).write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_name = f"submission_{track}.csv"
    if csv or run_dir:
        src = Path(csv) if csv else main_csv
        if src.resolve() != (dest / csv_name).resolve():
            shutil.copy(src, dest / csv_name)
    if run_dir:
        for name in ("config.json", "norm_stats.npz", "history.csv"):
            if (run_dir / name).exists():
                shutil.copy(run_dir / name, dest / name)
        for pt in run_dir.glob("*.pt"):
            shutil.copy(pt, dest / pt.name)

    def rel(path):
        return path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path.name

    changed = ", ".join(f"`{k} = {v}`" for k, v in overrides.items())
    run_line = (f"- **Run output:** `{rel(run_dir)}`\n" if run_dir else
                f"- **Run output:** not here. Colab runs keep it in `MyDrive/eurosat/runs/{run_name}/` on Google Drive.\n")
    settings = ("\n## Settings\n\n" + settings_table(info)
                + f"\nFull description: `{description}`\n") if info else ""
    absent = ([] if (dest / csv_name).exists() else ["the CSV"]) + ([] if run_dir else
              ["`config.json`, `norm_stats.npz`, `history.csv` and the weights"])
    missing = "" if not absent else (
        "\n## Missing files\n\n"
        f"{' and '.join(absent).capitalize()} are not here. Download "
        f"`MyDrive/eurosat/runs/{run_name}/` to `colab_runs/{run_name}/` and run `make archive` again (with `N=` large enough to reach this submission) "
        "(it picks the files up from there).\n")
    (dest / "README.md").write_text(
        f"# Submission #{int(no)}: `{run_name}`\n\n"
        + (f"Public score: **{score}**\n\n" if score else "")
        + run_line
        + f"- **Notebook:** `{rel(notebook)}`" + (f", with {changed} set to match this CSV" if changed else "") + "\n"
        + (f"- **Note:** {note}\n" if note else "")
        + settings + missing
        + "\n## Replicate\n\n"
          f"1. Copy `{NOTEBOOK.name}` over the repo's notebook, or open it in Colab.\n"
          "2. Run it. On Kaggle: `.venv/bin/python scripts/kaggle_run.py`; in Colab: cells ① and ②.\n"
          f"3. Section 13 checks the rebuilt CSV against the run's own `submission_{track}.csv`. "
          "Training on Kaggle is deterministic for the same code and settings, so a Kaggle rerun of a Kaggle run "
          "should be byte-identical (`cmp`); Colab's GPU differs, so a Colab run is only close.\n\n"
          "The weights (`*.pt`) are kept locally only (gitignored). They are the weights to hand in if this "
          "is the best submission.\n")
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no", type=int, required=True, help="submission number in SUBMISSIONS.md")
    ap.add_argument("--run", help="kaggle_runs/<stamp>/runs/<RUN_NAME> or colab_runs/<RUN_NAME>")
    ap.add_argument("--description", help="the Kaggle submission description (Section 12's message)")
    ap.add_argument("--notebook", help="notebook that produced the run (default: the run's pushed_notebook.ipynb)")
    ap.add_argument("--csv", help="the submitted CSV (default: the run's submission_<track>.csv)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="setting to change in the copy")
    ap.add_argument("--score", help="public score, for the README")
    ap.add_argument("--note", default="", help="extra line for the README")
    args = ap.parse_args()
    if not args.run and not args.description:
        ap.error("give --run or --description")
    overrides = dict(s.split("=", 1) for s in args.set)
    print(archive(args.no, ROOT / args.run if args.run else None, args.notebook, args.csv, overrides,
                  args.score, args.note, args.description))


if __name__ == "__main__":
    main()
