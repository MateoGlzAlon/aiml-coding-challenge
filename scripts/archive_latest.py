#!/usr/bin/env python3
"""Archive the latest Kaggle submission(s): a folder submissions/<track>/NNN_<run>/ and an entry in SUBMISSIONS.md.

    make archive             # the latest submission
    make archive N=3         # the latest 3 (oldest first)

For each submission:
  - downloads the submitted CSV from Kaggle (the exact file that was scored);
  - copies the notebook: a Kaggle run's pushed_notebook.ipynb, otherwise the repo's eurosat_colab.ipynb with
    TRACK set. For a Colab run that is the notebook as it is now, so archive right after submitting;
  - adds config.json, norm_stats.npz, history.csv and the weights when the run folder is on this machine
    (kaggle_runs/<stamp>/runs/<run>/, or colab_runs/<run>/ downloaded from MyDrive/eurosat/runs/);
  - writes a README with the settings, from the description (Section 12's message) or the run's config.json;
  - adds a row and a details entry to SUBMISSIONS.md. A submission already there keeps its number and its
    notebook; its folder is only refreshed (e.g. after downloading its run folder).
"""
import argparse
import csv
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_queue as eq                              # Kaggle submissions list, SUBMISSIONS.md helpers
from archive_submission import ARCHIVE, archive, parse_description
from kaggle_run import COMPETITION, NOTEBOOK, ROOT

RUN_RE = re.compile(r"^(small|medium)_\d{8}_\d{6}$")       # RUN_NAME
STAMP_RE = re.compile(r"^\d{8}_\d{6}$")                    # kaggle_runs/<stamp>, kaggle_run.py's message
N_TEST = 4232


def download_submission(ref, out):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import ApiDownloadSubmissionRequest
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        req = ApiDownloadSubmissionRequest()
        req.submission_id = int(ref)
        api.download_file(k.competitions.competition_api_client.download_submission(req), str(out), k.http_client())
    rows = list(csv.DictReader(out.open()))
    assert rows and list(rows[0]) == ["test_id", "label"] and len(rows) == N_TEST, f"{out} is not a {N_TEST}-row submission"


def find_run(parts):
    # The run folder on this machine, and the run name, from the description's parts.
    for p in parts:
        if RUN_RE.match(p):
            local = sorted(ROOT.glob(f"kaggle_runs/*/runs/{p}")) + [ROOT / "colab_runs" / p]
            return next((d for d in local if (d / "config.json").exists()), None), p
        if STAMP_RE.match(p):
            runs = sorted((ROOT / "kaggle_runs" / p / "runs").glob("*"))
            if runs:
                return runs[-1], runs[-1].name
    return None, None


def description_from_config(run_dir):
    # Section 12's message, rebuilt from the run's config.json and experiment_log.csv.
    c = json.loads((run_dir / "config.json").read_text())
    val, gap = eq.run_metrics(run_dir)
    return (f"{c.get('TRACK', 'small')} track | {run_dir.name} | {c['N_PARAMS']:,} params | norm={c['NORM_MODE']} | "
            f"bands={len(c['USE_BANDS'])} | aug={c['AUG_GAIN']}/{c['AUG_OFFSET']} | ndvi={c['ADD_NDVI']} | "
            f"per_image={c.get('PER_IMAGE')} | opt={c.get('OPTIMIZER')} | all={c.get('FIT_ON_ALL')} | "
            f"ls={c.get('LABEL_SMOOTHING')} | adabn={c.get('ADABN')} | prior={c.get('MATCH_PRIOR')} | "
            f"tta={c.get('USE_TTA')} | val_acc={val or '—'} | mix_gap={gap or '—'}")


def logged_no(run_name, score):
    # Number of the SUBMISSIONS.md row with this run and score, if any.
    for m in re.finditer(r"^\| (\d+) \|[^|]*\| `([^`]+)` \|.*\|\s*\**([\d.]+)\**\s*\|$", eq.SUBMISSIONS_MD.read_text(), re.M):
        if m.group(2) == run_name and abs(float(m.group(3)) - score) < 5e-5:
            return int(m.group(1))
    return None


def add_entry(no, info, sub, folder, source):
    # Row in the overview table and a details entry, like experiment_queue.add_to_submissions_md.
    text = eq.SUBMISSIONS_MD.read_text()
    rows = list(re.finditer(r"^\| (\d+) \|.*\|\s*\**([\d.]+)\**\s*\|$", text, re.M))
    best = max((float(m.group(2)) for m in rows), default=0.0)
    score = float(sub["publicScore"])
    s = f"**{score:.4f}**" if score > best else f"{score:.4f}"
    settings = (f"{info['params']} params, norm={info.get('norm')}, {info.get('bands')} bands, aug {info.get('aug')}, "
                f"{info.get('opt')}" + "".join(f", {k}={info[k]}" for k in ("ndvi", "per_image", "all", "ls", "adabn", "prior", "tta")
                                               if k in info and info[k] not in ("False", "off", "0.0", "True")))
    row = (f"| {no} | {sub['date'][5:16]} | `{info['run']}` | {info['track']} track ({source}): {settings} | "
           f"{info.get('val_acc', '—')} | {info.get('mix_gap', '—')} | {s} |")
    end = rows[-1].end() if rows else text.index("\n", text.index("|---|"))
    text = text[:end] + "\n" + row + text[end:]
    files = ", ".join(sorted(p.name for p in folder.iterdir() if p.name != "README.md"))
    detail = (f"### #{no} — `{info['run']}` ({source}, {info['track']} track)\n\n"
              f"- **Archived by** `make archive` from Kaggle submission {sub['ref']} ({sub['date'][:16]} UTC).\n"
              f"- **Settings:** {settings}. Full list in the folder's README.\n"
              f"- **Result:** val {info.get('val_acc', '—')}, mix gap {info.get('mix_gap', '—')}, "
              f"**public {score:.4f} ({score - best:+.4f} vs the best before it, {best:.4f})**.\n"
              f"- **Replicate:** `{eq.rel(folder)}/` ({files}).\n"
              "- **Change since the previous submission / conclusion:** to fill in.\n\n")
    marker = "---\n\n## Template for new entries"
    i = text.index(marker) if marker in text else len(text)
    eq.SUBMISSIONS_MD.write_text(text[:i] + detail + text[i:])


def archive_one(sub):
    desc = sub["description"]
    parts = [p.strip() for p in desc.split("|")]
    run_dir, run_name = find_run(parts)
    try:
        info_desc = desc if parse_description(desc)["run"] == run_name else None
    except ValueError:
        info_desc = None
    if not info_desc:
        if not run_dir:
            sys.exit(f"submission {sub['ref']} ({desc!r}): can't tell the run's settings, and its run folder "
                     "is not on this machine. Archive it with scripts/archive_submission.py.")
        info_desc = description_from_config(run_dir)
    info = parse_description(info_desc)
    score = float(sub["publicScore"])
    no = logged_no(info["run"], score)
    new = no is None
    no = no or eq.next_submission_no()

    existing = ARCHIVE / info["track"] / f"{no:03d}_{info['run']}" / NOTEBOOK.name
    pushed = run_dir.parent.parent / "pushed_notebook.ipynb" if run_dir else None
    notebook = existing if existing.exists() else pushed if pushed and pushed.exists() else NOTEBOOK
    source = "Kaggle" if run_dir and "kaggle_runs" in run_dir.parts else "Colab"   # Section 12 only submits from Colab
    with tempfile.TemporaryDirectory() as tmp:
        sub_csv = Path(tmp) / f"submission_{info['track']}.csv"
        download_submission(sub["ref"], sub_csv)
        folder = archive(no, run_dir, notebook=notebook, csv=sub_csv, score=sub["publicScore"],
                         note=f"Kaggle submission {sub['ref']}, {sub['date'][:16]} UTC ({source} run).",
                         description=info_desc)
    if new:
        add_entry(no, info, sub, folder, source)
    print(f"#{no} {info['run']} ({sub['publicScore']}): {eq.rel(folder)}"
          + ("" if new else " (already in SUBMISSIONS.md: folder refreshed)")
          + ("" if run_dir else " -- no run folder here, so no config/weights"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=1, help="how many of the latest submissions (default 1)")
    args = ap.parse_args()
    subs = [s for s in eq.submissions() if s["status"].endswith("COMPLETE")][:args.n]   # newest first
    if not subs:
        sys.exit(f"no scored submissions found for {COMPETITION}")
    for s in reversed(subs):                               # oldest first, so numbers follow submission order
        archive_one(s)


if __name__ == "__main__":
    main()
