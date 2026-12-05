#!/usr/bin/env python3
"""Push eurosat_colab.ipynb to Kaggle, wait for it to finish, and pull the results.

    .venv/bin/python scripts/kaggle_run.py [--timeout SECONDS] [--poll SECONDS] [--submit] [--set NAME=VALUE ...]

Each call bumps the Kaggle kernel to a new version, waits for it to finish, and
downloads everything it wrote into kaggle_runs/<timestamp>/ (config.json,
history.csv, the checkpoint, the submission CSV, experiment_log.csv, and the
executed notebook itself with every cell's output -- read that one when a run
errors out, it has the traceback).

Training never submits to Kaggle on its own (SUBMIT is forced False inside the
kernel, see eurosat_colab.ipynb Section 12). Pass --submit to submit the
pulled CSV from here afterwards -- do that deliberately, not on every run; mind
the daily submission cap.

The notebook trains the track set by TRACK (first line of cell ② at the top). --set changes
settings (Section 3, or TRACK) in the pushed copy only (the repo's notebook stays as it is); values are
Python source, e.g. --set 'TRACK="medium"' (what `make submit TRACK=medium` passes).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUSH_DIR = ROOT / "kaggle" / "small_track"
NOTEBOOK = ROOT / "eurosat_colab.ipynb"
RUNS_DIR = ROOT / "kaggle_runs"
KERNEL = "mateogonzalezalonso/eurosat-small-track"
COMPETITION = "7-854-1-00-machine-learning-2026-coding-challenge"
KAGGLE = [sys.executable, "-m", "kaggle"]

DONE_STATUSES = {"COMPLETE", "ERROR", "CANCELLED"}


def run(args, **kw):
    print("+", " ".join(args))
    return subprocess.run(args, check=True, text=True, **kw)


def kernel_status():
    r = subprocess.run(KAGGLE + ["kernels", "status", KERNEL], capture_output=True, text=True)
    m = re.search(r'status "KernelWorkerStatus\.(\w+)"', r.stdout)
    if not m:
        raise RuntimeError(f"could not parse status: {r.stdout!r} {r.stderr!r}")
    return m.group(1)


def push():
    PUSH_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(NOTEBOOK, PUSH_DIR / NOTEBOOK.name)
    run(KAGGLE + ["kernels", "push", "-p", str(PUSH_DIR)])


def wait(poll_seconds, timeout_seconds):
    start = time.monotonic()
    last = None
    while True:
        try:
            status = kernel_status()
        except (RuntimeError, OSError) as e:          # network blip (e.g. DNS): the kernel keeps running, so keep polling
            if time.monotonic() - start > timeout_seconds:
                raise
            print(f"[{time.strftime('%H:%M:%S')}] status check failed, retrying: {str(e)[-150:]}")
            time.sleep(poll_seconds)
            continue
        if status != last:
            print(f"[{time.strftime('%H:%M:%S')}] status: {status}")
            last = status
        if status in DONE_STATUSES:
            return status
        if time.monotonic() - start > timeout_seconds:
            raise TimeoutError(f"kernel still {status} after {timeout_seconds}s")
        time.sleep(poll_seconds)


def pull(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    run(KAGGLE + ["kernels", "output", KERNEL, "-p", str(out_dir)])
    return out_dir


def submission_csv(run_dir):
    # The run's main CSV, submission_<TRACK>.csv. Runs from before the TRACK setting are all small-track runs.
    cfg = run_dir / "config.json"
    track = json.loads(cfg.read_text()).get("TRACK", "small") if cfg.exists() else "small"
    return run_dir / f"submission_{track}.csv"


def summarize(out_dir):
    runs = sorted((out_dir / "runs").glob("*")) if (out_dir / "runs").exists() else []
    if not runs:
        print("no runs/<RUN_NAME>/ directory in the output -- check the executed notebook for errors")
        return None
    run_dir = runs[-1]
    print(f"\nrun: {run_dir.name}")
    cfg = run_dir / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        print(f"  track={c.get('TRACK', 'small')} params={c.get('N_PARAMS')} epochs={c.get('EPOCHS')} bands={len(c.get('USE_BANDS', []))} "
              f"norm={c.get('NORM_MODE')} smoke={c.get('SMOKE_TEST')}")
    log = out_dir / "experiment_log.csv"
    if log.exists():
        last_line = log.read_text().strip().splitlines()[-1]
        print(f"  experiment_log.csv (last row): {last_line}")
    sub = submission_csv(run_dir)
    print(f"  submission: {sub if sub.exists() else 'NOT FOUND'}")
    return sub if sub.exists() else None


def with_overrides(sets):
    # A copy of NOTEBOOK with the NAME=VALUE settings changed, under the same file name (kernel-metadata.json expects it).
    from archive_submission import apply_overrides   # imported here: archive_submission imports this module
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    apply_overrides(nb, dict(s.split("=", 1) for s in sets))
    out = Path(tempfile.mkdtemp(prefix="kaggle_run_")) / NOTEBOOK.name
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def submit(sub_path, message):
    run(KAGGLE + ["competitions", "submit", "-c", COMPETITION, "-f", str(sub_path), "-m", message])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks (default 30)")
    ap.add_argument("--timeout", type=int, default=3600, help="give up after this many seconds (default 3600)")
    ap.add_argument("--submit", action="store_true", help="submit the resulting CSV to Kaggle afterwards")
    ap.add_argument("--message", default=None, help="submission message (default: auto from run name)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="change a Section 3 setting in the pushed copy, e.g. --set 'TRACK=\"medium\"'")
    ap.add_argument("--attach", action="store_true",
                    help="don't push: wait for the version already pushed (e.g. after this script lost its connection)")
    args = ap.parse_args()

    if args.set and not args.attach:
        global NOTEBOOK
        NOTEBOOK = with_overrides(args.set)
        print("pushing a copy with", ", ".join(args.set))

    if not args.attach:
        push()
    pushed = (PUSH_DIR / NOTEBOOK.name).read_bytes()   # the exact notebook this run executes
    status = wait(args.poll, args.timeout)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = RUNS_DIR / stamp
    pull(out_dir)
    (out_dir / "pushed_notebook.ipynb").write_bytes(pushed)   # lets scripts/archive_submission.py replicate it
    print(f"\npulled to {out_dir}")

    if status != "COMPLETE":
        print(f"kernel finished with status {status} -- see {out_dir / NOTEBOOK.name} for the traceback")
        sys.exit(1)

    sub_path = summarize(out_dir)
    if args.submit:
        if not sub_path:
            print("nothing to submit")
            sys.exit(1)
        track = sub_path.stem.split("_")[1]                # submission_<track>.csv
        submit(sub_path, args.message or f"{track} track | {out_dir.name}")


if __name__ == "__main__":
    main()
