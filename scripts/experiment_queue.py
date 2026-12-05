#!/usr/bin/env python3
"""Train queued notebook experiments on Kaggle, submit them, and log every score.

    .venv/bin/python scripts/experiment_queue.py [--max-submissions N] [--reserve R] [--until HH:MM] [--dry-run]

Reads experiments/queue.json. Each experiment overrides some Section 3 settings of
eurosat_colab.ipynb (the notebook's current defaults are the baseline;
"overrides": {"TRACK": "\\"medium\\""} trains the medium track). For each
pending experiment it builds a variant notebook (the root notebook is never modified),
pushes it to the shared Kaggle kernel, waits, pulls the output into kaggle_runs/<stamp>/
and checks that the pulled run really is this experiment (another session may have
pushed in between). Trained experiments are submitted while the daily budget allows
(Kaggle's cap minus --reserve for teammates); when it is used up, the script keeps
training ahead and sleeps until the budget resets at 00:00 UTC. Runs predicting less than
--min-sealake of the test set as SeaLake are marked 'skipped' instead of submitted (a low
SeaLake share has predicted every large score drop so far). Every submission is
appended to experiments/results.csv and to SUBMISSIONS.md, and queue.json is updated
after every step, so the script can be stopped and restarted at any time.

Stops when the queue is done, after --max-submissions submissions, or at --until
(local time; the next occurrence of that time).
"""
import argparse
import ast
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_run as kr  # push / wait / pull helpers for the shared kernel
from archive_submission import apply_overrides, archive   # setting overrides, submissions/<track>/NNN_<run>/ folders

kr.NOTEBOOK_ROOT = kr.NOTEBOOK      # the real notebook; kr.NOTEBOOK is pointed at each variant before pushing
ROOT = kr.ROOT
QUEUE = ROOT / "experiments" / "queue.json"
RESULTS = ROOT / "experiments" / "results.csv"
LOCK = ROOT / "experiments" / ".lock"
VARIANTS = ROOT / "experiments" / "variants"
SUBMISSIONS_MD = ROOT / "SUBMISSIONS.md"
DAILY_CAP = 15                      # Kaggle submissions per team per UTC day for this competition
RESULT_FIELDS = ["time_utc", "name", "change", "non_course", "overrides", "run_name", "run_dir",
                 "val_acc", "class_mix_gap", "public_score", "submitted_by", "submission_no"]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def kaggle(*args, retries=4):
    # Run the Kaggle CLI, retrying transient failures. Returns stdout.
    for attempt in range(1, retries + 1):
        r = subprocess.run(kr.KAGGLE + list(args), capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        log(f"kaggle {' '.join(args[:2])} failed (attempt {attempt}): {r.stderr.strip()[-300:]}")
        time.sleep(30 * attempt)
    raise RuntimeError(f"kaggle {' '.join(args)} kept failing")


# ---- queue -----------------------------------------------------------------------------------

def load_queue():
    return json.loads(QUEUE.read_text())


def save_queue(q):
    tmp = QUEUE.with_suffix(".tmp")
    tmp.write_text(json.dumps(q, indent=2) + "\n")
    tmp.replace(QUEUE)


def update_experiment(name, **fields):
    q = load_queue()                # re-read: Claude may have added experiments meanwhile
    for e in q["experiments"]:
        if e["name"] == name:
            e.update(fields)
    save_queue(q)


# ---- variant notebooks --------------------------------------------------------------------------

def build_variant(exp):
    # Write the root notebook with this experiment's overrides to experiments/variants/<name>/.
    nb = json.loads(kr.NOTEBOOK_ROOT.read_text(encoding="utf-8"))
    apply_overrides(nb, {"SMOKE_TEST": "False", **exp.get("overrides", {})})
    out = VARIANTS / exp["name"] / kr.NOTEBOOK_ROOT.name   # same file name: kernel-metadata.json expects it
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---- training -------------------------------------------------------------------------------------

def wait_until_idle(poll=60, limit=3 * 3600):
    start = time.monotonic()
    while kr.kernel_status() not in kr.DONE_STATUSES:
        if time.monotonic() - start > limit:
            raise TimeoutError("kernel busy for hours - another session is using it")
        log("kernel busy (another run in progress) - waiting")
        time.sleep(poll)


def literal(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None                 # an expression, e.g. a list comprehension: not checked


def check_run(run_dir, exp, pushed_at):
    # True if the pulled run is this experiment: started after our push, with our settings.
    cfg = json.loads((run_dir / "config.json").read_text())
    started = datetime.strptime(cfg["RUN_NAME"].split("_", 1)[1][:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
    if started < pushed_at - timedelta(minutes=2):
        return False, f"run started {started:%H:%M} UTC, before our push"
    for name, value in exp.get("overrides", {}).items():
        want = literal(value)
        if want is None or name not in cfg:
            continue
        got = cfg[name]
        if isinstance(want, tuple):
            want = list(want)
        if got != want:
            return False, f"{name}={got!r} in the run, expected {want!r}"
    if cfg.get("SMOKE_TEST"):
        return False, "smoke-test run"
    return True, ""


def train(exp):
    variant = build_variant(exp)
    wait_until_idle()
    kr.NOTEBOOK = variant
    pushed = variant.read_bytes()                       # exactly what Kaggle runs, kept with the output
    pushed_at = datetime.now(timezone.utc)
    log(f"training {exp['name']}: {exp.get('change', '')}")
    kr.push()
    status = kr.wait(30, 3600)
    out = kr.pull(ROOT / "kaggle_runs" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    (out / "pushed_notebook.ipynb").write_bytes(pushed)
    if status != "COMPLETE":
        return None, f"kernel {status}; see {out}"
    runs = sorted((out / "runs").glob("*")) if (out / "runs").exists() else []
    if not runs or not kr.submission_csv(runs[-1]).exists():
        return None, f"no submission CSV in {out}"
    ok, why = check_run(runs[-1], exp, pushed_at)
    if not ok:
        return None, f"collision: {why}"
    return runs[-1], ""


def run_metrics(run_dir):
    # Validation accuracy (best checkpoint, with TTA) and class-mix gap from the run's experiment_log.csv.
    log_csv = run_dir.parent.parent / "experiment_log.csv"
    if not log_csv.exists():
        return "", ""
    row = list(csv.DictReader(io.StringIO(log_csv.read_text())))[-1]
    gap = row.get("class_mix_gap", "")
    return row.get("val_acc_final", ""), f"{float(gap):.3f}" if gap else ""


def sealake_share(run_dir):
    # Fraction of test images the run predicts as SeaLake. Every submission scoring >= 0.67 had 23.5-24.5 %;
    # every one at 19.3 % or less lost 0.05-0.11 (SUBMISSIONS.md), so a low share predicts a large drop.
    rows = list(csv.DictReader(kr.submission_csv(run_dir).open()))
    return sum(r["label"] == "SeaLake" for r in rows) / len(rows)


# ---- submissions ------------------------------------------------------------------------------------

def submissions():
    out = kaggle("competitions", "submissions", kr.COMPETITION, "--csv", "--page-size", "200")
    return list(csv.DictReader(io.StringIO(out[out.index("ref,"):])))


def budget_left(reserve):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    used = sum(1 for s in submissions() if s["date"].startswith(today))
    return DAILY_CAP - used - reserve


def already_submitted(run_name):
    # Score if this run's CSV was already submitted, e.g. by another session ("small track | <pull dir>").
    pulls = {p.parent.parent.name for p in (ROOT / "kaggle_runs").glob(f"*/runs/{run_name}")}
    for s in submissions():
        d = s["description"]
        if run_name in d or any(f"| {p}" in d for p in pulls):
            return s
    return None


def submit(run_dir, exp):
    msg = f"auto | {exp['name']} | {run_dir.name} | {exp.get('change', '')}"[:480]
    kaggle("competitions", "submit", kr.COMPETITION, "-f", str(kr.submission_csv(run_dir)), "-m", msg)
    for _ in range(40):                                 # scoring usually takes under a minute
        time.sleep(20)
        for s in submissions():
            if exp["name"] in s["description"] and run_dir.name in s["description"]:
                if "ERROR" in s.get("status", ""):
                    raise RuntimeError(f"Kaggle could not score the submission: {s['status']}")
                if s.get("publicScore"):
                    return s
    raise TimeoutError("submitted, but no score after 13 minutes")


def seconds_to_reset():
    now = datetime.now(timezone.utc)
    reset = (now + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    return (reset - now).total_seconds()


# ---- logging ------------------------------------------------------------------------------------------

def rel(path):
    # Path relative to the repo when it is inside it (for links in SUBMISSIONS.md), else unchanged.
    path = Path(path).resolve()
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def next_submission_no():
    rows = re.findall(r"^\| (\d+) \|", SUBMISSIONS_MD.read_text(), re.M)
    return int(rows[-1]) + 1 if rows else 1


def record(exp, run_dir, sub, by):
    val, gap = run_metrics(run_dir)
    no = next_submission_no()
    nb = run_dir.parent.parent / "pushed_notebook.ipynb"
    folder = archive(no, run_dir, notebook=nb if nb.exists() else VARIANTS / exp["name"] / kr.NOTEBOOK_ROOT.name,
                     score=sub["publicScore"], note=f"experiment `{exp['name']}`: {exp.get('change', '')}; submitted by {by}")
    add_to_submissions_md(exp, run_dir, sub, val, gap, by, no, folder)
    new = not RESULTS.exists()
    with RESULTS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(time_utc=sub["date"], name=exp["name"], change=exp.get("change", ""),
                        non_course=exp.get("non_course", False), overrides=json.dumps(exp.get("overrides", {})),
                        run_name=run_dir.name, run_dir=str(run_dir.parent.parent.relative_to(ROOT)),
                        val_acc=val, class_mix_gap=gap, public_score=sub["publicScore"],
                        submitted_by=by, submission_no=no))
    return no


def add_to_submissions_md(exp, run_dir, sub, val, gap, by, no, folder):
    # Append a row to the overview table and a details entry for submission number `no`.
    text = SUBMISSIONS_MD.read_text()
    rows = [m for m in re.finditer(r"^\| (\d+) \|.*\|\s*\**([\d.]+)\**\s*\|$", text, re.M)]
    best = max((float(m.group(2)) for m in rows), default=0.0)
    score = float(sub["publicScore"])
    flag = ", not in the course" if exp.get("non_course") else ""
    when = sub["date"][5:16]
    row = (f"| {no} | {when} | `{run_dir.name}` | {exp.get('change', exp['name'])} (auto{flag}) | "
           f"{val or '—'} | {gap or '—'} | {'**' if score > best else ''}{score:.4f}{'**' if score > best else ''} |")
    end = rows[-1].end() if rows else text.index("\n", text.index("|---|"))
    text = text[:end] + "\n" + row + text[end:]
    overrides = ", ".join(f"`{k} = {v}`" for k, v in exp.get("overrides", {}).items()) or "none"
    detail = (f"### #{no} — `{run_dir.name}` (Kaggle run `{run_dir.parent.parent.relative_to(ROOT)}`, "
              f"submitted by {by})\n\n"
              f"- **Experiment:** `{exp['name']}` from `experiments/queue.json`"
              f"{' (not in the course)' if exp.get('non_course') else ''}. {exp.get('why', '')}\n"
              f"- **Change from the notebook defaults at the time:** {overrides}.\n"
              f"- **Result:** val {val or '—'}, mix gap {gap or '—'}, **public {score:.4f} "
              f"({score - best:+.4f} vs the best before it, {best:.4f})**.\n"
              f"- **Replicate:** `{rel(folder)}/` (notebook, CSV, config, weights).\n\n")
    marker = "---\n\n## Template for new entries"
    i = text.index(marker) if marker in text else len(text)
    SUBMISSIONS_MD.write_text(text[:i] + detail + text[i:])


# ---- main loop -------------------------------------------------------------------------------------

def stop_time(until):
    if not until:
        return None
    h, m = map(int, until.split(":"))
    now = datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-submissions", type=int, default=12, help="stop after this many submissions (default 12)")
    ap.add_argument("--reserve", type=int, default=3, help="daily submissions left for teammates (default 3)")
    ap.add_argument("--until", default=None, help="stop at this local time, HH:MM (default: when the queue is done)")
    ap.add_argument("--max-ahead", type=int, default=6, help="trained-but-unsubmitted runs to keep at most (default 6)")
    ap.add_argument("--min-sealake", type=float, default=0.21,
                    help="skip (don't submit) runs predicting less than this share of SeaLake (default 0.21; 0 = off)")
    ap.add_argument("--dry-run", action="store_true", help="build the variant notebooks and show the budget, nothing else")
    args = ap.parse_args()

    if LOCK.exists():
        pid = int(LOCK.read_text().strip() or 0)
        if pid and Path(f"/proc/{pid}").exists():
            sys.exit(f"another experiment_queue.py is running (pid {pid})")
    LOCK.write_text(str(os.getpid()))
    try:
        deadline = stop_time(args.until)
        if args.dry_run:
            for e in load_queue()["experiments"]:
                if e.get("status", "pending") == "pending":
                    log(f"{e['name']}: variant OK -> {build_variant(e).relative_to(ROOT)}")
            log(f"budget left today (after reserve {args.reserve}): {budget_left(args.reserve)}; "
                f"kernel: {kr.kernel_status()}")
            return
        submitted = 0
        while submitted < args.max_submissions:
            if deadline and datetime.now() >= deadline:
                log("stop time reached"); break
            exps = load_queue()["experiments"]
            trained = [e for e in exps if e.get("status") == "trained"]
            pending = [e for e in exps if e.get("status", "pending") == "pending"]

            for e in trained:                           # submit whatever the budget allows
                if submitted >= args.max_submissions:
                    break
                run_dir = ROOT / e["run_dir"]
                prior = already_submitted(run_dir.name)
                if prior:
                    no = record(e, run_dir, prior, "another session")
                    update_experiment(e["name"], status="submitted", public_score=prior["publicScore"], submission_no=no)
                    log(f"{e['name']}: already submitted elsewhere, public {prior['publicScore']}")
                    continue
                share = sealake_share(run_dir)
                if share < args.min_sealake:
                    update_experiment(e["name"], status="skipped", note=(
                        f"Trained, not submitted: predicts {share:.1%} SeaLake (good runs: 23.5-24.5 %; "
                        f"--min-sealake {args.min_sealake}). Set status back to 'trained' to submit it anyway."))
                    log(f"{e['name']}: skipped, only {share:.1%} SeaLake predicted")
                    continue
                if budget_left(args.reserve) <= 0:
                    break
                try:
                    sub = submit(run_dir, e)
                except Exception as err:                # one bad submission must not end the night
                    submitted += 1                      # it may still have used up a submission
                    update_experiment(e["name"], status="failed", last_error=f"submit: {err}")
                    log(f"{e['name']}: submission failed: {err}")
                    continue
                no = record(e, run_dir, sub, "experiment_queue.py")
                submitted += 1
                update_experiment(e["name"], status="submitted", public_score=sub["publicScore"], submission_no=no)
                log(f"{e['name']}: public {sub['publicScore']} (submission #{no})")

            exps = load_queue()["experiments"]
            trained = [e for e in exps if e.get("status") == "trained"]
            pending = [e for e in exps if e.get("status", "pending") == "pending"]
            if pending and len(trained) < args.max_ahead:
                e = pending[0]
                try:
                    run_dir, err = train(e)
                except Exception as exc:                # Kaggle API trouble, timeouts: try the next one
                    run_dir, err = None, f"error: {exc}"
                if run_dir is None:
                    tries = e.get("tries", 0) + 1
                    update_experiment(e["name"], tries=tries, last_error=err,
                                      status="pending" if err.startswith("collision") and tries < 3 else "failed")
                    log(f"{e['name']}: {err}")
                else:
                    update_experiment(e["name"], status="trained", run_dir=str(run_dir.relative_to(ROOT)))
                    log(f"{e['name']}: trained -> {run_dir.relative_to(ROOT)}")
                continue
            if trained:                                 # nothing to train, budget used up: wait for the reset
                wait = seconds_to_reset()
                if deadline:
                    wait = min(wait, max(0, (deadline - datetime.now()).total_seconds()))
                log(f"daily budget used up; sleeping {wait / 60:.0f} min until the reset")
                time.sleep(max(wait, 60))
                continue
            log("queue done"); break
        log(f"finished: {submitted} submissions this session")
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
