"""Run the long GPU jobs only outside office hours, one fold at a time.

The 4090 is shared with the owner's work day, so training may only touch it
inside the window ``night_window.py`` defines (weekdays 17:30->07:30, weekends
whole). The 1200-epoch run from docs/gpu_handoff.md section 4.1 is ~19.7 h of
compute, which no single weekday night holds -- so it has to be served in
pieces across several nights.

The piece is one fold. ``train_phase3.py`` / ``train_phase2.py`` already accept
``ONLY_FOLDS`` and already skip folds whose artifacts are on disk
(``resume_utils.fold_is_done``), so a fold is the natural unit: about 2 h at
1200 epochs, written to disk the moment it completes, and re-run from scratch
if it does not. There is no epoch-level resume and this runner does not invent
one.

Two rules keep the GPU off the owner's desk:

  1. A unit is not started unless its budget fits in what is left of the
     window. Budgets come from measured per-epoch seconds (see BUDGETS), not
     from the estimates in the handoff.
  2. A unit still alive when the window closes is killed, process tree and all.
     Rule 1 makes this rare; rule 2 is what makes the guarantee hold when a
     fold runs slower than measured. The cost is bounded by one fold, and a
     killed fold is cleanly "not done" -- ``fold_is_done`` requires the OOF,
     test and report files, which are written only after the fold finishes.
     A checkpoint left behind by a killed fold is overwritten on the re-run.

Per-fold artifacts do not amount to a run: ``train_phase3.py`` skips the pooled
summary whenever ``ONLY_FOLDS`` is set, deliberately, because averaging test
predictions over folds that did not run would silently scale them down. So each
arm's queue ends with a pooled pass that sets no ONLY_FOLDS, reuses all five
folds from disk and writes the summary. It trains nothing and takes minutes.

Usage:

    python -I night_runner.py --job p1200 --plan     # show the queue, run nothing
    python -I night_runner.py --job p1200            # serve it across nights

Status lands in logs/night_runner_<job>.log, and progress is the artifacts
themselves -- kill this script at any time and re-running it picks up where the
folds left off.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# -I (which the handoff uses for the other scripts) drops the script's own
# directory from sys.path, so the sibling imports below need it back.
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import night_window                                            # noqa: E402
from resume_utils import fold_is_done, fold_paths              # noqa: E402

LOG_DIR = os.path.join(HERE, "logs")

# Measured per-epoch seconds, from the full rep2/gpu600 traces (15,000 epochs).
#
# norouting is 5.94 and not the handoff's 6.36: that figure was pulled up by
# rep2's norouting fold 4 alone, where 375 of 600 epochs ran over 8 s against
# 0 of 600 in folds 0-3 -- the GPU contention recorded in section 4.3(c), not
# the model's cost. phase3's fold 4 shows the same contention far more weakly
# (4.2% of epochs) so its mean stands.
PER_EPOCH_SEC = {"phase2": 3.86, "phase3": 5.89, "norouting": 5.94}

# What a fold is allowed to take before the runner stops trusting the estimate.
# 1.25x covers the spread between fold means (5.80-6.03 on clean folds) with
# room left; a fold that needs more than this is contended, and finishing it
# inside the window was never on.
BUDGET_MARGIN = 1.25

# Pooled passes train nothing -- they read five folds off disk and aggregate.
POOLED_BUDGET_H = 0.5

CHECK_INTERVAL_SEC = 20


def log(job, msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, f"night_runner_{job}.log"), "a",
              encoding="utf-8") as fh:
        fh.write(line + "\n")


class Unit:
    """One schedulable piece of work: a fold, or an arm's pooled pass."""

    def __init__(self, name, script, env, budget_h, done_paths=None):
        self.name = name
        self.script = script
        self.env = env
        self.budget_h = budget_h
        self.done_paths = done_paths or {}

    def is_done(self):
        if not self.done_paths:
            return False
        return fold_is_done(self.done_paths)

    def command(self):
        return [sys.executable, "-u", self.script]


def p1200_queue():
    """Section 4.1: phase3 + no-routing, 1200 epochs, 5 folds each.

    warm_start is pinned to the original reports_phase2_gpu600 checkpoints, as
    section 4.1 requires -- this run answers whether the r-max argmax converges,
    and a different warm start would put a fresh draw in the way of that.
    """
    arms = [
        ("phase3", "reports_phase3_p1200", "config/phase3_gpu600.json"),
        ("norouting", "reports_norouting_p1200", "config/norouting_gpu600.json"),
    ]
    units = []
    for arm, out_dir, config in arms:
        base = {
            "TRACE": "1",
            "EPOCHS": "1200",
            "OUT_DIR": out_dir,
            "PHASE3_CONFIG": config,
            "PHASE2_CKPT_DIR": "reports_phase2_gpu600/checkpoints",
        }
        budget = 1200 * PER_EPOCH_SEC[arm] * BUDGET_MARGIN / 3600.0
        for k in range(5):
            abs_out = os.path.join(HERE, out_dir)
            units.append(Unit(
                name=f"{arm}/fold{k}",
                script="train_phase3.py",
                env={**base, "ONLY_FOLDS": str(k)},
                budget_h=budget,
                # train_phase3.py writes checkpoints under <out_dir>/checkpoints
                # and names them phase3_* for both arms (one script, two configs).
                done_paths=fold_paths(abs_out, os.path.join(abs_out, "checkpoints"),
                                      "phase3", k),
            ))
        units.append(Unit(
            name=f"{arm}/pooled",
            script="train_phase3.py",
            env=dict(base),            # no ONLY_FOLDS -> reuse folds, write summary
            budget_h=POOLED_BUDGET_H,
        ))
    return units


def smoke_queue():
    """Two epochs into a throwaway directory, to prove the plumbing.

    The one recurring way this project loses a night is a dropped
    PHASE3_CONFIG/PHASE2_CONFIG: the default config is 50 epochs on composite
    selection, so a run with the variable missing goes wrong without erroring
    (rep1, 10 hours). This job exercises the same env-building code path the
    real queue uses, so the child's first log line can be read against intent
    per section 4.3(a) before anything long is committed to.

    Delete reports_smoke_night/ afterwards; nothing cites it.
    """
    out_dir = "reports_smoke_night"
    abs_out = os.path.join(HERE, out_dir)
    env = {
        "TRACE": "1",
        "EPOCHS": "2",
        "OUT_DIR": out_dir,
        "PHASE3_CONFIG": "config/phase3_gpu600.json",
        "PHASE2_CKPT_DIR": "reports_phase2_gpu600/checkpoints",
        "ONLY_FOLDS": "0",
    }
    return [Unit(name="smoke/fold0", script="train_phase3.py", env=env,
                 budget_h=0.25,
                 done_paths=fold_paths(abs_out, os.path.join(abs_out, "checkpoints"),
                                       "phase3", 0))]


QUEUES = {"p1200": p1200_queue, "smoke": smoke_queue}


def kill_tree(proc):
    """Kill the child and everything it spawned.

    terminate() alone leaves DataLoader workers and the CUDA context behind on
    Windows, and a half-dead worker holding GPU memory is exactly what this
    runner exists to prevent.
    """
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def wait_for_window(job, needed_h):
    """Block until the window is open with ``needed_h`` to spare."""
    announced = None
    while True:
        now = dt.datetime.now()
        left_h = night_window.seconds_until_close(now) / 3600.0
        if left_h >= needed_h:
            return
        if night_window.is_open(now):
            closes = night_window.next_close(now)
            reason = (f"{left_h:.2f} h left before {closes:%a %H:%M}, "
                      f"unit needs {needed_h:.2f} h")
        else:
            opens = night_window.next_open(now)
            reason = f"window shut, opens {opens:%a %H:%M}"
        if reason != announced:
            log(job, f"  waiting -- {reason}")
            announced = reason
        time.sleep(CHECK_INTERVAL_SEC)


def run_unit(job, unit):
    """Run one unit, killing it if the window closes under it.

    Returns "done", "killed", or "failed:<rc>".
    """
    env = dict(os.environ)
    env.update(unit.env)
    log(job, f"START {unit.name} (budget {unit.budget_h:.2f} h) "
             f"{' '.join(f'{k}={v}' for k, v in sorted(unit.env.items()))}")

    log_path = os.path.join(LOG_DIR, f"night_{job}_{unit.name.replace('/', '_')}.log")
    started = time.time()
    with open(log_path, "a", encoding="utf-8") as sink:
        proc = subprocess.Popen(unit.command(), cwd=HERE, env=env,
                                stdout=sink, stderr=subprocess.STDOUT)
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if night_window.is_blocked(dt.datetime.now()):
                log(job, f"  WINDOW CLOSED mid-unit -- killing {unit.name} "
                         f"after {(time.time() - started) / 3600.0:.2f} h; "
                         f"the fold is not marked done and will re-run")
                kill_tree(proc)
                return "killed"
            time.sleep(CHECK_INTERVAL_SEC)

    spent = (time.time() - started) / 3600.0
    if rc == 0:
        log(job, f"DONE  {unit.name} in {spent:.2f} h (log {log_path})")
        return "done"
    log(job, f"FAILED {unit.name} rc={rc} after {spent:.2f} h -- see {log_path}")
    return f"failed:{rc}"


def plan(job, units):
    """Show the queue and simulate which window each pending unit lands in.

    The simulation walks the same window arithmetic the runner uses, charging
    each unit its budget. Real units finish sooner than their budget, so the
    nights it predicts are a worst case for scheduling, not a forecast of when
    the job ends -- both totals are printed so the two are not confused.
    """
    now = dt.datetime.now()
    print(json.dumps(night_window.status(now), indent=2, ensure_ascii=False))

    print(f"\nqueue '{job}':")
    pending, budget_total, expect_total = [], 0.0, 0.0
    for u in units:
        if u.is_done():
            print(f"  DONE     {u.name:22s}")
            continue
        pending.append(u)
        budget_total += u.budget_h
        expect_total += u.budget_h / BUDGET_MARGIN if u.budget_h > POOLED_BUDGET_H \
            else u.budget_h

    cursor = now
    night = 0
    night_label = None
    for u in pending:
        while night_window.seconds_until_close(cursor) / 3600.0 < u.budget_h:
            cursor = night_window.next_open(cursor) if night_window.is_blocked(cursor) \
                else night_window.next_open(night_window.next_close(cursor))
        # A window is identified by when it shuts, not by the cursor's date:
        # one window spans midnight, so dating it would split it in two.
        closes = night_window.next_close(cursor)
        if closes != night_label:
            night, night_label = night + 1, closes
            print(f"  -- window {night}: {cursor:%a %m-%d %H:%M} -> "
                  f"{closes:%a %H:%M} ({(closes - cursor).total_seconds() / 3600:.1f} h left)")
        print(f"  pending  {u.name:22s} budget {u.budget_h:5.2f} h  "
              f"start ~{cursor:%H:%M}")
        cursor += dt.timedelta(hours=u.budget_h)

    print(f"\n  pending: {len(pending)} units, {budget_total:.2f} h budgeted "
          f"({expect_total:.2f} h expected at measured per-epoch rates)")
    print(f"  finishes by ~{cursor:%a %Y-%m-%d %H:%M} in the worst case")
    print("  weekday night holds 14.0 h; Fri 17:30 -> Mon 07:30 holds 61.5 h")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=sorted(QUEUES))
    ap.add_argument("--plan", action="store_true",
                    help="print the queue and the current window, run nothing")
    ap.add_argument("--ignore-window", action="store_true",
                    help="run regardless of office hours. For --job smoke only: "
                         "it defeats the entire point for a real job")
    args = ap.parse_args()

    if args.ignore_window:
        if args.job != "smoke":
            ap.error("--ignore-window is for --job smoke; a real job run during "
                     "office hours is the thing this runner exists to prevent")
        # Neutralise both guards: the pre-flight budget check and the mid-unit kill.
        night_window.is_blocked = lambda when: False
        night_window.seconds_until_close = lambda when: 86400.0

    units = QUEUES[args.job]()
    if args.plan:
        plan(args.job, units)
        return 0

    log(args.job, f"=== night_runner {args.job}: {len(units)} units ===")
    for unit in units:
        if unit.is_done():
            log(args.job, f"SKIP  {unit.name} -- artifacts already on disk")
            continue
        while True:
            wait_for_window(args.job, unit.budget_h)
            result = run_unit(args.job, unit)
            if result == "done":
                break
            if result == "killed":
                continue           # next window
            log(args.job, f"ABORT: {unit.name} returned {result}. "
                          "Stopping -- a failed stage must not warm-start the next.")
            return 1
    log(args.job, f"=== night_runner {args.job}: all units done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
