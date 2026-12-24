"""The hours in which this machine may use the GPU.

The 4090 is also the owner's work machine. During office hours the GPU has to
be free, so runs are confined to a window: weekdays 17:30 -> 07:30, and the
whole weekend. A 30-minute cushion sits on each side of the stated 08:00-17:00
work day, because the point of the window is that nobody notices it.

Blocked, therefore, is exactly: Mon-Fri, 07:30 <= t < 17:30, minus the days in
HOLIDAYS. Everything else is open -- which means Friday 17:30 runs straight
through to Monday 07:30 without interruption (62 hours).

HOLIDAYS is an explicit list of dates the owner has said they are not working,
never a rule. A computed holiday calendar would eventually hand the GPU to a
run on a day the owner turned out to be at their desk, which is the one failure
this module exists to prevent; a date that has to be typed in cannot do that
silently. Dates in the past are harmless and are left in as a record.

Two callers use this:

  * ``night_runner.py`` asks ``seconds_until_close`` before starting a unit of
    work, and refuses to start one that would not finish inside the window.
  * the same runner uses it again as a hard backstop, killing a unit that is
    still alive at the boundary. Per-fold resume (``resume_utils.fold_is_done``)
    makes that cheap: a killed fold is simply not done and re-runs later.

Resolution is one minute; the scan-forward implementation is deliberately dumb
so that the weekend case needs no special-casing.
"""

import argparse
import datetime as dt
import json

# The stated work day, which this module pads.
WORK_START = dt.time(8, 0)
WORK_END = dt.time(17, 0)
CUSHION_MIN = 30

# Derived blocked interval, weekdays only.
BLOCK_START = dt.time(7, 30)
BLOCK_END = dt.time(17, 30)

# Days off, stated by the owner, treated exactly like a weekend.
HOLIDAYS = {
    dt.date(2026, 12, 25),      # Christmas Day (Fri) -- owner off, 2026-12-24
}

_STEP = dt.timedelta(minutes=1)
# Friday 17:30 -> Monday 07:30 is 62 h; a week is a safe scan ceiling.
_MAX_SCAN = dt.timedelta(days=8)


def is_blocked(when):
    """True if the GPU must stay free at ``when`` (a naive local datetime)."""
    if when.weekday() >= 5:          # Saturday, Sunday
        return False
    if when.date() in HOLIDAYS:
        return False
    return BLOCK_START <= when.time() < BLOCK_END


def is_open(when):
    return not is_blocked(when)


def _scan(when, want_blocked):
    """First minute at or after ``when`` whose blocked-ness is ``want_blocked``.

    Returns None if the scan ceiling is reached, which cannot happen for either
    of the two states but is not worth an assert at a call site that would then
    have to handle it anyway.
    """
    cur = when.replace(second=0, microsecond=0)
    if cur < when:
        cur += _STEP
    limit = when + _MAX_SCAN
    while cur <= limit:
        if is_blocked(cur) == want_blocked:
            return cur
        cur += _STEP
    return None


def next_close(when):
    """When the current open window ends. Only meaningful while open."""
    return _scan(when, True)


def next_open(when):
    """When the next open window starts. Only meaningful while blocked."""
    return _scan(when, False)


def seconds_until_close(when):
    """Seconds of window left at ``when``; 0 if the window is already closed."""
    if is_blocked(when):
        return 0.0
    closes = next_close(when)
    return (closes - when).total_seconds()


def status(when=None):
    when = when or dt.datetime.now()
    open_now = is_open(when)
    out = {
        "now": when.isoformat(timespec="seconds"),
        "weekday": when.strftime("%a"),
        "open": open_now,
        "window": "weekdays 17:30->07:30 + all weekend"
                  + (f" + {len(HOLIDAYS)} holiday(s)" if HOLIDAYS else ""),
    }
    if when.date() in HOLIDAYS:
        out["holiday"] = when.date().isoformat()
    if open_now:
        closes = next_close(when)
        left = (closes - when).total_seconds()
        out["closes_at"] = closes.isoformat(timespec="seconds")
        out["hours_left"] = round(left / 3600.0, 2)
    else:
        opens = next_open(when)
        out["opens_at"] = opens.isoformat(timespec="seconds")
        out["hours_until_open"] = round((opens - when).total_seconds() / 3600.0, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--at", help="check a specific local time, ISO 8601")
    args = ap.parse_args()
    when = dt.datetime.fromisoformat(args.at) if args.at else None
    print(json.dumps(status(when), indent=2))


if __name__ == "__main__":
    main()
