"""Minimal 5-field cron matcher (no external dependency).

Supports the standard `minute hour day-of-month month day-of-week` syntax with
`*`, `*/n`, `a`, `a-b`, `a-b/n`, and comma lists. Day-of-week is 0-6 with Sunday
as 0 (7 also accepted as Sunday). When both day-of-month and day-of-week are
restricted, standard cron OR-semantics apply.
"""

from __future__ import annotations

from datetime import datetime


def _parse_field(field: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        base = part
        if "/" in part:
            base, step_str = part.split("/", 1)
            step = int(step_str)
            if step <= 0:
                raise ValueError("cron step must be positive")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            start_str, end_str = base.split("-", 1)
            start, end = int(start_str), int(end_str)
        else:
            start = end = int(base)
        for value in range(start, end + 1, step):
            if low <= value <= high:
                values.add(value)
    return values


def cron_matches(expression: str, moment: datetime) -> bool:
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError("cron expression must have 5 fields")
    minutes = _parse_field(fields[0], 0, 59)
    hours = _parse_field(fields[1], 0, 23)
    days = _parse_field(fields[2], 1, 31)
    months = _parse_field(fields[3], 1, 12)
    dow_raw = _parse_field(fields[4], 0, 7)
    dows = {0 if value == 7 else value for value in dow_raw}

    if moment.minute not in minutes or moment.hour not in hours or moment.month not in months:
        return False

    # Python weekday: Mon=0..Sun=6; cron: Sun=0..Sat=6.
    cron_dow = (moment.weekday() + 1) % 7
    dom_restricted = fields[2] != "*"
    dow_restricted = fields[4] != "*"
    dom_ok = moment.day in days
    dow_ok = cron_dow in dows
    if dom_restricted and dow_restricted:
        return dom_ok or dow_ok
    if dom_restricted:
        return dom_ok
    if dow_restricted:
        return dow_ok
    return True


def cron_due(expression: str, now_ts: float, last_run_ts: float | None) -> bool:
    """True if the job should fire now and hasn't already fired this minute."""
    try:
        if not cron_matches(expression, datetime.fromtimestamp(now_ts)):
            return False
    except (ValueError, TypeError):
        return False
    if last_run_ts is not None and int(last_run_ts // 60) == int(now_ts // 60):
        return False
    return True
