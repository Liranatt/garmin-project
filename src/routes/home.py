"""Coach home: the "Progress" block of the first screen.

``GET /api/v1/home/progress`` returns, in one call:
  weight   daily Garmin weights, a gap-aware trend line, the straight goal line from the profile's
           start point to its goal point, where the trend stands against it, the recent rate and the
           rate still needed
  waist    tape measurements (Start here) merged with the weekly check-in waist
  lifts    best estimated 1RM per session for a few key lifts (bodyweight lifts: best reps)
  sessions workouts per week (walking excluded) against a weekly target, and the streak of weeks
           that met it

The math lives in small pure functions (unit-tested without a DB); the route only reads rows.
Nothing personal is hard-coded: goal numbers come from ``user_profile``, the weekly target from
``WEEKLY_SESSION_TARGET``.
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from fastapi import APIRouter, Query

from ..nutrition import db
from ..nutrition.store import day_view
from .onboarding import today_local

router = APIRouter(prefix="/api/v1", tags=["home"])

TREND_ALPHA = 0.1             # Hacker's-Diet style smoothing per day of data
RATE_WINDOW_DAYS = 21         # weekly rate = OLS slope of raw weights over this window
RATE_MIN_POINTS = 4
SAFE_RATE_PCT = 1.0           # % of body weight per week above which the needed rate is flagged
NON_SESSION_TYPES = {"walking"}

# Exercise keys as they appear in ``strength_sets_truth.exercise`` (same as the effective view). "Overhead press" is the
# standing barbell military press.
KEY_LIFTS: List[Dict[str, Any]] = [
    {"key": "squat", "label": "Back squat", "exercises": ["barbell_back_squat", "squat", "back_squat"]},
    {"key": "bench", "label": "Bench press", "exercises": ["barbell_bench_press", "bench_press"]},
    {"key": "deadlift", "label": "Deadlift", "exercises": ["barbell_deadlift", "deadlift"]},
    {"key": "rdl", "label": "Romanian deadlift", "exercises": ["romanian_deadlift", "barbell_romanian_deadlift"]},
    {"key": "ohp", "label": "Overhead press", "exercises": ["overhead_barbell_press", "barbell_shoulder_press",
                                                            "overhead_press", "military_press"]},
    {"key": "pullup", "label": "Pull-ups", "exercises": ["pull_up", "wide_grip_pull_up", "chin_up"],
     "bodyweight": True},
]


def weekly_target() -> int:
    try:
        return max(1, int(os.getenv("WEEKLY_SESSION_TARGET", "3")))
    except ValueError:
        return 3


def _r(v: Optional[float], nd: int = 2) -> Optional[float]:
    return None if v is None else round(float(v), nd)


# ---- pure math -------------------------------------------------------------------------------

def trend_series(points: Sequence[Tuple[date, float]], alpha: float = TREND_ALPHA) -> List[Tuple[date, float]]:
    """Exponentially smoothed weight, one value per weigh-in.

    A weigh-in after a gap of ``g`` days moves the trend as much as ``g`` daily weigh-ins would:
    ``a = 1 - (1 - alpha) ** g``. The first weigh-in starts the trend.
    """
    out: List[Tuple[date, float]] = []
    prev_d: Optional[date] = None
    t: Optional[float] = None
    for d, w in sorted(points):
        if t is None:
            t = float(w)
        else:
            g = max(1, (d - prev_d).days)
            a = 1 - (1 - alpha) ** g
            t = t + a * (float(w) - t)
        out.append((d, t))
        prev_d = d
    return out


def weekly_rate(points: Sequence[Tuple[date, float]], today: date,
                window: int = RATE_WINDOW_DAYS, min_points: int = RATE_MIN_POINTS) -> Optional[float]:
    """kg per week: least-squares slope of the raw weights in the last ``window`` days (None if too few)."""
    recent = [(d, w) for d, w in points if 0 <= (today - d).days < window]
    if len(recent) < min_points:
        return None
    xs = [(d - today).days for d, _ in recent]
    ys = [float(w) for _, w in recent]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope * 7


def goal_line_value(start: Tuple[date, float], goal: Tuple[date, float], day: date) -> Optional[float]:
    (d0, w0), (d1, w1) = start, goal
    span = (d1 - d0).days
    if span <= 0:
        return None
    f = min(max((day - d0).days / span, 0.0), 1.0)
    return w0 + (w1 - w0) * f


def weight_block(points: Sequence[Tuple[date, float]], profile: Dict[str, Any], today: date) -> Dict[str, Any]:
    trend = trend_series(points)
    cur = trend[-1][1] if trend else None
    start = goal = None
    if profile.get("start_date") and profile.get("start_weight_kg") is not None:
        start = (profile["start_date"], float(profile["start_weight_kg"]))
    if profile.get("goal_date") and profile.get("goal_weight_kg") is not None:
        goal = (profile["goal_date"], float(profile["goal_weight_kg"]))
    expected = goal_line_value(start, goal, today) if start and goal else None
    rate = weekly_rate(points, today)
    needed = None
    rate_flag = False
    if goal and cur is not None:
        weeks_left = (goal[0] - today).days / 7
        if weeks_left > 0:
            needed = (goal[1] - cur) / weeks_left
            rate_flag = abs(needed) > cur * SAFE_RATE_PCT / 100
    last = points[-1] if points else None
    return {
        "series": [{"date": d.isoformat(), "weight_kg": _r(w), "trend_kg": _r(t)}
                   for (d, w), (_, t) in zip(sorted(points), trend)],
        "latest": {"date": last[0].isoformat(), "weight_kg": _r(last[1])} if last else None,
        "trend_kg": _r(cur),
        "goal": ({"start_date": start[0].isoformat(), "start_kg": _r(start[1]),
                  "goal_date": goal[0].isoformat(), "goal_kg": _r(goal[1])} if start and goal else None),
        "expected_today_kg": _r(expected),
        "vs_goal_line_kg": _r(cur - expected) if cur is not None and expected is not None else None,
        "rate_kg_per_week": _r(rate),
        "needed_kg_per_week": _r(needed),
        "needed_rate_above_safe": rate_flag,
        "to_go_kg": _r(cur - goal[1]) if goal and cur is not None else None,
        "days_left": (goal[0] - today).days if goal else None,
    }


def week_start(d: date) -> date:
    """Israeli week: Sunday to Saturday."""
    return d - timedelta(days=(d.weekday() + 1) % 7)


def sessions_block(dates: Iterable[date], today: date, target: int, weeks: int = 8) -> Dict[str, Any]:
    counts: Dict[date, int] = {}
    for d in dates:
        ws = week_start(d)
        counts[ws] = counts.get(ws, 0) + 1
    this_week = week_start(today)
    rows = []
    for i in range(weeks - 1, -1, -1):
        ws = this_week - timedelta(days=7 * i)
        rows.append({"week_start": ws.isoformat(), "sessions": counts.get(ws, 0),
                     "met": counts.get(ws, 0) >= target, "current": ws == this_week})
    streak = 0
    ws = this_week - timedelta(days=7)
    while counts.get(ws, 0) >= target:
        streak += 1
        ws -= timedelta(days=7)
    return {"target_per_week": target, "this_week": counts.get(this_week, 0),
            "streak_weeks": streak, "weeks": rows}


def lift_block(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """rows: {exercise, date, weight_kg, reps, est_1rm_kg} per working set -> per key lift, best per session."""
    out = []
    for lift in KEY_LIFTS:
        names = set(lift["exercises"])
        per_day: Dict[date, Dict[str, Any]] = {}
        for r in rows:
            if r["exercise"] not in names:
                continue
            d = r["date"]
            best = per_day.setdefault(d, {"date": d.isoformat(), "e1rm_kg": None, "top_kg": None,
                                          "reps": None, "max_reps": None})
            e = r.get("est_1rm_kg")
            w = r.get("weight_kg")
            reps = r.get("reps")
            if e is not None and (best["e1rm_kg"] is None or e > best["e1rm_kg"]):
                best["e1rm_kg"], best["top_kg"], best["reps"] = _r(e, 1), _r(w, 1), reps
            if reps is not None and (best["max_reps"] is None or reps > best["max_reps"]):
                best["max_reps"] = reps
        sessions = [per_day[d] for d in sorted(per_day)]
        if not sessions:
            continue
        metric = "max_reps" if lift.get("bodyweight") else "e1rm_kg"
        vals = [s[metric] for s in sessions if s[metric] is not None]
        out.append({"key": lift["key"], "label": lift["label"], "metric": metric,
                    "sessions": sessions[-12:], "latest": vals[-1] if vals else None,
                    "best": max(vals) if vals else None,
                    "first": vals[0] if vals else None})
    return out


# ---- route -----------------------------------------------------------------------------------

def _safe_rows(cur, sql: str, params: Tuple = ()) -> List[Dict[str, Any]]:
    """A missing table (fresh DB) reads as no rows instead of a 500."""
    cur.execute("SAVEPOINT home_q")
    try:
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.execute("RELEASE SAVEPOINT home_q")
        return rows
    except Exception:
        cur.execute("ROLLBACK TO SAVEPOINT home_q")
        return []


@router.get("/home/progress")
def home_progress(days: int = Query(120, ge=14, le=730)):
    today = today_local()
    since = today - timedelta(days=days)
    with db.cursor() as cur:
        prof = (_safe_rows(cur, "SELECT start_date, start_weight_kg, goal_date, goal_weight_kg "
                                "FROM user_profile WHERE id = 1") or [{}])[0]
        if prof.get("start_date") and prof["start_date"] < since:
            since = prof["start_date"]
        weights = _safe_rows(cur, "SELECT date, weight_kg FROM daily_metrics "
                                  "WHERE weight_kg IS NOT NULL AND date >= %s ORDER BY date", (since,))
        meas = _safe_rows(cur, "SELECT date, waist_navel_cm AS waist FROM body_measurements "
                               "WHERE waist_navel_cm IS NOT NULL AND date >= %s", (since,))
        ci = _safe_rows(cur, "SELECT date, waist_cm AS waist FROM daily_checkin "
                             "WHERE waist_cm IS NOT NULL AND date >= %s", (since,))
        acts = _safe_rows(cur, "SELECT date, activity_type FROM activities WHERE date >= %s",
                          (today - timedelta(days=7 * 9),))
        names = sorted({n for lift in KEY_LIFTS for n in lift["exercises"]})
        view = _safe_rows(cur, "SELECT CASE WHEN to_regclass(format('%I.%I', current_schema(), 'strength_sets_truth')) IS NULL "
                               "THEN 'strength_sets_effective' ELSE 'strength_sets_truth' END AS v")
        view = view[0]["v"] if view else "strength_sets_effective"
        sets = _safe_rows(cur, f"""SELECT s.exercise, a.date, s.weight_kg, s.reps, s.est_1rm_kg
                                  FROM {view} s JOIN activities a USING (activity_id)
                                  WHERE NOT s.is_warmup AND s.exercise = ANY(%s) AND a.date >= %s""",
                          (names, today - timedelta(days=365)))
    points = [(r["date"], float(r["weight_kg"])) for r in weights]
    waist: Dict[date, float] = {r["date"]: float(r["waist"]) for r in ci}
    waist.update({r["date"]: float(r["waist"]) for r in meas})  # tape measurement wins on the same day
    session_dates = [r["date"] for r in acts
                     if r["date"] and (r["activity_type"] or "").lower() not in NON_SESSION_TYPES]
    w = sorted(waist.items())
    return {
        "today": today.isoformat(),
        "weight": weight_block(points, prof, today),
        "waist": {"series": [{"date": d.isoformat(), "waist_cm": _r(v, 1)} for d, v in w],
                  "latest_cm": _r(w[-1][1], 1) if w else None,
                  "change_cm": _r(w[-1][1] - w[0][1], 1) if len(w) > 1 else None},
        "lifts": lift_block(sets),
        "sessions": sessions_block(session_dates, today, weekly_target()),
    }


# ---- one day: sleep (watch + check-in) and targets ---------------------------------------------

def _iso_minute(v: Any) -> Optional[str]:
    if v is None:
        return None
    if hasattr(v, "strftime"):
        return v.strftime("%Y-%m-%dT%H:%M")
    t = str(v).strip().replace(" ", "T")
    return t[:16] or None


def _pct(row: Dict[str, Any], col: str, sec_col: str, total: float) -> Optional[float]:
    if row.get(col) is not None:
        return _r(row[col], 1)
    if row.get(sec_col) is not None and total:
        return _r(100.0 * float(row[sec_col]) / total, 1)
    return None


def watch_sleep(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Night summary from a ``daily_metrics`` row; None without sleep. Missing columns read as null."""
    if not row or not row.get("sleep_seconds"):
        return None
    total = float(row["sleep_seconds"])
    # With no stages and no score Garmin filled the night from the bedtime/wake time settings (the watch did not
    # record it), so the hours are not a measurement.
    measured = row.get("sleep_score") is not None or any(
        row.get(c) for c in ("deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec"))
    return {
        "measured": bool(measured),
        "hours": round(total / 3600, 2),
        "score": int(row["sleep_score"]) if row.get("sleep_score") is not None else None,
        "qualifier": row.get("sleep_score_qualifier"),
        "start": _iso_minute(row.get("sleep_start_local")),
        "end": _iso_minute(row.get("sleep_end_local")),
        "deep_pct": _pct(row, "deep_sleep_pct", "deep_sleep_sec", total),
        "rem_pct": _pct(row, "rem_sleep_pct", "rem_sleep_sec", total),
        "light_pct": _pct(row, "light_sleep_pct", "light_sleep_sec", total),
    }


def burn_block(dm: Optional[Dict[str, Any]], day: date, today: date) -> Dict[str, Any]:
    """Calories burned for ``day`` from the watch. ``complete`` only for a finished day on which the
    watch was worn (project rule: ``data_hygiene.classify_non_wear``, i.e. very low steps = not worn)."""
    import pandas as pd

    from ..analytics.data_hygiene import classify_non_wear

    dm = dm or {}
    total, resting, active = dm.get("kcal_total"), dm.get("kcal_resting"), dm.get("kcal_active")
    full, daytime = classify_non_wear(pd.DataFrame([{k: dm.get(k) for k in
                                                     ("sleep_seconds", "sleep_score", "total_steps")}]))
    not_worn = bool(full.iloc[0] or daytime.iloc[0]) or total is None
    finished = day < today
    return {"total": total, "resting": resting, "active": active,
            "complete": bool(finished and not not_worn),
            "reason": None if finished and not not_worn else ("today" if not finished else "not_worn")}


def balance_kcal(intake_kcal: Optional[float], burn: Dict[str, Any]) -> Optional[int]:
    if not burn.get("complete") or intake_kcal is None or burn.get("total") is None:
        return None
    return int(round(float(intake_kcal) - float(burn["total"])))


@router.get("/home/day")
def home_day(date: Optional[date] = None):  # the query parameter is named "date"
    day = date or today_local()
    with db.cursor() as cur:
        dm = (_safe_rows(cur, "SELECT * FROM daily_metrics WHERE date = %s", (day,)) or [None])[0]
        ci = (_safe_rows(cur, "SELECT sleep_hours, sleep_quality FROM daily_checkin WHERE date = %s", (day,))
              or [None])[0]
        prof = (_safe_rows(cur, "SELECT kcal_target, protein_target_g FROM user_profile WHERE id = 1")
                or [{}])[0]
        nd = day_view(cur, day)
    checkin = None
    if ci and (ci["sleep_hours"] is not None or ci["sleep_quality"] is not None):
        checkin = {"hours": None if ci["sleep_hours"] is None else float(ci["sleep_hours"]),
                   "quality": ci["sleep_quality"]}
    burn = burn_block(dm, day, today_local())
    intake_kcal = _r(nd["totals"].get("kcal"), 0) if nd["meals"] else None
    return {
        "date": day.isoformat(),
        "sleep": {"watch": watch_sleep(dm), "checkin": checkin},
        "intake": {"kcal": intake_kcal, "protein_g": _r(nd["totals"].get("protein_g"), 0) if nd["meals"] else None},
        "burn": burn,
        "balance_kcal": balance_kcal(intake_kcal, burn),
        "targets": {"kcal_target": _r(prof.get("kcal_target")),
                    "protein_target_g": _r(prof.get("protein_target_g"))},
    }
