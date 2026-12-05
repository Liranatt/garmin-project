"""Performance view: current, actionable training performance in one call.

``GET /api/v1/performance`` returns the blocks lifts, weekly_sets, adherence, load, running, swimming,
recovery, body and tests. Weeks are Israeli (Sunday to Saturday), the last ``WEEKS`` including the
current one. The math lives in small pure functions (unit-tested without a DB); the route only reads
rows. A missing table or no data gives an empty block, never a 500.
"""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from fastapi import APIRouter

from ..nutrition import db
from ..schedule import availability as av
from ..schedule import own_events as own
from .home import NON_SESSION_TYPES, _r, lift_block, week_start, weight_block
from .onboarding import _TEST_BY_KEY, today_local

router = APIRouter(prefix="/api/v1", tags=["performance"])

SETS_VIEW = "strength_sets_truth"          # the owner's own logged sets take precedence over Garmin's
SETS_VIEW_FALLBACK = "strength_sets_effective"
WEEKS = 8
TARGET_RANGE = [10, 20]                    # hard sets per muscle group per week (common guideline)
JUMP_PCT = 30.0
RHR_FLAG_BPM = 5.0
ENDURANCE_DAYS = 180
PROTEIN_DAYS = 14

MUSCLE_GROUPS = ["back", "chest", "legs", "shoulders", "arms", "core", "other"]
# Order matters: the first rule with a matching keyword wins.
MUSCLE_RULES: List[Tuple[str, Sequence[str]]] = [
    ("shoulders", ("reverse_flye", "reverse_fly", "rear_delt", "face_pull", "lateral_raise", "overhead_press",
                   "overhead_barbell_press", "shoulder_press", "military", "arnold")),
    ("legs", ("leg_extension", "leg_curl")),
    ("arms", ("triceps_extension", "pressdown", "curl")),
    ("chest", ("bench_press", "chest_press", "push_up", "dip", "fly", "flye", "crossover")),
    ("back", ("pull_up", "chin_up", "row", "pulldown", "back_extension", "shrug")),
    ("legs", ("squat", "lunge", "deadlift", "romanian", "rdl", "bulgarian", "leg_press", "calf", "hip_thrust",
              "step_up")),
    ("core", ("plank", "crunch", "ab_wheel", "leg_raise", "knee_raise", "sit_up", "l_sit")),
]


def _iso(d: Optional[date]) -> Optional[str]:
    return d.isoformat() if d else None


def week_starts(today: date, weeks: int = WEEKS) -> List[date]:
    this_week = week_start(today)
    return [this_week - timedelta(days=7 * i) for i in range(weeks - 1, -1, -1)]


def is_session_type(t: Optional[str]) -> bool:
    return (t or "").lower() not in NON_SESSION_TYPES


# ---- 2. weekly hard sets per muscle ----------------------------------------------------------

def muscle_group(exercise: Optional[str]) -> str:
    key = (exercise or "").lower().replace(" ", "_").replace("-", "_")
    for group, words in MUSCLE_RULES:
        if any(w in key for w in words):
            return group
    return "other"


def weekly_sets_block(rows: Iterable[Dict[str, Any]], today: date, weeks: int = WEEKS) -> Dict[str, Any]:
    """rows: {exercise, date, reps, is_warmup} -> hard working sets (reps > 0, no warm-up) per group per week."""
    starts = week_starts(today, weeks)
    table = {ws: {g: 0 for g in MUSCLE_GROUPS} for ws in starts}
    for r in rows:
        if r.get("is_warmup") or not (r.get("reps") or 0) > 0 or not r.get("date"):
            continue
        ws = week_start(r["date"])
        if ws in table:
            table[ws][muscle_group(r.get("exercise"))] += 1
    return {"groups": MUSCLE_GROUPS, "target_range": TARGET_RANGE,
            "weeks": [{"week_start": ws.isoformat(), "total": sum(table[ws].values()), "sets": table[ws]}
                      for ws in starts]}


# ---- 3. adherence ----------------------------------------------------------------------------

def adherence_block(committed: Iterable[date], done_dates: Iterable[date], session_dates: Iterable[date],
                    today: date, weeks: int = WEEKS) -> Dict[str, Any]:
    """committed: one date per training occurrence; done_dates: dates with a real workout;
    session_dates: one date per non-walking activity."""
    done_set = set(done_dates)
    starts = week_starts(today, weeks)
    c: Dict[date, int] = {ws: 0 for ws in starts}
    d: Dict[date, int] = {ws: 0 for ws in starts}
    s: Dict[date, int] = {ws: 0 for ws in starts}
    for day in committed:
        ws = week_start(day)
        if ws in c:
            c[ws] += 1
            if day in done_set:
                d[ws] += 1
    for day in session_dates:
        ws = week_start(day)
        if ws in s:
            s[ws] += 1
    this_week = week_start(today)
    streak = 0
    ws = this_week - timedelta(days=7)
    while ws in c and c[ws] > 0 and d[ws] >= c[ws]:
        streak += 1
        ws -= timedelta(days=7)
    return {"weeks": [{"week_start": w.isoformat(), "committed": c[w], "done": d[w], "sessions": s[w],
                       "current": w == this_week} for w in starts],
            "streak_weeks": streak}


# ---- 4. load ---------------------------------------------------------------------------------

def debrief_minutes(breakdown: Any, duration_sec: Optional[float]) -> Optional[float]:
    if isinstance(breakdown, str):
        try:
            breakdown = json.loads(breakdown)
        except ValueError:
            breakdown = None
    if isinstance(breakdown, dict):
        m = breakdown.get("duration_min")
        if isinstance(m, (int, float)) and m > 0:
            return float(m)
    if duration_sec and duration_sec > 0:
        return float(duration_sec) / 60.0
    return None


def load_block(acts: Iterable[Dict[str, Any]], debriefs: Iterable[Dict[str, Any]], today: date,
               weeks: int = WEEKS) -> Dict[str, Any]:
    """acts: {date, activity_type, duration_sec}; debriefs: {date, rpe, minutes} (answered only)."""
    starts = week_starts(today, weeks)
    minutes = {ws: 0.0 for ws in starts}
    srpe = {ws: 0.0 for ws in starts}
    for a in acts:
        if a.get("date") and is_session_type(a.get("activity_type")) and week_start(a["date"]) in minutes:
            minutes[week_start(a["date"])] += float(a.get("duration_sec") or 0) / 60.0
    for dbf in debriefs:
        if not dbf.get("date") or not dbf.get("rpe") or not dbf.get("minutes"):
            continue
        ws = week_start(dbf["date"])
        if ws in srpe:
            srpe[ws] += float(dbf["minutes"]) * float(dbf["rpe"])
    rows = []
    prev: Optional[float] = None
    for ws in starts:
        change = None
        if prev is not None and prev > 0:
            change = (srpe[ws] - prev) / prev * 100.0
        rows.append({"week_start": ws.isoformat(), "minutes": _r(minutes[ws], 1), "srpe": _r(srpe[ws], 1),
                     "change_pct": _r(change, 1), "jump": change is not None and change > JUMP_PCT,
                     "current": ws == week_start(today)})
        prev = srpe[ws]
    return {"jump_threshold_pct": JUMP_PCT, "weeks": rows}


# ---- 5/6. running and swimming ---------------------------------------------------------------

def _type_has(a: Dict[str, Any], word: str) -> bool:
    return word in (a.get("activity_type") or "").lower()


def run_rows(acts: Iterable[Dict[str, Any]], today: date, days: int = ENDURANCE_DAYS) -> List[Dict[str, Any]]:
    out = []
    for a in sorted(acts, key=lambda x: x.get("date") or date.min):
        if not a.get("date") or not _type_has(a, "running") or (today - a["date"]).days >= days:
            continue
        dist, dur = a.get("distance_m"), a.get("duration_sec")
        if not dist or not dur or dist <= 0 or dur <= 0:
            continue
        hr = a.get("average_hr")
        speed = dist / (dur / 60.0)
        out.append({"date": a["date"].isoformat(), "distance_km": _r(dist / 1000.0),
                    "pace_s_per_km": _r(dur / (dist / 1000.0), 1),
                    "avg_hr": _r(hr, 0) if hr else None,
                    "efficiency": _r(speed / hr, 3) if hr and hr > 0 else None})
    return out


def trend_per_30d(points: Sequence[Tuple[date, float]], min_points: int = 4) -> Optional[float]:
    """Least-squares slope of value over time, in value units per 30 days (None if too few/flat in time)."""
    if len(points) < min_points:
        return None
    x0 = min(d for d, _ in points)
    xs = [(d - x0).days for d, _ in points]
    ys = [float(v) for _, v in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx * 30


def running_block(acts: Iterable[Dict[str, Any]], today: date) -> Dict[str, Any]:
    runs = run_rows(acts, today)
    pts = [(date.fromisoformat(r["date"]), r["efficiency"]) for r in runs if r["efficiency"] is not None]
    return {"runs": runs, "efficiency_trend_per_30d": _r(trend_per_30d(pts), 4)}


def swim_rows(acts: Iterable[Dict[str, Any]], today: date, days: int = ENDURANCE_DAYS) -> List[Dict[str, Any]]:
    out = []
    for a in sorted(acts, key=lambda x: x.get("date") or date.min):
        if not a.get("date") or not _type_has(a, "swimming") or (today - a["date"]).days >= days:
            continue
        dist, dur = a.get("distance_m"), a.get("duration_sec")
        if not dist or not dur or dist <= 0 or dur <= 0:
            continue
        out.append({"date": a["date"].isoformat(), "distance_m": _r(dist, 0),
                    "pace_s_per_100m": _r(dur / (dist / 100.0), 1)})
    return out


# ---- 7. recovery -----------------------------------------------------------------------------

def _window_mean(by_day: Dict[date, float], end: date, n: int) -> Optional[float]:
    vals = [v for k, v in by_day.items() if 0 <= (end - k).days < n]
    return sum(vals) / len(vals) if vals else None


def rhr_block(points: Iterable[Tuple[date, float]], today: date, days: int = 60) -> Dict[str, Any]:
    by_day = {d: float(v) for d, v in points if v is not None}
    series = []
    for d in sorted(by_day):
        if (today - d).days >= days or d > today:
            continue
        series.append({"date": d.isoformat(), "resting_hr": _r(by_day[d], 1),
                       "avg7": _r(_window_mean(by_day, d, 7), 1),
                       "baseline28": _r(_window_mean(by_day, d, 28), 1)})
    avg7 = _window_mean(by_day, today, 7)
    base = _window_mean(by_day, today, 28)
    delta = avg7 - base if avg7 is not None and base is not None else None
    return {"series": series, "avg7": _r(avg7, 1), "baseline28": _r(base, 1), "delta": _r(delta, 1),
            "flag": delta is not None and delta >= RHR_FLAG_BPM - 1e-9, "flag_bpm": RHR_FLAG_BPM}


# ---- 8. body ---------------------------------------------------------------------------------

def waist_block(ci: Dict[date, float], meas: Dict[date, float]) -> Dict[str, Any]:
    merged = dict(ci)
    merged.update(meas)  # tape measurement wins on the same day
    w = sorted(merged.items())
    return {"series": [{"date": d.isoformat(), "waist_cm": _r(v, 1)} for d, v in w],
            "latest_cm": _r(w[-1][1], 1) if w else None,
            "change_cm": _r(w[-1][1] - w[0][1], 1) if len(w) > 1 else None}


def protein_block(by_day: Dict[date, float], target: Optional[float], today: date,
                  days: int = PROTEIN_DAYS) -> Dict[str, Any]:
    window = {d: v for d, v in by_day.items() if 0 <= (today - d).days < days and v and v > 0}
    return {"window_days": days, "target_g": _r(target, 0), "days_logged": len(window),
            "days_at_target": sum(1 for v in window.values() if v >= target) if target else None}


# ---- 9. fitness tests ------------------------------------------------------------------------

def lower_is_better(key: str) -> bool:
    return key.startswith("run_") or key.startswith("swim_")


def _est_1rm(value: float, reps: Optional[int], unit: Optional[str]) -> Optional[float]:
    if unit != "kg" or not reps or reps < 1 or reps > 12:
        return None
    return value if reps == 1 else value * (1 + reps / 30.0)


def tests_block(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """rows: {date, test_key, value, unit, reps, id?} -> per key first and latest result and the change."""
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_key.setdefault(r["test_key"], []).append(r)

    def unit_of(key: str, r: Dict[str, Any]) -> Optional[str]:
        return r.get("unit") or (_TEST_BY_KEY.get(key) or {}).get("unit")

    def point(key: str, r: Dict[str, Any]) -> Dict[str, Any]:
        return {"date": _iso(r["date"]), "value": _r(r["value"]), "reps": r.get("reps"),
                "est_1rm_kg": _r(_est_1rm(float(r["value"]), r.get("reps"), unit_of(key, r)), 1)}

    out = []
    for key in sorted(by_key):
        items = sorted(by_key[key], key=lambda r: (r["date"], r.get("id") or 0))
        first, latest = items[0], items[-1]
        lower = lower_is_better(key)
        change = None if len(items) < 2 else float(latest["value"]) - float(first["value"])
        improved = None
        if change not in (None, 0):
            improved = change < 0 if lower else change > 0
        out.append({"key": key, "unit": unit_of(key, latest), "better": "lower" if lower else "higher",
                    "count": len(items), "first": point(key, first), "latest": point(key, latest),
                    "change": _r(change), "improved": improved})
    return out


# ---- route -----------------------------------------------------------------------------------

def _safe_rows(cur, sql: str, params: Tuple = ()) -> List[Dict[str, Any]]:
    """A missing table (fresh DB) reads as no rows instead of a 500."""
    cur.execute("SAVEPOINT perf_q")
    try:
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.execute("RELEASE SAVEPOINT perf_q")
        return rows
    except Exception:
        cur.execute("ROLLBACK TO SAVEPOINT perf_q")
        return []


def sets_view_name(cur) -> str:
    for name in (SETS_VIEW, SETS_VIEW_FALLBACK):
        rows = _safe_rows(cur, "SELECT to_regclass(format('%%I.%%I', current_schema(), %s)) AS r", (name,))
        if rows and rows[0]["r"]:
            return name
    return SETS_VIEW_FALLBACK


def _as_date(v: Any) -> Optional[date]:
    return v.date() if isinstance(v, datetime) else v


@router.get("/performance")
def performance():
    today = today_local()
    first_week = week_starts(today)[0]
    last_day = week_start(today) + timedelta(days=6)
    tz = av.schedule_tz()
    with db.cursor() as cur:
        view = sets_view_name(cur)
        sets = _safe_rows(cur, f"""SELECT s.exercise, a.date, s.weight_kg, s.reps, s.est_1rm_kg, s.is_warmup
                                   FROM {view} s JOIN activities a USING (activity_id)
                                   WHERE NOT COALESCE(s.is_warmup, FALSE) AND a.date >= %s""",
                          (today - timedelta(days=365),))
        acts = _safe_rows(cur, "SELECT activity_id, date, activity_type, duration_sec, distance_m, average_hr "
                               "FROM activities WHERE date >= %s",
                          (min(first_week, today - timedelta(days=ENDURANCE_DAYS)),))
        sched = _safe_rows(cur, "SELECT * FROM schedule_events WHERE start_at < %s "
                                "AND (end_at > %s OR repeat_weekly_until >= %s) ORDER BY start_at, id",
                           (datetime.combine(last_day + timedelta(days=1), time(0, 0), tzinfo=tz),
                            datetime.combine(first_week, time(0, 0), tzinfo=tz), first_week))
        done_w = _safe_rows(cur, "SELECT date FROM workouts WHERE status = 'done' AND date >= %s", (first_week,))
        debriefs = _safe_rows(cur, """SELECT COALESCE(d.activity_date, a.date) AS date, d.rpe, d.breakdown,
                                             a.duration_sec
                                      FROM workout_debriefs d LEFT JOIN activities a USING (activity_id)
                                      WHERE d.status = 'answered' AND d.rpe IS NOT NULL
                                        AND COALESCE(d.activity_date, a.date) >= %s""", (first_week,))
        last_debriefs = _safe_rows(cur, """SELECT COALESCE(d.activity_date, a.date) AS date, d.feeling, d.rpe,
                                                  d.enjoyment, d.id
                                           FROM workout_debriefs d LEFT JOIN activities a USING (activity_id)
                                           WHERE d.status = 'answered'
                                           ORDER BY COALESCE(d.activity_date, a.date) DESC NULLS LAST, d.id DESC
                                           LIMIT 10""")
        rhr = _safe_rows(cur, "SELECT date, resting_hr FROM daily_metrics WHERE resting_hr IS NOT NULL "
                              "AND date >= %s", (today - timedelta(days=60 + 28),))
        sleep = _safe_rows(cur, "SELECT date, sleep_hours, sleep_quality FROM daily_checkin WHERE date > %s "
                                "AND (sleep_hours IS NOT NULL OR sleep_quality IS NOT NULL) ORDER BY date",
                           (today - timedelta(days=14),))
        prof = (_safe_rows(cur, "SELECT start_date, start_weight_kg, goal_date, goal_weight_kg, protein_target_g "
                                "FROM user_profile WHERE id = 1") or [{}])[0]
        since_w = today - timedelta(days=120)
        if prof.get("start_date") and prof["start_date"] < since_w:
            since_w = prof["start_date"]
        weights = _safe_rows(cur, "SELECT date, weight_kg FROM daily_metrics WHERE weight_kg IS NOT NULL "
                                  "AND date >= %s ORDER BY date", (since_w,))
        meas = _safe_rows(cur, "SELECT date, waist_navel_cm AS waist FROM body_measurements "
                               "WHERE waist_navel_cm IS NOT NULL AND date >= %s", (since_w,))
        ci = _safe_rows(cur, "SELECT date, waist_cm AS waist FROM daily_checkin "
                             "WHERE waist_cm IS NOT NULL AND date >= %s", (since_w,))
        protein = _safe_rows(cur, """SELECT m.eaten_at::date AS d, COALESCE(SUM(i.protein_g), 0) AS protein_g
                                     FROM meals m JOIN meal_items i ON i.meal_id = m.id
                                     WHERE m.eaten_at::date > %s GROUP BY 1""",
                             (today - timedelta(days=PROTEIN_DAYS),))
        tests = _safe_rows(cur, "SELECT id, date, test_key, value, unit, reps FROM fitness_tests "
                                "ORDER BY date, id")

    session_acts = [a for a in acts if a["date"] and is_session_type(a["activity_type"])]
    session_dates = [a["date"] for a in session_acts]
    done_dates = set(session_dates) | {_as_date(r["date"]) for r in done_w if r["date"]}
    committed = [o["start"].date() for o in own.expand(sched, first_week, last_day, tz)
                 if o["kind"] == "training"]
    return {
        "today": today.isoformat(),
        "lifts": lift_block(sets),
        "weekly_sets": weekly_sets_block(sets, today),
        "adherence": adherence_block(committed, done_dates, session_dates, today),
        "load": load_block(acts, [{"date": r["date"], "rpe": r["rpe"],
                                   "minutes": debrief_minutes(r["breakdown"], r["duration_sec"])}
                                  for r in debriefs], today),
        "running": running_block(acts, today),
        "swimming": {"swims": swim_rows(acts, today)},
        "recovery": {
            "resting_hr": rhr_block([(r["date"], r["resting_hr"]) for r in rhr], today),
            "checkin": [{"date": r["date"].isoformat(), "sleep_hours": _r(r["sleep_hours"], 1),
                         "sleep_quality": r["sleep_quality"]} for r in sleep],
            "debriefs": [{"date": _iso(r["date"]), "feeling": r["feeling"], "rpe": r["rpe"],
                          "enjoyment": r["enjoyment"]} for r in reversed(last_debriefs)],
        },
        "body": {
            "weight": weight_block([(r["date"], float(r["weight_kg"])) for r in weights], prof, today),
            "waist": waist_block({r["date"]: float(r["waist"]) for r in ci},
                                 {r["date"]: float(r["waist"]) for r in meas}),
            "protein": protein_block({r["d"]: float(r["protein_g"]) for r in protein},
                                     prof.get("protein_target_g"), today),
        },
        "tests": tests_block(tests),
    }
