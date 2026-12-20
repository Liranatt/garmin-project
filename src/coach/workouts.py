"""Workouts the owner runs from the site: plan one on a day (usually from a "training" calendar entry), tick each
item during the workout with weight / reps / time, and let the logged sets be the source of truth.

Templates are the test sessions for now (``routes.onboarding.TEST_SESSIONS`` and ``TEST_CATALOGUE``): back, legs,
chest, arms, running, swimming, mobility. Each catalogue test is an item; its extras (e.g. bodyweight max dips)
are items too. When an item of a test is ticked, the best attempt is written to ``fitness_tests`` (one row per
workout and test, replaced on every change), so test results and retests stay in one place.

After the workout the Garmin activity of that day is matched to it (``link_activities``, run by the debrief scan):
from then on ``strength_sets_truth`` uses the owner's sets for that activity, and Garmin supplies HR and duration.
A strength workout with nothing logged on the site gets the watch's sets under the plan's exercises
(``watch_fill``); the owner corrects them on the site.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Dict, List, Optional

from ..routes.onboarding import TEST_CATALOGUE, TEST_SESSIONS, epley_1rm
from .routines import SKI_KEYS, routine_templates
from .training import training_keys, training_templates

STRENGTH_SESSIONS = ("back", "legs", "chest", "arms")
# Garmin activity types a session's watch recording can have (LIKE patterns, lower case)
ACTIVITY_LIKE = {"running": ["%run%"], "swimming": ["%swim%"], "swim_easy": ["%swim%"],
                 "pilates": ["%pilates%", "%yoga%"],
                 **{k: ["%hiit%", "%cardio%"] for k in SKI_KEYS}}


def templates() -> Dict[str, Dict[str, Any]]:
    """session key -> {key, label, minutes, equipment, warmup, items:[{key, label, unit, how, exercise, better,
    optional, test_key, parent, video}]}: the first test sessions in catalogue order (extras right after their
    test), then the owner's weekly gym sessions (``kind`` "training", from the private plan file, see
    ``coach.training``), then the repeatable routines (morning ski A-E, which also carry ``timer`` and ``watch``)."""
    out = {s["key"]: {**s, "kind": "test", "items": []} for s in TEST_SESSIONS}
    for c in TEST_CATALOGUE:
        sess = out.get(c["group"])
        if sess is None:
            continue
        sess["items"].append({"key": c["key"], "label": c["label"], "unit": c["unit"], "how": c.get("how") or "",
                              "exercise": c.get("exercise"), "better": c.get("better", "higher"),
                              "optional": c["optional"], "test_key": c["key"], "parent": None,
                              "video": c.get("video")})
        for e in c["extras"]:
            sess["items"].append({"key": e["key"], "label": e["label"], "unit": e["unit"], "how": "",
                                  "exercise": e.get("exercise"), "better": "higher", "optional": True,
                                  "test_key": e["key"], "parent": c["key"], "video": e.get("video")})
    out.update(training_templates())
    out.update(routine_templates())
    return out


# Calendar events from Google (or the study feed) whose title names a session count as a training commitment, so
# the owner can plan in Google Calendar: "ריצה" -> running, "אימון גב" -> back. A generic gym title fits any strength
# session. Hebrew words may carry up to two attached prefix letters (ו, ה, ל, ב); not מ/ש, so "מחזה" (a play) is
# not chest. "סקי" fits the three morning ski routines.
_TITLE_WORDS = [
    ("running", ["ריצה", "ריצת", "לרוץ", "run", "running", "jog", "jogging"]),
    # a swim in the calendar is usually an easy one; the 400 m test is offered next to it
    ("swim_easy", ["שחייה", "שחיה", "שחיית", "לשחות", "בריכה", "swim", "swimming"]),
    ("swimming", ["שחייה", "שחיה", "שחיית", "לשחות", "בריכה", "swim", "swimming"]),
    ("back", ["גב", "back day"]),
    ("legs", ["רגליים", "רגלים", "legs", "leg day"]),
    ("chest", ["חזה", "chest"]),
    ("arms", ["ידיים", "ידים", "כתפיים", "כתפים", "arms", "arm day", "shoulders"]),
    ("mobility", ["גמישות", "mobility", "flexibility"]),
    ("pilates", ["פילאטיס", "רפורמר", "pilates", "reformer"]),
]
# "סקי" alone is not a workout ("חנות סקי" is a shop): only these phrases plan the morning ski routines
_SKI_PHRASES = ["אימון סקי", "סקי בוקר", "ski workout", "ski training"]
_GYM_WORDS = ["אימון", "מכון", "חדר כושר", "gym", "workout"]


def _has_word(title: str, word: str) -> bool:
    pre = "[והלב]{0,2}" if re.match(r"[֐-׿]", word) else ""
    return re.search(rf"(?:^|[^֐-׿a-z0-9]){pre}{re.escape(word)}(?=$|[^֐-׿a-z0-9])", title) is not None


def sessions_for_title(title: Optional[str]) -> List[str]:
    """Session keys a calendar title commits to: the named ones, else every strength session for a generic gym title,
    else none (not a training)."""
    t = (title or "").strip().lower()
    if not t:
        return []
    named = [key for key, words in _TITLE_WORDS if any(_has_word(t, w) for w in words)]
    if any(_has_word(t, w) for w in _SKI_PHRASES):
        named += list(SKI_KEYS)
    if named:
        return named
    return list(training_keys()) + list(STRENGTH_SESSIONS) if any(_has_word(t, w) for w in _GYM_WORDS) else []


EXTRA_PREFIX = "x:"  # an exercise the owner added to the workout: "x:<exercise key>", weight + reps


def item_spec(session_key: str, item_key: str) -> Optional[Dict[str, Any]]:
    """A template item, or an extra exercise ``x:<exercise_key>``. Once the owner logs a workout, its whole set list
    (which exercise, sets, reps, weight) is theirs: Garmin's labels for that activity are ignored, so anything done
    but not in the template is added as an extra exercise."""
    t = templates().get(session_key)
    if not t:
        return None
    if item_key.startswith(EXTRA_PREFIX):
        ex = item_key[len(EXTRA_PREFIX):]
        if not re.fullmatch(r"[a-z0-9_]{2,60}", ex):
            return None
        return {"key": item_key, "label": ex, "unit": "kg", "how": "", "exercise": ex, "better": "higher",
                "optional": True, "test_key": None, "parent": None, "extra": True}
    return next((i for i in t["items"] if i["key"] == item_key), None)


def normalize_set(spec: Dict[str, Any], weight_kg: Optional[float], reps: Optional[int],
                  value: Optional[float]) -> Dict[str, Any]:
    """Store each unit the same way: kg items keep weight + reps; rep items keep the count in ``reps``; time,
    distance and HR items keep ``value``."""
    unit = spec["unit"]
    if unit == "kg":
        w = weight_kg if weight_kg is not None else value
        return {"weight_kg": w, "reps": reps, "value": w}
    if unit == "reps":
        n = reps if reps is not None else (int(value) if value is not None else None)
        return {"weight_kg": weight_kg, "reps": n, "value": float(n) if n is not None else None}
    return {"weight_kg": None, "reps": None, "value": value}


def best_attempt(spec: Dict[str, Any], sets: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The attempt that counts for the test: kg = highest estimated 1RM (then heaviest weight); everything else =
    best value (lowest for time trials)."""
    done = [s for s in sets if s.get("done")]
    if spec["unit"] == "kg":
        cand = [s for s in done if s.get("weight_kg") is not None]
        if not cand:
            return None
        return max(cand, key=lambda s: (epley_1rm(s["weight_kg"], s.get("reps"), "kg") or 0, s["weight_kg"]))
    cand = [s for s in done if s.get("value") is not None]
    if not cand:
        return None
    if spec.get("better") == "lower":
        return min(cand, key=lambda s: s["value"])
    return max(cand, key=lambda s: s["value"])


def _set_json(r: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": r["id"], "item_key": r["item_key"], "set_index": r["set_index"], "unit": r["unit"],
            "weight_kg": r["weight_kg"], "reps": r["reps"], "value": r["value"], "done": r["done"],
            "note": r["note"], "source": r.get("source"), "exercise": r.get("exercise"),
            "logged_at": r["logged_at"].isoformat() if r.get("logged_at") else None}


def session_minutes(session_key: str) -> int:
    """How long a planned session blocks the calendar: the template's minutes, else an hour."""
    t = templates().get(session_key) or {}
    try:
        return max(5, int(t.get("minutes") or 60))
    except (TypeError, ValueError):
        return 60


def workout_json(cur, w: Dict[str, Any]) -> Dict[str, Any]:
    cur.execute("SELECT * FROM workout_sets WHERE workout_id = %s ORDER BY item_key, set_index", (w["id"],))
    sets = [_set_json(r) for r in cur.fetchall()]
    t = templates().get(w["session_key"])
    items = t["items"] if t else []
    done_items = {s["item_key"] for s in sets if s["done"]}
    required = [i["key"] for i in items if not i["optional"]]
    st = w.get("start_time")
    end = None
    if st is not None:
        e = _dt.datetime.combine(w["date"], st) + _dt.timedelta(minutes=session_minutes(w["session_key"]))
        end = e.strftime("%H:%M")
    return {"id": w["id"], "date": w["date"].isoformat(), "session_key": w["session_key"],
            "label": t["label"] if t else w["session_key"], "status": w["status"], "notes": w["notes"],
            "start_time": st.strftime("%H:%M") if st is not None else None, "end_time": end,
            "calendar_uid": w.get("calendar_uid"),
            "schedule_event_id": w["schedule_event_id"], "activity_id": w["activity_id"],
            "completed_at": w["completed_at"].isoformat() if w.get("completed_at") else None,
            "sets": sets,
            "progress": {"done": sum(1 for k in required if k in done_items), "required": len(required)}}


def sync_test_result(cur, workout: Dict[str, Any], spec: Dict[str, Any]) -> None:
    """Replace this workout's fitness_tests row for the item with its best done attempt (or remove it)."""
    if not spec.get("test_key"):
        return  # an extra exercise is training, not a test
    cur.execute("DELETE FROM fitness_tests WHERE workout_id = %s AND test_key = %s", (workout["id"], spec["key"]))
    cur.execute("SELECT * FROM workout_sets WHERE workout_id = %s AND item_key = %s", (workout["id"], spec["key"]))
    best = best_attempt(spec, list(cur.fetchall()))
    if not best:
        return
    value = best["weight_kg"] if spec["unit"] == "kg" else best["value"]
    reps = best["reps"] if spec["unit"] == "kg" else None
    note = best.get("note")
    if spec["unit"] == "reps" and best.get("weight_kg"):
        # a max-reps test done with a chosen weight: keep the weight with the result, the retest must match it
        note = "; ".join(x for x in (f"{best['weight_kg']:g} ק\"ג", note) if x)
    cur.execute("INSERT INTO fitness_tests (date, test_key, value, unit, reps, notes, workout_id) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (workout["date"], spec["key"], value, spec["unit"], reps, note, workout["id"]))


def link_activities(cur) -> int:
    """Match planned/done workouts without an activity to that day's Garmin activity of the right kind (strength
    and training sessions -> strength_training; running/swimming by type). With several, the one closest in time to the
    calendar entry wins, else the longest. Returns how many were linked."""
    cur.execute("SELECT w.*, e.start_at AS planned_at FROM workouts w "
                "LEFT JOIN schedule_events e ON e.id = w.schedule_event_id "
                "WHERE w.activity_id IS NULL AND w.status <> 'skipped'")
    linked = 0
    for w in list(cur.fetchall()):
        if w["session_key"] in STRENGTH_SESSIONS or w["session_key"].startswith("train_"):
            like = ["%strength%"]
        elif w["session_key"] in ACTIVITY_LIKE:
            like = ACTIVITY_LIKE[w["session_key"]]
        else:
            continue
        cur.execute("SELECT activity_id, start_time_local, duration_sec FROM activities "
                    "WHERE date = %s AND LOWER(COALESCE(activity_type, '')) LIKE ANY(%s) "
                    "AND activity_id NOT IN (SELECT activity_id FROM workouts WHERE activity_id IS NOT NULL)",
                    (w["date"], like))
        acts = list(cur.fetchall())
        if not acts:
            continue
        planned = w.get("planned_at")
        if planned is not None and any(a["start_time_local"] for a in acts):
            from ..schedule.availability import schedule_tz

            # a weekly entry keeps its wall-clock time: that time on this workout's date, Israel local
            t = (planned.astimezone(schedule_tz()) if planned.tzinfo else planned).time()
            local = _dt.datetime.combine(w["date"], t)
            act = min(acts, key=lambda a: abs((a["start_time_local"] or local) - local))
        else:
            act = max(acts, key=lambda a: a["duration_sec"] or 0)
        cur.execute("UPDATE workouts SET activity_id = %s, updated_at = NOW(), "
                    "status = CASE WHEN status = 'planned' AND EXISTS (SELECT 1 FROM workout_sets s "
                    "WHERE s.workout_id = workouts.id AND s.done) THEN 'done' ELSE status END, "
                    "completed_at = COALESCE(completed_at, CASE WHEN EXISTS (SELECT 1 FROM workout_sets s "
                    "WHERE s.workout_id = workouts.id AND s.done) THEN NOW() END) WHERE id = %s",
                    (act["activity_id"], w["id"]))
        linked += 1
    # The watch recording is the record of a run, swim, pilates class or ski routine: once linked, the session is
    # done even if nothing was ticked on the site (e.g. a run that was not the planned test). Strength sessions keep
    # waiting for the owner's logged sets, which decide what was done.
    cardio = [k for k in ACTIVITY_LIKE if k not in STRENGTH_SESSIONS]
    cur.execute("UPDATE workouts SET status = 'done', completed_at = COALESCE(completed_at, NOW()), "
                "updated_at = NOW() WHERE status = 'planned' AND activity_id IS NOT NULL AND session_key = ANY(%s)",
                (cardio,))
    return linked + ski_from_watch(cur)


SKI_WATCH_LIKE = ["%hiit%"]  # what the ski routines tell the owner to record on the watch
SKI_LOOKBACK_DAYS = 7


def next_ski(cur, day: _dt.date) -> str:
    """The ski routine next in line on a day: the one after the last one done before it (A again after E)."""
    cur.execute("SELECT session_key FROM workouts WHERE session_key = ANY(%s) AND status = 'done' AND date < %s "
                "ORDER BY date DESC, id DESC LIMIT 1", (list(SKI_KEYS), day))
    r = cur.fetchone()
    return SKI_KEYS[(SKI_KEYS.index(r["session_key"]) + 1) % len(SKI_KEYS)] if r else SKI_KEYS[0]


def ski_from_watch(cur) -> int:
    """A HIIT the watch recorded on a day with no ski routine on the site (nothing was ticked): that day's routine,
    the one next in line, is done and linked to it. Only from the first ski routine on the site (or
    DEBRIEF_START_DATE) and for the last week, so older HIIT sessions stay as they were."""
    from .debriefs import start_date

    cur.execute("SELECT MIN(date) AS d FROM workouts WHERE session_key = ANY(%s)", (list(SKI_KEYS),))
    first = cur.fetchone()["d"] or start_date()
    if first is None:
        return 0
    since = max(first, today() - _dt.timedelta(days=SKI_LOOKBACK_DAYS))
    cur.execute("SELECT activity_id, date FROM activities WHERE date >= %s "
                "AND LOWER(COALESCE(activity_type, '')) LIKE ANY(%s) "
                "AND activity_id NOT IN (SELECT activity_id FROM workouts WHERE activity_id IS NOT NULL) "
                "ORDER BY date, start_time_local", (since, SKI_WATCH_LIKE))
    made = 0
    for a in list(cur.fetchall()):
        cur.execute("SELECT 1 FROM workouts WHERE date = %s AND session_key = ANY(%s)", (a["date"], list(SKI_KEYS)))
        if cur.fetchone():
            continue  # one routine a day; a second HIIT that day is something else
        cur.execute("INSERT INTO workouts (date, session_key, activity_id, status, completed_at) "
                    "VALUES (%s, %s, %s, 'done', NOW()) ON CONFLICT (date, session_key) DO NOTHING",
                    (a["date"], next_ski(cur, a["date"]), a["activity_id"]))
        made += cur.rowcount
    return made


def today(tz=None) -> _dt.date:
    from ..routes.onboarding import today_local

    return today_local()
