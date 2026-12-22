"""Workouts run from the site: plan a session on a day (usually from a "training" calendar entry), tick its items
during the workout with weight / reps / time, finish it. The owner's sets are the source of truth for reps and
weight (``strength_sets_truth``); Garmin supplies HR and duration once its activity is matched.
"""
from __future__ import annotations

import datetime as _dt
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from psycopg2 import errors as pg_errors
from pydantic import BaseModel, Field

from ..coach import workouts as wk
from ..nutrition import db

router = APIRouter(prefix="/api/v1", tags=["workouts"])

STATUSES = ("planned", "done", "skipped")


def _parse_date(raw: Optional[str], default: date) -> date:
    if not raw:
        return default
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        raise HTTPException(400, "date must be YYYY-MM-DD")


def _get(cur, workout_id: int, lock: bool = False) -> Dict[str, Any]:
    cur.execute("SELECT * FROM workouts WHERE id = %s" + (" FOR UPDATE" if lock else ""), (workout_id,))
    w = cur.fetchone()
    if not w:
        raise HTTPException(404, "workout not found")
    return w


def _recompute_debrief(cur, w: Dict[str, Any]) -> None:
    """The owner changed the truth for a matched activity: match the sets to the watch again and rebuild its debrief
    breakdown (the coach note is rewritten by the next coach job)."""
    if not w.get("activity_id"):
        return
    from ..coach.watch_link import link_workout

    link_workout(cur, w["id"])
    cur.execute("SELECT to_regclass(format('%I.%I', current_schema(), 'workout_debriefs')) IS NOT NULL AS ok")
    if not cur.fetchone()["ok"]:
        return
    from ..coach.debriefs import recompute

    recompute(cur, w["activity_id"])


class WorkoutIn(BaseModel):
    date: date
    session_key: str
    schedule_event_id: Optional[int] = None
    start_time: Optional[_dt.time] = None  # local wall-clock time; with it the workout blocks the calendar
    calendar_uid: Optional[str] = Field(default=None, max_length=300)  # the Google event it was planned from
    notes: Optional[str] = Field(default=None, max_length=2000)


class WorkoutUpdate(BaseModel):
    date: Optional[_dt.date] = None
    session_key: Optional[str] = None
    schedule_event_id: Optional[int] = None
    start_time: Optional[_dt.time] = None
    calendar_uid: Optional[str] = Field(default=None, max_length=300)
    status: Optional[str] = None
    notes: Optional[str] = Field(default=None, max_length=2000)


class SetIn(BaseModel):
    weight_kg: Optional[float] = Field(default=None, ge=0, le=1000)
    reps: Optional[int] = Field(default=None, ge=0, le=1000)
    value: Optional[float] = Field(default=None, ge=-1000, le=1_000_000)
    done: Optional[bool] = None
    note: Optional[str] = Field(default=None, max_length=1000)


@router.get("/workouts/templates")
def get_templates():
    return {"sessions": list(wk.templates().values())}


@router.get("/workouts/training-plan")
def get_training_plan():
    """The owner's weekly gym sessions as stored (see ``coach.training``); empty when there is no plan."""
    from ..coach import training

    return training.load_plan() or {"week_start": None, "note": "", "sessions": []}


@router.put("/workouts/training-plan")
def put_training_plan(plan: Dict[str, Any]):
    """Replace the weekly gym sessions (the coach does this each week). Workouts already planned keep their session
    key; sets already logged stay under their item key."""
    from ..coach import training

    try:
        return training.save_plan(plan)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.get("/workouts/test-plans")
def get_exercise_plans():
    """The exact plan of every first test session and test item, with attempt weights from the owner's history."""
    from ..coach import exercise_plans

    with db.cursor() as cur:
        return exercise_plans.build(cur)


@router.get("/workouts")
def list_workouts(start: Optional[str] = None, end: Optional[str] = None, with_latest: bool = False):
    """Workouts between two dates. ``with_latest`` adds, for every session, the last time it was done before
    ``start``, so a session done long ago still reads as done and not as never planned."""
    today = wk.today()
    first = _parse_date(start, today - timedelta(days=14))
    last = _parse_date(end, today + timedelta(days=30))
    with db.cursor() as cur:
        rows: List[Dict[str, Any]] = []
        if with_latest:
            cur.execute("SELECT * FROM (SELECT DISTINCT ON (session_key) * FROM workouts WHERE status = 'done' "
                        "AND date < %s ORDER BY session_key, date DESC, id DESC) l ORDER BY date, id", (first,))
            rows = list(cur.fetchall())
        cur.execute("SELECT * FROM workouts WHERE date BETWEEN %s AND %s ORDER BY date, id", (first, last))
        rows += list(cur.fetchall())
        return {"items": [wk.workout_json(cur, w) for w in rows]}


@router.get("/workouts/day")
def day_workouts(date: Optional[str] = None):
    d = _parse_date(date, wk.today())
    with db.cursor() as cur:
        cur.execute("SELECT * FROM workouts WHERE date = %s ORDER BY id", (d,))
        return {"date": d.isoformat(), "items": [wk.workout_json(cur, w) for w in list(cur.fetchall())]}


@router.get("/workouts/{workout_id:int}")
def get_workout(workout_id: int):
    with db.cursor() as cur:
        return wk.workout_json(cur, _get(cur, workout_id))


@router.post("/workouts")
def create_workout(body: WorkoutIn):
    """Plan a session on a day. The same session on the same day is returned instead of duplicated."""
    if body.session_key not in wk.templates():
        raise HTTPException(422, f"unknown session {body.session_key!r}")
    with db.cursor() as cur:
        if body.schedule_event_id is not None:
            cur.execute("SELECT 1 FROM schedule_events WHERE id = %s", (body.schedule_event_id,))
            if not cur.fetchone():
                raise HTTPException(422, "calendar entry not found")
        st = body.start_time.replace(second=0, microsecond=0) if body.start_time else None
        cur.execute("INSERT INTO workouts (date, session_key, schedule_event_id, start_time, calendar_uid, notes) "
                    "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (date, session_key) DO UPDATE SET "
                    "schedule_event_id = COALESCE(EXCLUDED.schedule_event_id, workouts.schedule_event_id), "
                    "start_time = COALESCE(EXCLUDED.start_time, workouts.start_time), "
                    "calendar_uid = COALESCE(EXCLUDED.calendar_uid, workouts.calendar_uid), "
                    "updated_at = NOW() RETURNING *",
                    (body.date, body.session_key, body.schedule_event_id, st, (body.calendar_uid or "").strip() or None,
                     (body.notes or "").strip() or None))
        return wk.workout_json(cur, cur.fetchone())


@router.patch("/workouts/{workout_id:int}")
def update_workout(workout_id: int, body: WorkoutUpdate):
    sent = {k: getattr(body, k) for k in body.model_fields_set}
    if "status" in sent and sent["status"] not in STATUSES:
        raise HTTPException(422, f"status must be one of {', '.join(STATUSES)}")
    if "session_key" in sent and sent["session_key"] not in wk.templates():
        raise HTTPException(422, f"unknown session {sent['session_key']!r}")
    for k in ("date", "session_key", "status"):
        if k in sent and sent[k] is None:
            raise HTTPException(422, f"{k} cannot be null")
    try:
        with db.cursor() as cur:
            w = _get(cur, workout_id, lock=True)
            cols: Dict[str, Any] = {}
            for k in ("date", "session_key", "schedule_event_id", "status"):
                if k in sent:
                    cols[k] = sent[k]
            if "start_time" in sent:
                cols["start_time"] = sent["start_time"].replace(second=0, microsecond=0) if sent["start_time"] else None
            if "calendar_uid" in sent:
                cols["calendar_uid"] = (sent["calendar_uid"] or "").strip() or None
            if "notes" in sent:
                cols["notes"] = (sent["notes"] or "").strip() or None
            if cols.get("status") == "done" and w["status"] != "done":
                cols["completed_at"] = _dt.datetime.now(_dt.timezone.utc)
            elif "status" in cols and cols["status"] != "done":
                cols["completed_at"] = None
            if cols:
                cur.execute("UPDATE workouts SET " + ", ".join(f"{c} = %s" for c in cols) +
                            ", updated_at = NOW() WHERE id = %s RETURNING *", [*cols.values(), workout_id])
                w = cur.fetchone()
                if "date" in cols:
                    cur.execute("UPDATE fitness_tests SET date = %s WHERE workout_id = %s", (w["date"], workout_id))
            return wk.workout_json(cur, w)
    except pg_errors.UniqueViolation:
        raise HTTPException(409, "that session is already planned on that day")


@router.delete("/workouts/{workout_id:int}")
def delete_workout(workout_id: int):
    with db.cursor() as cur:
        w = _get(cur, workout_id, lock=True)
        cur.execute("DELETE FROM fitness_tests WHERE workout_id = %s", (workout_id,))
        cur.execute("DELETE FROM workouts WHERE id = %s", (workout_id,))
        _recompute_debrief(cur, w)
    return {"deleted": workout_id}


def _spec(w: Dict[str, Any], item_key: str) -> Dict[str, Any]:
    spec = wk.item_spec(w["session_key"], item_key)
    if not spec:
        raise HTTPException(404, f"no item {item_key!r} in this session")
    return spec


@router.put("/workouts/{workout_id:int}/items/{item_key}/sets/{set_index}")
def put_set(workout_id: int, item_key: str, set_index: int, body: SetIn):
    """Create or change one attempt of an item. Only the fields sent change."""
    if not 1 <= set_index <= 20:
        raise HTTPException(422, "set_index must be 1-20")
    sent = body.model_fields_set
    with db.cursor() as cur:
        w = _get(cur, workout_id)
        spec = _spec(w, item_key)
        cur.execute("SELECT * FROM workout_sets WHERE workout_id = %s AND item_key = %s AND set_index = %s",
                    (workout_id, item_key, set_index))
        old = cur.fetchone() or {}
        weight, reps, value = old.get("weight_kg"), old.get("reps"), old.get("value")
        if "weight_kg" in sent:
            weight = body.weight_kg
        if "reps" in sent:
            reps = body.reps
        if "value" in sent:  # a client may send the number as "value" for any unit
            value = body.value
            if spec["unit"] == "kg" and "weight_kg" not in sent:
                weight = body.value
            if spec["unit"] == "reps" and "reps" not in sent:
                reps = None if body.value is None else int(body.value)
        n = wk.normalize_set(spec, weight, reps, value)
        done = body.done if "done" in sent and body.done is not None else bool(old.get("done"))
        note = ((body.note or "").strip() or None) if "note" in sent else old.get("note")
        cur.execute(
            "INSERT INTO workout_sets (workout_id, item_key, set_index, unit, exercise, weight_kg, reps, value, done, "
            "note) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (workout_id, item_key, set_index) DO UPDATE SET "
            "unit = EXCLUDED.unit, exercise = EXCLUDED.exercise, weight_kg = EXCLUDED.weight_kg, "
            "reps = EXCLUDED.reps, value = EXCLUDED.value, done = EXCLUDED.done, note = EXCLUDED.note, "
            "source = NULL, logged_at = NOW()",  # the owner touched it: no longer "from the watch"
            (workout_id, item_key, set_index, spec["unit"], spec.get("exercise"), n["weight_kg"], n["reps"],
             n["value"], done, note))
        wk.sync_test_result(cur, w, spec)
        _recompute_debrief(cur, w)
        return wk.workout_json(cur, w)


@router.delete("/workouts/{workout_id:int}/items/{item_key}/sets/{set_index}")
def delete_set(workout_id: int, item_key: str, set_index: int):
    with db.cursor() as cur:
        w = _get(cur, workout_id)
        spec = _spec(w, item_key)
        cur.execute("DELETE FROM workout_sets WHERE workout_id = %s AND item_key = %s AND set_index = %s",
                    (workout_id, item_key, set_index))
        if not cur.rowcount:
            raise HTTPException(404, "set not found")
        wk.sync_test_result(cur, w, spec)
        _recompute_debrief(cur, w)
        return wk.workout_json(cur, w)
