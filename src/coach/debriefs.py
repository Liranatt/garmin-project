"""Post-workout debriefs: exact breakdown of the session + the owner's answers.

``create_pending`` adds a pending row (with its computed breakdown) for recent workouts,
``compute_breakdown`` is the pure-ish calculator (reads only), ``recompute``/``refresh_exact`` rebuild a
breakdown once the owner's exact (post-edit) strength sets have been loaded.

CLI: ``python -m src.coach.debriefs scan [--days N]``.
"""
from __future__ import annotations

import argparse
import logging
import os
import statistics
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from psycopg2.extras import Json

from ..exact_sets import pretty_name
from . import run_laps

log = logging.getLogger("coach.debriefs")

BREAKDOWN_VERSION = 3  # 2: running is split by FIT laps, no comparison with older runs; 3: logged sets carry the
# watch's per-set HR and rest (coach.watch_link)
DEFAULT_SKIP_TYPES = "walking"
SWIM_STROKES = ("freestyle", "breaststroke", "backstroke", "butterfly")
DUMBBELL_NOTE = "Dumbbell weights are logged as the TOTAL of both dumbbells."


# ---- small helpers ---------------------------------------------------------------------------------

def _f(v: Any) -> Optional[float]:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _r(v: Optional[float], nd: int = 1) -> Optional[float]:
    return None if v is None else round(v, nd)


def _mean(vals: List[float], nd: int = 1) -> Optional[float]:
    return _r(sum(vals) / len(vals), nd) if vals else None


def _delta(new: Optional[float], old: Optional[float], nd: int = 1) -> Optional[float]:
    return None if new is None or old is None else round(new - old, nd)


def fmt_pace(seconds: Optional[float]) -> Optional[str]:
    """Seconds -> 'm:ss'."""
    if seconds is None or seconds <= 0:
        return None
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _iso(v: Any) -> Optional[str]:
    return v.isoformat() if isinstance(v, (date, datetime)) else (None if v is None else str(v))


def min_seconds() -> float:
    """Activities shorter than DEBRIEF_MIN_MINUTES (default 12) get no debrief: the 7-10 minute morning ski routine
    is not worth a questionnaire every day."""
    try:
        return max(0.0, float(os.getenv("DEBRIEF_MIN_MINUTES", "12"))) * 60
    except ValueError:
        return 720.0


def skip_types() -> List[str]:
    raw = os.getenv("DEBRIEF_SKIP_TYPES", DEFAULT_SKIP_TYPES)
    return [t.strip().lower() for t in raw.split(",") if t.strip()]


def start_date() -> Optional[date]:
    raw = (os.getenv("DEBRIEF_START_DATE") or "").strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        log.warning("ignoring invalid DEBRIEF_START_DATE=%r", raw)
        return None


# ---- breakdown -------------------------------------------------------------------------------------

def _exercise_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    reps = [int(r["reps"] or 0) for r in rows]
    weighted = [r for r in rows if (_f(r.get("weight_kg")) or 0) > 0]
    top = max(weighted, key=lambda r: (_f(r["weight_kg"]), r["reps"] or 0)) if weighted else None
    volume = 0.0
    for r in rows:
        v = _f(r.get("volume_kg"))
        if v is None and (_f(r.get("weight_kg")) or 0) > 0:
            v = float(r["reps"] or 0) * _f(r["weight_kg"])
        volume += v or 0.0
    return {
        "sets": len(rows),
        "total_reps": sum(reps),
        "top_set": ({"weight_kg": _r(_f(top["weight_kg"])), "reps": int(top["reps"] or 0)} if top else None),
        "volume_kg": _r(volume),
        "best_est_1rm_kg": _r(max([_f(r["est_1rm_kg"]) for r in rows if _f(r.get("est_1rm_kg"))] or [None])),
        "avg_hr": _mean([_f(r["hr_avg"]) for r in rows if _f(r.get("hr_avg")) is not None], 0),
        "avg_rest_sec": _mean([_f(r["rest_sec"]) for r in rows if _f(r.get("rest_sec")) is not None], 0),
    }


_SET_COLS = ("s.activity_id, s.exercise, s.set_index, s.reps, s.weight_kg, s.volume_kg, "
             "s.est_1rm_kg, s.hr_avg, s.rest_sec, s.source")


def _view(cur) -> str:
    """The owner's own logged sets win (``strength_sets_truth``); the effective view when it is missing."""
    from .workout_schema import sets_view

    return sets_view(cur)


def _working_rows(cur, activity_id: int) -> List[Dict[str, Any]]:
    cur.execute(f"SELECT {_SET_COLS} FROM {_view(cur)} s WHERE s.activity_id = %s AND NOT s.is_warmup "
                "AND COALESCE(s.reps, 0) > 0 ORDER BY s.set_index", (activity_id,))
    return list(cur.fetchall())


def _previous_exercise(cur, exercise: str, act_date, activity_id: int) -> Optional[Dict[str, Any]]:
    if act_date is None:
        return None
    cur.execute(
        f"SELECT s.activity_id, a.date FROM {_view(cur)} s JOIN activities a ON a.activity_id = s.activity_id "
        "WHERE s.exercise = %s AND NOT s.is_warmup AND COALESCE(s.reps, 0) > 0 "
        "AND (a.date, a.activity_id) < (%s, %s) ORDER BY a.date DESC, a.activity_id DESC LIMIT 1",
        (exercise, act_date, activity_id))
    prev = cur.fetchone()
    if not prev:
        return None
    rows = [r for r in _working_rows(cur, prev["activity_id"]) if r["exercise"] == exercise]
    if not rows:
        return None
    st = _exercise_stats(rows)
    st.update(activity_id=prev["activity_id"], date=_iso(prev["date"]))
    return st


def _strength_breakdown(cur, a: Dict[str, Any]) -> Dict[str, Any]:
    aid = a["activity_id"]
    rows = _working_rows(cur, aid)
    cur.execute(f"SELECT source FROM {_view(cur)} WHERE activity_id = %s LIMIT 1", (aid,))
    src_row = cur.fetchone()
    source = src_row["source"] if src_row else "none"
    order: List[str] = []
    by_ex: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["exercise"] not in by_ex:
            order.append(r["exercise"])
        by_ex.setdefault(r["exercise"], []).append(r)
    exercises = []
    for ex in order:
        st = _exercise_stats(by_ex[ex])
        prev = _previous_exercise(cur, ex, a.get("date"), aid)
        vs = None
        if prev:
            vs = {
                "date": prev["date"], "activity_id": prev["activity_id"],
                "volume_delta_kg": _delta(st["volume_kg"], prev["volume_kg"]),
                "reps_delta": st["total_reps"] - prev["total_reps"],
                "top_weight_delta_kg": _delta((st["top_set"] or {}).get("weight_kg"),
                                              (prev["top_set"] or {}).get("weight_kg")),
                "est_1rm_delta_kg": _delta(st["best_est_1rm_kg"], prev["best_est_1rm_kg"]),
                "previous": {k: prev[k] for k in ("sets", "total_reps", "top_set", "volume_kg", "best_est_1rm_kg")},
            }
        exercises.append({"exercise": ex, "label": pretty_name(ex), **st, "vs_previous": vs})
    rest = [_f(r["rest_sec"]) for r in rows if _f(r.get("rest_sec")) is not None]
    return {
        "kind": "strength",
        "source": source,
        "exact_sets_pending": source not in ("exact", "manual"),  # manual = the owner's own log (truth)
        "weights_note": DUMBBELL_NOTE,
        "totals": {
            "working_sets": len(rows),
            "volume_kg": _r(sum(e["volume_kg"] or 0 for e in exercises)),
            "duration_min": _r((_f(a.get("duration_sec")) or 0) / 60) if a.get("duration_sec") else None,
            "avg_hr": _r(_f(a.get("average_hr")), 0),
            "total_rest_min": _r(sum(rest) / 60) if rest else None,
        },
        "exercises": exercises,
    }


def _zones_min(a: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {f"z{i}": _r((_f(a.get(f"hr_zone_{i}_sec")) or 0) / 60) for i in range(1, 6)}


def _pace_sec_per_km(a: Dict[str, Any]) -> Optional[float]:
    d, t = _f(a.get("distance_m")), _f(a.get("duration_sec"))
    return t / (d / 1000.0) if d and d > 0 and t else None


def _pace_sec_per_100m(a: Dict[str, Any]) -> Optional[float]:
    d, t = _f(a.get("distance_m")), _f(a.get("duration_sec"))
    return t / (d / 100.0) if d and d > 0 and t else None


def _previous_same_type(cur, a: Dict[str, Any], n: int, like: str) -> List[Dict[str, Any]]:
    if a.get("date") is None:
        return []
    cur.execute(
        "SELECT * FROM activities WHERE LOWER(COALESCE(activity_type, '')) LIKE %s AND distance_m > 0 "
        "AND (date, activity_id) < (%s, %s) ORDER BY date DESC, activity_id DESC LIMIT %s",
        (like, a["date"], a["activity_id"], n))
    return list(cur.fetchall())


def _median(vals: List[Optional[float]], nd: int = 1) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return _r(statistics.median(v), nd) if v else None


def _running_breakdown(cur, a: Dict[str, Any]) -> Dict[str, Any]:
    dist = _f(a.get("distance_m"))
    pace = _pace_sec_per_km(a)
    out: Dict[str, Any] = {
        "kind": "running",
        "distance_km": _r(dist / 1000.0, 2) if dist else None,
        "pace_min_per_km": _r(pace / 60.0, 2) if pace else None,
        "pace_str": fmt_pace(pace),
        "avg_hr": _r(_f(a.get("average_hr")), 0), "max_hr": _r(_f(a.get("max_hr")), 0),
        "cadence_spm": _r(_f(a.get("avg_cadence")), 0),
        "elevation_gain_m": _r(_f(a.get("elevation_gain_m")), 0),
        "hr_zone_min": _zones_min(a),
        "vs_previous": None,
    }
    # A run is read by what it shows now (owner's decision 2026-12-06): laps and slowdowns from the FIT,
    # no comparison with older runs. Without a FIT file the plain averages above remain.
    res = run_laps.run_laps_for_activity(a["activity_id"])
    if res:
        out.update(res)
    return out


def _swim_breakdown(cur, a: Dict[str, Any]) -> Dict[str, Any]:
    pace = _pace_sec_per_100m(a)
    out: Dict[str, Any] = {
        "kind": "swim",
        "distance_m": _r(_f(a.get("distance_m")), 0),
        "pace_per_100m_sec": _r(pace, 1), "pace_per_100m_str": fmt_pace(pace),
        "avg_hr": _r(_f(a.get("average_hr")), 0),
        "stroke_split_from_owner": True,  # the watch mislabels strokes, the owner reports the split
        "vs_previous": None,
    }
    prev = _previous_same_type(cur, a, 5, "%swim%")
    if prev:
        p_pace = _median([_pace_sec_per_100m(p) for p in prev], 1)
        out["vs_previous"] = {
            "swims_compared": len(prev),
            "median_pace_per_100m_str": fmt_pace(p_pace),
            "pace_delta_sec_per_100m": _delta(pace, p_pace, 1),
            "median_distance_m": _median([_f(p.get("distance_m")) for p in prev], 0),
            "median_avg_hr": _median([_f(p.get("average_hr")) for p in prev], 0),
        }
    return out


def compute_breakdown(cur, activity_id: int) -> Dict[str, Any]:
    cur.execute("SELECT * FROM activities WHERE activity_id = %s", (activity_id,))
    a = cur.fetchone()
    if not a:
        raise LookupError(f"activity {activity_id} not found")
    typ = (a.get("activity_type") or "").lower()
    base = {
        "breakdown_version": BREAKDOWN_VERSION,
        "activity_id": a["activity_id"],
        "activity_name": a.get("activity_name"),
        "activity_type": a.get("activity_type"),
        "date": _iso(a.get("date")),
        "start_time": _iso(a.get("start_time_local")),
        "duration_min": _r((_f(a.get("duration_sec")) or 0) / 60.0) if a.get("duration_sec") else None,
        "training_load": _r(_f(a.get("training_load")), 0),
        "aerobic_te": _r(_f(a.get("aerobic_training_effect"))),
        "anaerobic_te": _r(_f(a.get("anaerobic_training_effect"))),
        "exact_sets_pending": False,
    }
    if "strength" in typ:
        base.update(_strength_breakdown(cur, a))
    elif "running" in typ:
        base.update(_running_breakdown(cur, a))
    elif "swim" in typ:
        base.update(_swim_breakdown(cur, a))
    else:
        base.update({
            "kind": "other",
            "avg_hr": _r(_f(a.get("average_hr")), 0), "max_hr": _r(_f(a.get("max_hr")), 0),
            "calories": _r(_f(a.get("calories")), 0),
            "hr_zone_min": _zones_min(a),
        })
    return base


# ---- persistence -----------------------------------------------------------------------------------

def create_pending(cur, since_days: int = 3) -> int:
    """Insert pending debriefs for recent activities without one; returns the number created."""
    cur.execute(
        "SELECT a.activity_id, a.date, a.activity_type FROM activities a "
        "WHERE a.date >= CURRENT_DATE - (%s * INTERVAL '1 day') "
        "AND (%s::date IS NULL OR a.date >= %s::date) "
        "AND NOT EXISTS (SELECT 1 FROM workout_debriefs d WHERE d.activity_id = a.activity_id) "
        "AND LOWER(COALESCE(a.activity_type, '')) <> ALL(%s::text[]) "
        "AND (a.duration_sec IS NULL OR a.duration_sec >= %s) "
        "ORDER BY a.date, a.activity_id",
        (int(since_days), start_date(), start_date(), skip_types(), min_seconds()))
    todo = list(cur.fetchall())
    created = 0
    for row in todo:
        bd = compute_breakdown(cur, row["activity_id"])
        cur.execute(
            "INSERT INTO workout_debriefs (activity_id, activity_date, activity_type, status, breakdown, "
            "breakdown_version, exact_sets_pending) VALUES (%s, %s, %s, 'pending', %s, %s, %s) "
            "ON CONFLICT (activity_id) DO NOTHING",
            (row["activity_id"], row["date"], row["activity_type"], Json(bd), BREAKDOWN_VERSION,
             bool(bd.get("exact_sets_pending"))))
        created += cur.rowcount
    return created


def recompute(cur, activity_id: int) -> Optional[Dict[str, Any]]:
    """Rebuild the stored breakdown.  Returns it, or None when the activity has no debrief.

    When the numbers move from pre-edit watch values to exact sets, an existing coach note was
    written on stale numbers, so it is cleared and the agent will write it again."""
    cur.execute("SELECT id, exact_sets_pending FROM workout_debriefs WHERE activity_id = %s", (activity_id,))
    row = cur.fetchone()
    if not row:
        return None
    bd = compute_breakdown(cur, activity_id)
    pending = bool(bd.get("exact_sets_pending"))
    clear_note = bool(row["exact_sets_pending"]) and not pending
    cur.execute(
        "UPDATE workout_debriefs SET breakdown = %s, breakdown_version = %s, exact_sets_pending = %s, "
        "coach_note = CASE WHEN %s THEN NULL ELSE coach_note END, "
        "coach_note_at = CASE WHEN %s THEN NULL ELSE coach_note_at END, "
        "coach_note_model = CASE WHEN %s THEN NULL ELSE coach_note_model END WHERE id = %s",
        (Json(bd), BREAKDOWN_VERSION, pending, clear_note, clear_note, clear_note, row["id"]))
    return bd


def refresh_exact(cur) -> int:
    """Recompute pending/answered debriefs still on pre-edit values whose activity now has exact rows or the
    owner's own logged sets."""
    cur.execute(
        "SELECT d.activity_id FROM workout_debriefs d WHERE d.exact_sets_pending "
        "AND d.status IN ('pending', 'answered') "
        f"AND EXISTS (SELECT 1 FROM {_view(cur)} v WHERE v.activity_id = d.activity_id "
        "AND v.source IN ('exact', 'manual')) "
        "ORDER BY d.id")
    ids = [r["activity_id"] for r in cur.fetchall()]
    for aid in ids:
        recompute(cur, aid)
    return len(ids)


def refresh_stale(cur) -> int:
    """Recompute open debriefs whose stored breakdown is from an older BREAKDOWN_VERSION (no note is cleared)."""
    cur.execute(
        "SELECT activity_id FROM workout_debriefs WHERE status IN ('pending', 'answered') "
        "AND COALESCE(breakdown_version, 0) < %s ORDER BY id", (BREAKDOWN_VERSION,))
    ids = [r["activity_id"] for r in cur.fetchall()]
    for aid in ids:
        recompute(cur, aid)
    return len(ids)


_DEBRIEF_SELECT = (
    "SELECT d.*, a.activity_name, a.start_time_local FROM workout_debriefs d "
    "LEFT JOIN activities a ON a.activity_id = d.activity_id")


def fetch_debrief(cur, debrief_id: int) -> Optional[Dict[str, Any]]:
    cur.execute(f"{_DEBRIEF_SELECT} WHERE d.id = %s", (debrief_id,))
    return cur.fetchone()


def list_debriefs(cur, status: str = "pending", limit: int = 50) -> List[Dict[str, Any]]:
    where, params = "", []
    if status != "all":
        where, params = "WHERE d.status = %s", [status]
    cur.execute(f"{_DEBRIEF_SELECT} {where} ORDER BY d.activity_date DESC NULLS LAST, d.id DESC LIMIT %s",
                params + [int(limit)])
    return list(cur.fetchall())


def scan(cur, days: int = 3) -> Dict[str, int]:
    """Link the owner's logged workouts to their Garmin activities first, so a debrief created now already uses
    the owner's sets; then create pending debriefs and refresh the ones that were waiting."""
    linked, filled = 0, []
    cur.execute("SELECT to_regclass(format('%I.%I', current_schema(), 'workouts')) IS NOT NULL AS ok")
    if cur.fetchone()["ok"]:
        from .watch_fill import fill_all
        from .watch_link import link_all
        from .workouts import link_activities

        linked = link_activities(cur)
        filled = fill_all(cur)  # strength workouts with nothing logged: the watch's sets under the plan's exercises
        link_all(cur)  # each logged set gets the watch's time, HR and rest of the set it matches
    created = create_pending(cur, days)
    for aid in filled:  # a debrief made before the fill switches to the logged sets
        recompute(cur, aid)
    return {"linked": linked, "filled": len(filled), "created": created,
            "refreshed": refresh_exact(cur) + refresh_stale(cur)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.coach.debriefs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("scan", help="create pending debriefs and refresh ones awaiting exact sets")
    sp.add_argument("--days", type=int, default=3)
    args = ap.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv()
    from ..nutrition import db
    from .debrief_schema import ensure_debrief_schema

    with db.cursor() as cur:
        ensure_debrief_schema(cur)
        res = scan(cur, args.days)
    print(f"debriefs: linked={res['linked']} filled={res['filled']} created={res['created']} "
          f"refreshed={res['refreshed']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
