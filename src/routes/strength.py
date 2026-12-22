"""
Strength-training route helpers: SQL + pure aggregation for the effective strength sets.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .helpers import _fetch_all, _num, _parse_activity_date

# Per-set rows come from ``strength_sets_truth`` (the owner's logged sets win), which builds on the
# ``strength_sets_effective`` view: exact (post-edit) label/reps/weight
# from ``strength_sets_exact`` + per-set HR/rest from the FIT ``strength_sets`` (joined by start
# time), FIT-only for activities without exact data.  The FIT table itself is never modified.
EXERCISE_EXPR = "s.exercise"
_WORKING = "COALESCE(s.reps, 0) > 0 AND NOT s.is_warmup"

try:  # package import (API) / flat import (tests, scripts)
    from ..exact_sets import muscle_groups, pretty_name
except ImportError:  # pragma: no cover
    from exact_sets import muscle_groups, pretty_name  # type: ignore

def _view() -> str:
    """``strength_sets_truth`` (the owner's own logged sets win) when it exists, else the effective view."""
    rows = _fetch_all("SELECT to_regclass(format('%%I.%%I', current_schema(), 'strength_sets_truth')) IS NOT NULL AS ok")
    return "strength_sets_truth" if rows and rows[0].get("ok") else "strength_sets_effective"


SET_COLUMNS = (
    "activity_id, set_index, set_type, start_time, duration_sec, reps, weight_kg, is_bodyweight, "
    "probability, category, exercise_name, exercise, is_warmup, hr_avg, hr_max, hr_min, hr_end, "
    "rest_sec, hr_recovery, volume_kg, est_1rm_kg, source"
)


def _r(v: Optional[float], nd: int = 1) -> Optional[float]:
    return None if v is None else round(v, nd)


def working_set_rows(days: int, exercise: Optional[str] = None) -> List[Dict[str, Any]]:
    """Working sets (reps > 0, no warm-up) of activities in the last ``days`` days, oldest first."""
    where = f"{_WORKING} AND a.date >= CURRENT_DATE - (%s * INTERVAL '1 day')"
    params: List[Any] = [days]
    if exercise:
        where += f" AND LOWER({EXERCISE_EXPR}) = LOWER(%s)"
        params.append(exercise)
    return _fetch_all(
        f"""
        SELECT s.activity_id, a.date AS workout_date, a.activity_name, a.duration_sec,
               a.average_hr AS session_avg_hr, s.set_index, s.reps, s.weight_kg, s.volume_kg,
               s.est_1rm_kg, s.hr_avg, {EXERCISE_EXPR} AS exercise, s.category, s.exercise_name
        FROM {_view()} s
        JOIN activities a ON a.activity_id = s.activity_id
        WHERE {where}
        ORDER BY a.date ASC, s.activity_id ASC, s.set_index ASC
        """,
        tuple(params),
    )


def activity_set_rows(activity_id: int) -> List[Dict[str, Any]]:
    """All sets (incl. warm-up) of one activity in order, with display label and muscle groups."""
    rows = _fetch_all(
        f"SELECT {SET_COLUMNS} FROM {_view()} s WHERE s.activity_id = %s ORDER BY s.set_index ASC",
        (activity_id,),
    )
    for r in rows:
        r["label"] = pretty_name(r.get("exercise"))
        r["muscles"] = list(muscle_groups(r.get("category"), r.get("exercise_name") or r.get("exercise")))
    return rows


def _mean(vals: List[float]) -> Optional[float]:
    return _r(sum(vals) / len(vals)) if vals else None


def build_sessions(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group working-set rows into sessions with a per-exercise summary (newest first)."""
    sessions: Dict[Any, Dict[str, Any]] = {}
    for r in rows:
        dur = _num(r.get("duration_sec"))
        s = sessions.setdefault(r["activity_id"], {
            "activity_id": r["activity_id"],
            "date": _parse_activity_date(r.get("workout_date")),
            "activity_name": r.get("activity_name"),
            "duration_min": _r(dur / 60.0) if dur else None,
            "session_avg_hr": _num(r.get("session_avg_hr")),
            "_ex": {},
            "_hr": [],
        })
        ex = s["_ex"].setdefault(r["exercise"], {"exercise": r["exercise"], "label": pretty_name(r["exercise"]),
                                                 "muscles": list(muscle_groups(r.get("category"), r.get("exercise_name") or r["exercise"])),
                                                 "sets": 0, "reps": 0,
                                                 "top_weight_kg": None, "volume_kg": 0.0, "_hr": []})
        ex["sets"] += 1
        ex["reps"] += int(r.get("reps") or 0)
        w = _num(r.get("weight_kg"))
        if w is not None and (ex["top_weight_kg"] is None or w > ex["top_weight_kg"]):
            ex["top_weight_kg"] = w
        ex["volume_kg"] += _num(r.get("volume_kg")) or 0.0
        hr = _num(r.get("hr_avg"))
        if hr is not None:
            ex["_hr"].append(hr)
            s["_hr"].append(hr)
    out = []
    for s in sessions.values():
        exercises = []
        for ex in s.pop("_ex").values():
            ex["volume_kg"] = _r(ex["volume_kg"])
            ex["avg_hr"] = _mean(ex.pop("_hr"))
            exercises.append(ex)
        exercises.sort(key=lambda e: -e["volume_kg"])
        s["exercises"] = exercises
        s["total_sets"] = sum(e["sets"] for e in exercises)
        s["total_reps"] = sum(e["reps"] for e in exercises)
        s["total_volume_kg"] = _r(sum(e["volume_kg"] for e in exercises))
        s["avg_hr"] = _mean(s.pop("_hr"))
        out.append(s)
    out.sort(key=lambda x: (x["date"] or "", x["activity_id"]), reverse=True)
    return out


def build_progress(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per-session progression for one exercise (oldest first)."""
    sessions: Dict[Any, Dict[str, Any]] = {}
    for r in rows:
        s = sessions.setdefault(r["activity_id"], {
            "activity_id": r["activity_id"], "date": _parse_activity_date(r.get("workout_date")),
            "sets": 0, "reps": 0, "top_weight_kg": None, "top_set_reps": None,
            "best_est_1rm_kg": None, "volume_kg": 0.0,
        })
        reps = int(r.get("reps") or 0)
        w = _num(r.get("weight_kg"))
        s["sets"] += 1
        s["reps"] += reps
        s["volume_kg"] += _num(r.get("volume_kg")) or 0.0
        if w is not None and (s["top_weight_kg"] is None or (w, reps) > (s["top_weight_kg"], s["top_set_reps"] or 0)):
            s["top_weight_kg"], s["top_set_reps"] = w, reps
        elif w is None and s["top_weight_kg"] is None:  # bodyweight: the top set is the one with the most reps
            s["top_set_reps"] = max(s["top_set_reps"] or 0, reps)
        e = _num(r.get("est_1rm_kg"))
        if e is not None and (s["best_est_1rm_kg"] is None or e > s["best_est_1rm_kg"]):
            s["best_est_1rm_kg"] = e
    out = list(sessions.values())
    for s in out:
        s["volume_kg"] = _r(s["volume_kg"])
    out.sort(key=lambda x: (x["date"] or "", x["activity_id"]))
    return out
