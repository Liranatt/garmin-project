"""Tie each set the owner logged to the watch's recording of it, so the logged set shows the watch's time, HR and rest.

The owner's log decides what was done (exercise, reps, weight); the watch knows when each set happened and how the
heart responded. ``workout_sets.watch_start`` keeps the start of the watch set (UTC, as in
``strength_sets_effective``) that a logged set was matched to, and ``strength_sets_truth`` reads that set's
duration, HR and rest through it (within a few seconds, so loading Garmin Connect's exact sets later keeps the link).

Matching, in passes (a logged set is never matched twice, and the sets of one item keep their order in time):
  1. same reps and weight, and the watch's label names the same exercise
  2. same reps and weight
  3. a watch set left between two matched sets of the same item, or one whose label names the exercise:
     same reps first, then the closest weight
A logged set with no match keeps no watch data (nothing is guessed).

``match`` is pure (tested with synthetic sets); ``link_workout`` / ``link_all`` read and write the DB.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Dict, List, Optional, Sequence

WEIGHT_TOL = 0.01


def _w(v: Any) -> float:
    try:
        return max(float(v), 0.0) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _words(s: Optional[str]) -> frozenset:
    return frozenset(w for w in re.split(r"[^a-z0-9]+", (s or "").lower()) if w)


def same_exercise(a: Optional[str], b: Optional[str]) -> bool:
    """One label's words are all in the other's: ``incline_dumbbell_bench_press`` and
    ``neutral_grip_dumbbell_incline_bench_press``, or Garmin's category ``bench_press`` and ``barbell_bench_press``."""
    x, y = _words(a), _words(b)
    if not x or not y or "unknown" in x or "unknown" in y:
        return False
    return x <= y or y <= x


def match(owner: Sequence[Dict[str, Any]], watch: Sequence[Dict[str, Any]]) -> Dict[Any, Any]:
    """owner: [{id, item, set_index, exercise, weight, reps}] in item order; watch: [{start, exercise, weight, reps}]
    (bodyweight = weight None or 0). Returns {owner id: watch start} for the matched sets."""
    ws = sorted((dict(w, weight=_w(w.get("weight"))) for w in watch if w.get("start") is not None),
                key=lambda w: w["start"])
    taken: set = set()
    got: Dict[Any, Any] = {}
    by_item: Dict[Any, Dict[int, Any]] = {}  # item -> {set_index: matched start}

    def order_ok(o: Dict[str, Any], t: Any) -> bool:
        for j, tj in by_item.get(o["item"], {}).items():
            if (j < o["set_index"] and not tj < t) or (j > o["set_index"] and not tj > t):
                return False
        return True

    def between(o: Dict[str, Any], t: Any) -> bool:
        m = by_item.get(o["item"], {})
        lo = [tj for j, tj in m.items() if j < o["set_index"]]
        hi = [tj for j, tj in m.items() if j > o["set_index"]]
        return bool(lo) and bool(hi) and max(lo) < t < min(hi)

    def take(o: Dict[str, Any], i: int) -> None:
        taken.add(i)
        got[o["id"]] = ws[i]["start"]
        by_item.setdefault(o["item"], {})[o["set_index"]] = ws[i]["start"]

    def same_load(o: Dict[str, Any], w: Dict[str, Any]) -> bool:
        return w.get("reps") == o.get("reps") and abs(w["weight"] - _w(o.get("weight"))) < WEIGHT_TOL

    passes = [
        lambda o, w: same_load(o, w) and same_exercise(o.get("exercise"), w.get("exercise")),
        same_load,
    ]
    for ok in passes:
        for o in owner:
            if o["id"] in got:
                continue
            for i, w in enumerate(ws):
                if i not in taken and ok(o, w) and order_ok(o, w["start"]):
                    take(o, i)
                    break
    while True:  # pass 3: what is left, the closest pair first (not the first logged set)
        pairs = [(w.get("reps") != o.get("reps"), abs(w["weight"] - _w(o.get("weight"))), w["start"], n, i)
                 for n, o in enumerate(owner) if o["id"] not in got
                 for i, w in enumerate(ws) if i not in taken and order_ok(o, w["start"])
                 and (between(o, w["start"]) or same_exercise(o.get("exercise"), w.get("exercise")))]
        if not pairs:
            return got
        best = min(pairs)
        take(owner[best[3]], best[4])


def link_workout(cur, workout_id: int) -> int:
    """(Re)match a workout's logged sets to its activity's watch sets. Returns how many were matched."""
    from .workout_schema import exists_here
    from .workouts import templates

    cur.execute("SELECT activity_id, session_key FROM workouts WHERE id = %s", (workout_id,))
    w = cur.fetchone()
    if not w:
        return 0
    cur.execute("SELECT id, item_key, set_index, exercise, weight_kg, reps, watch_start, "
                "(done AND exercise IS NOT NULL AND COALESCE(reps, 0) > 0) AS counts "
                "FROM workout_sets WHERE workout_id = %s", (workout_id,))
    rows = list(cur.fetchall())
    got: Dict[Any, Any] = {}
    if w["activity_id"] and exists_here(cur, "strength_sets_effective") and any(r["counts"] for r in rows):
        order = {it["key"]: n for n, it in enumerate((templates().get(w["session_key"]) or {}).get("items", []))}
        logged = sorted((r for r in rows if r["counts"]),
                        key=lambda r: (order.get(r["item_key"], len(order)), r["item_key"], r["set_index"]))
        owner = [{"id": r["id"], "item": r["item_key"], "set_index": r["set_index"], "exercise": r["exercise"],
                  "weight": r["weight_kg"], "reps": r["reps"]} for r in logged]
        cur.execute("SELECT start_time, exercise, weight_kg, is_bodyweight, reps FROM strength_sets_effective "
                    "WHERE activity_id = %s AND COALESCE(reps, 0) > 0 AND NOT is_warmup AND start_time IS NOT NULL "
                    "ORDER BY start_time, set_index", (w["activity_id"],))
        watch = [{"start": r["start_time"], "exercise": r["exercise"], "reps": r["reps"],
                  "weight": None if r["is_bodyweight"] else r["weight_kg"]} for r in cur.fetchall()]
        got = match(owner, watch)
    for r in rows:  # write only what changed
        if r["watch_start"] != got.get(r["id"]):
            cur.execute("UPDATE workout_sets SET watch_start = %s WHERE id = %s", (got.get(r["id"]), r["id"]))
    return len(got)


def link_all(cur, days: Optional[int] = 30) -> int:
    """Re-match every workout with an activity (from the last ``days`` days; None = all). Returns sets matched."""
    from .workouts import today

    if days is None:
        cur.execute("SELECT id FROM workouts WHERE activity_id IS NOT NULL ORDER BY id")
    else:
        cur.execute("SELECT id FROM workouts WHERE activity_id IS NOT NULL AND date >= %s ORDER BY id",
                    (today() - _dt.timedelta(days=days),))
    return sum(link_workout(cur, r["id"]) for r in list(cur.fetchall()))
