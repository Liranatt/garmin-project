"""Edited per-exercise strength summary (Garmin Connect ``summarizedExerciseSets``).

The activity-list response carries the user's *edited* exercise names / weights per exercise:
``[{category, subCategory, reps, volume (g*reps), duration (ms), sets, maxWeight (g)}]``.
These helpers normalise it to rows of ``strength_exercise_summary`` (kg, seconds).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

SUMMARY_COLS = ["activity_id", "category", "sub_category", "sets", "reps",
                "max_weight_kg", "volume_kg", "duration_sec"]


def _kg(grams: Any) -> float:
    try:
        return round(float(grams) / 1000.0, 3)
    except (TypeError, ValueError):
        return 0.0


def normalize_summary(raw: Optional[Iterable[Dict[str, Any]]], activity_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """API entries -> :data:`SUMMARY_COLS` rows; ``sub_category`` is '' when absent; duplicates merged."""
    merged: Dict[tuple, Dict[str, Any]] = {}
    for e in raw or []:
        if not isinstance(e, dict) or not e.get("category"):
            continue
        key = (str(e["category"]).upper(), str(e.get("subCategory") or "").upper())
        row = merged.setdefault(key, {"activity_id": activity_id, "category": key[0], "sub_category": key[1],
                                      "sets": 0, "reps": 0, "max_weight_kg": 0.0, "volume_kg": 0.0,
                                      "duration_sec": 0.0})
        row["sets"] += int(e.get("sets") or 0)
        row["reps"] += int(e.get("reps") or 0)
        row["max_weight_kg"] = max(row["max_weight_kg"], _kg(e.get("maxWeight")))
        row["volume_kg"] = round(row["volume_kg"] + _kg(e.get("volume")), 3)
        row["duration_sec"] = round(row["duration_sec"] + float(e.get("duration") or 0) / 1000.0, 3)
    return list(merged.values())


def summary_rows_for_activities(acts: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows for every raw activity-list entry that carries ``summarizedExerciseSets``."""
    out: List[Dict[str, Any]] = []
    for a in acts or []:
        if isinstance(a, dict) and a.get("activityId") is not None and a.get("summarizedExerciseSets"):
            out.extend(normalize_summary(a["summarizedExerciseSets"], int(a["activityId"])))
    return out
