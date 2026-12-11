"""The owner's weekly gym sessions (A, B, C...), next to the test sessions and the routines.

Unlike the tests, a training plan holds the owner's working weights, so it is not in this (public) repository: it
is a JSON file in the data folder (``TRAINING_PLAN_FILE``, default ``data/training_plan.json``, which the api and
the jobs mount). The coach rewrites it each week (``PUT /workouts/training-plan``) and the site and the calendar
feed pick it up at once, with no deploy. No file = no training sessions.

Shape::

    {"week_start": "YYYY-MM-DD", "note": "...",
     "sessions": [{"key": "train_a", "label": "...", "minutes": 30, "equipment": "...", "warmup": "...",
                   "intro": ["step", ...],
                   "items": [{"key": "squat_heavy", "label": "...", "unit": "kg", "how": "...",
                              "exercise": "barbell_back_squat", "optional": false}]}]}

Session keys start with ``train_`` so they never meet a test or routine key. Keep item keys stable from week to
week (a key names the exercise, not the week): sets already logged under a key stay attached to it. Items are
training, not tests (no ``test_key``), so nothing goes to ``fitness_tests``. Sessions are often supersets (two
exercises alternating), so the watch's sets are not poured into them (``watch_fill`` assumes one exercise at a
time); the owner logs them.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KIND = "training"
UNITS = ("kg", "reps", "s", "min")
_SESSION_KEY = re.compile(r"train_[a-z0-9_]{1,20}")
_ITEM_KEY = re.compile(r"[a-z0-9_]{2,60}")
_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def plan_path() -> Path:
    return Path(os.getenv("TRAINING_PLAN_FILE") or "data/training_plan.json")


def _text(v: Any, field: str, limit: int, required: bool = False) -> str:
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise ValueError(f"{field} must be text")
    v = v.strip()
    if required and not v:
        raise ValueError(f"{field} is required")
    if len(v) > limit:
        raise ValueError(f"{field} is longer than {limit} characters")
    return v


def validate(plan: Any) -> Dict[str, Any]:
    """The plan in its stored shape, or ValueError naming the first problem."""
    if not isinstance(plan, dict) or not isinstance(plan.get("sessions"), list):
        raise ValueError("the plan needs a list of sessions")
    ws = plan.get("week_start")
    if ws is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ws)):
        raise ValueError("week_start must be YYYY-MM-DD")
    sessions: List[Dict[str, Any]] = []
    seen = set()
    for s in plan["sessions"]:
        if not isinstance(s, dict):
            raise ValueError("each session must be an object")
        key = str(s.get("key") or "")
        if not _SESSION_KEY.fullmatch(key):
            raise ValueError(f"session key {key!r} must look like train_a")
        if key in seen:
            raise ValueError(f"session {key} appears twice")
        seen.add(key)
        minutes = s.get("minutes")
        if minutes is not None and (not isinstance(minutes, (int, float)) or not 5 <= minutes <= 180):
            raise ValueError(f"{key}: minutes must be 5-180")
        intro = s.get("intro") or []
        if not isinstance(intro, list):
            raise ValueError(f"{key}: intro must be a list of lines")
        items, item_keys = [], set()
        if not isinstance(s.get("items"), list) or not s["items"]:
            raise ValueError(f"{key}: needs at least one item")
        for it in s["items"]:
            if not isinstance(it, dict):
                raise ValueError(f"{key}: each item must be an object")
            ik = str(it.get("key") or "")
            if not _ITEM_KEY.fullmatch(ik):
                raise ValueError(f"{key}: item key {ik!r} must be lower-case letters, digits and _")
            if ik in item_keys:
                raise ValueError(f"{key}: item {ik} appears twice")
            item_keys.add(ik)
            unit = it.get("unit")
            if unit not in UNITS:
                raise ValueError(f"{key}.{ik}: unit must be one of {', '.join(UNITS)}")
            ex = it.get("exercise")
            if ex is not None and not (isinstance(ex, str) and _ITEM_KEY.fullmatch(ex)):
                raise ValueError(f"{key}.{ik}: exercise must be a Garmin exercise key")
            items.append({"key": ik, "label": _text(it.get("label"), f"{key}.{ik}.label", 200, True),
                          "unit": unit, "how": _text(it.get("how"), f"{key}.{ik}.how", 1000),
                          "exercise": ex, "optional": bool(it.get("optional"))})
        sessions.append({"key": key, "label": _text(s.get("label"), f"{key}.label", 120, True),
                         "minutes": minutes, "equipment": _text(s.get("equipment"), f"{key}.equipment", 300),
                         "warmup": _text(s.get("warmup"), f"{key}.warmup", 500),
                         "intro": [_text(x, f"{key}.intro", 500, True) for x in intro],
                         "items": items})
    return {"week_start": ws, "note": _text(plan.get("note"), "note", 1000), "sessions": sessions}


def load_plan() -> Optional[Dict[str, Any]]:
    """The stored plan (re-read when the file changes), or None when there is none or it is broken."""
    p = plan_path()
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    hit = _cache.get(str(p))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        plan = validate(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    _cache[str(p)] = (mtime, plan)
    return plan


def save_plan(plan: Any) -> Dict[str, Any]:
    """Validate and store the plan (atomically, so a reader never sees half a file). Returns the stored plan."""
    clean = validate(plan)
    p = plan_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    _cache.pop(str(p), None)
    return clean


def training_templates() -> Dict[str, Dict[str, Any]]:
    """session key -> template, in the shape of the test sessions (``kind`` "training")."""
    plan = load_plan()
    if not plan:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for s in plan["sessions"]:
        out[s["key"]] = {
            "key": s["key"], "label": s["label"], "kind": KIND, "minutes": s["minutes"],
            "equipment": s["equipment"], "warmup": s["warmup"], "intro": list(s["intro"]), "timer": None,
            "week_start": plan.get("week_start"),
            "items": [{**it, "better": "higher", "test_key": None, "parent": None, "video": None}
                      for it in s["items"]],
        }
    return out


def training_keys() -> Tuple[str, ...]:
    return tuple(training_templates())
