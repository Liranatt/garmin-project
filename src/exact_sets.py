"""
Exact (post-edit) strength sets as shown in Garmin Connect.

The FIT files hold the watch's PRE-edit labels/weights; the user edits them in the Garmin app, so
the exact sets are pulled from Connect (``exerciseSets``) and stored in ``strength_sets_exact``.

File format (text, one record per line)::

    N 0:PULL_UP/L_PULL_UP 1:ROW/RING_ROW 20:PULL_UP/        exercise dictionary (NAME may be empty)
    A<activityId> HHMMSS,exIdx,reps,weight,durSec,prob ...  active sets in order (may span lines)

``reps`` x = none; ``weight`` number = kg, B = bodyweight, x = not recorded; HHMMSS = UTC time of
day (may be empty); ``prob`` = probability of the top exercise candidate (100 = user-confirmed).

Pure functions only (no DB) so they can be tested with synthetic text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

SOURCE = "garmin_connect_web"
_ROLLOVER = timedelta(hours=12)
_TOL_SEC = 5.0

# ── parsing ──────────────────────────────────────────────────


@dataclass
class ParsedFile:
    dictionary: Dict[int, Tuple[str, Optional[str]]] = field(default_factory=dict)
    activities: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)


def _num(tok: str) -> Optional[float]:
    tok = tok.strip()
    if tok in ("", "x"):
        return None
    return float(tok)


def _tod(tok: str) -> Optional[Tuple[int, int, int]]:
    tok = tok.strip()
    if not tok:
        return None
    tok = tok.zfill(6)
    return int(tok[:2]), int(tok[2:4]), int(tok[4:6])


def parse_set_token(tok: str) -> Dict[str, Any]:
    """``HHMMSS,exIdx,reps,weight,durSec,prob`` -> dict (time-of-day not yet dated)."""
    p = tok.split(",")
    if len(p) < 6:
        p += [""] * (6 - len(p))
    w = p[3].strip()
    reps = _num(p[2])
    return {
        "tod": _tod(p[0]),
        "ex_idx": int(p[1]),
        "reps": None if reps is None else int(reps),
        "weight_kg": None if w in ("", "x", "B") else float(w),
        "is_bodyweight": w == "B",
        "duration_sec": _num(p[4]),
        "probability": _num(p[5]),
    }


def parse_text(text: str) -> ParsedFile:
    """Parse the whole file. Dictionary lines may repeat; an activity may span several lines."""
    out = ParsedFile()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        head, _, rest = line.partition(" ")
        if head == "N":
            for tok in rest.split():
                idx, _, label = tok.partition(":")
                cat, _, name = label.partition("/")
                out.dictionary[int(idx)] = (cat, name or None)
        elif head.startswith("A") and head[1:].isdigit():
            sets = out.activities.setdefault(int(head[1:]), [])
            sets.extend(parse_set_token(t) for t in rest.split())
        # anything else is ignored (comments / headers)
    return out


# ── dating & rows ────────────────────────────────────────────


def _to_dt(ref: Union[date, datetime]) -> datetime:
    return ref if isinstance(ref, datetime) else datetime(ref.year, ref.month, ref.day)


def assign_times(sets: Sequence[Dict[str, Any]], ref: Union[date, datetime, None]) -> List[Optional[datetime]]:
    """UTC datetime per set (None where the time is missing).

    ``ref`` is the activity's UTC start (datetime: the first timed set picks the day nearest to it)
    or UTC start date. A backwards jump of more than 12 h means midnight passed; smaller backwards
    jumps (Garmin glitches) do not roll the date.
    """
    out: List[Optional[datetime]] = []
    if ref is None:
        return [None] * len(sets)
    base = _to_dt(ref)
    day0 = datetime(base.year, base.month, base.day)
    prev: Optional[datetime] = None
    for s in sets:
        t = s.get("tod")
        if t is None:
            out.append(None)
            continue
        delta = timedelta(hours=t[0], minutes=t[1], seconds=t[2])
        if prev is None:
            cands = [day0 + timedelta(days=d) + delta for d in (-1, 0, 1)] if isinstance(ref, datetime) \
                else [day0 + delta]
            dt = min(cands, key=lambda c: abs(c - base))
        else:
            dt = datetime(prev.year, prev.month, prev.day) + delta
            if prev - dt > _ROLLOVER:
                dt += timedelta(days=1)
            elif dt - prev > _ROLLOVER:
                dt -= timedelta(days=1)  # tiny backwards step across midnight
        out.append(dt)
        prev = dt
    return out


def build_rows(parsed: ParsedFile, refs: Mapping[int, Union[date, datetime, None]],
               fetched_at: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Flatten to ``strength_sets_exact`` rows. ``refs``: activity_id -> UTC start (date/datetime)."""
    rows: List[Dict[str, Any]] = []
    fetched_at = fetched_at or datetime.now(timezone.utc).replace(tzinfo=None)
    for aid, sets in parsed.activities.items():
        times = assign_times(sets, refs.get(aid))
        for i, (s, t) in enumerate(zip(sets, times)):
            cat, name = parsed.dictionary.get(s["ex_idx"], (None, None))
            rows.append({
                "activity_id": aid, "set_order": i, "start_time_utc": t, "category": cat,
                "exercise_name": name, "reps": s["reps"], "weight_kg": s["weight_kg"],
                "is_bodyweight": s["is_bodyweight"], "duration_sec": s["duration_sec"],
                "probability": s["probability"], "source": SOURCE, "fetched_at": fetched_at,
            })
    return rows


# ── labels ───────────────────────────────────────────────────

_PRETTY = {"pull_up": "Pull-up", "push_up": "Push-up", "warm_up": "Warm-up", "sit_up": "Sit-up", "unknown": "Unknown"}


def exercise_key(category: Optional[str], name: Optional[str]) -> str:
    """Stable lower-case label key: exercise name, else category, else 'unknown'."""
    return (name or category or "unknown").strip().lower() or "unknown"


def pretty_name(key: Optional[str]) -> str:
    """``BARBELL_BENCH_PRESS`` -> 'Barbell Bench Press'; category-only keys -> 'Pull-up', 'Warm-up'."""
    k = (key or "unknown").strip().lower()
    if k in _PRETTY:
        return _PRETTY[k]
    return " ".join(w.capitalize() for w in k.split("_") if w) or "Unknown"


def normalize_label(s: Optional[str]) -> str:
    """Comparison form: lower-case alphanumerics only (``Bench-Press`` == ``bench_press``)."""
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


# ── muscle groups ────────────────────────────────────────────

GROUPS = ["chest", "back", "shoulders", "triceps", "biceps", "legs", "core"]

# Name overrides (substring of the exercise name key, first match wins) - checked before category.
_NAME_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("ghd_back_extension", ("back",)),
    ("ring_dip", ("chest", "triceps")),
    ("weighted_dip", ("chest", "triceps")),
    ("bench_dip", ("triceps",)),
    ("body_weight_dip", ("chest", "triceps")),
    ("pike_push_up", ("shoulders", "triceps")),
    ("chest_fly", ("chest",)),
    ("cable_crossover", ("chest",)),
    ("incline_dumbbell_flye", ("chest",)),
    ("reverse_flye", ("shoulders",)),
    ("chest_press", ("chest",)),
    ("pullover", ("back",)),
    ("hamstring_curl", ("legs",)),
    ("leg_extension", ("legs",)),
    ("calf", ("legs",)),
    ("jump_squat", ("legs",)),
    ("side_lunge", ("legs",)),
    ("shoulder_flexion", ("shoulders",)),
    ("straight_leg_deadlift", ("legs",)),
    ("barbell_deadlift", ("legs", "back")),
    ("clean", ("legs", "back")),
    ("pull_through", ("legs",)),
    ("single_arm_cable_row_and_rotation", ("back", "core")),
    ("spine_stretch", ()),
    ("jump_rope", ()),
]

_CATEGORY: Dict[str, Tuple[str, ...]] = {
    "bench_press": ("chest",), "push_up": ("chest", "triceps"), "flye": ("chest",),
    "pull_up": ("back",), "row": ("back",), "lat_pulldown": ("back",),
    "shoulder_press": ("shoulders",), "lateral_raise": ("shoulders",),
    "curl": ("biceps",), "triceps_extension": ("triceps",),
    "squat": ("legs",), "lunge": ("legs",), "deadlift": ("legs", "back"), "calf_raise": ("legs",),
    "plyo": ("legs",), "leg_curl": ("legs",), "leg_press": ("legs",), "hip_raise": ("legs",),
    "core": ("core",), "plank": ("core",), "crunch": ("core",), "sit_up": ("core",),
    "leg_raise": ("core",), "chop": ("core",),
    "banded_exercises": ("shoulders",),
}


def muscle_groups(category: Optional[str], name: Optional[str] = None) -> Tuple[str, ...]:
    """Muscle groups credited for an exercise (name overrides first, then category).

    May return several (e.g. RING_DIP -> chest + triceps) or none (warm-up, mobility, unknown).
    Case-insensitive; accepts the raw Garmin category/name.
    """
    n = (name or "").strip().lower()
    c = (category or "").strip().lower()
    if n:
        for needle, groups in _NAME_RULES:
            if needle in n:
                return groups
    return _CATEGORY.get(c, ())


def is_warmup(category: Optional[str], name: Optional[str] = None) -> bool:
    return (category or "").strip().lower() == "warm_up" or (name or "").strip().lower() == "warm_up"


# ── alignment with FIT sets (analysis/comparison helper) ─────


def align_to_fit(exact: Sequence[Dict[str, Any]], fit: Sequence[Dict[str, Any]],
                 tol_sec: float = _TOL_SEC) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    """Pair each exact set with a FIT active set: nearest start time within ``tol_sec`` (each FIT set
    used once); sets without a time match fall back to the FIT set at the same order position if that
    one is still unused. Returns ``[(exact_row, fit_row_or_None), ...]`` in exact order."""
    used: set = set()
    pairs: List[Optional[int]] = [None] * len(exact)
    for i, e in enumerate(exact):
        t = e.get("start_time_utc")
        if t is None:
            continue
        best, best_d = None, None
        for j, f in enumerate(fit):
            if j in used or f.get("start_time") is None:
                continue
            d = abs((f["start_time"] - t).total_seconds())
            if d <= tol_sec and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            pairs[i] = best
            used.add(best)
    for i in range(len(exact)):
        if pairs[i] is None and i < len(fit) and i not in used:
            pairs[i] = i
            used.add(i)
    return [(e, fit[p] if p is not None else None) for e, p in zip(exact, pairs)]
