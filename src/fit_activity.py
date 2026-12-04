"""
FIT activity download + strength-set parsing
============================================
The Garmin Personal API exposes no per-set JSON, but
``GET /download-service/files/activity/{id}`` returns a zip holding the
original ``<id>_ACTIVITY.fit``.  This module

* downloads / caches that file under ``data/raw/fit/<activity_id>.fit``;
* parses the FIT ``set`` messages (strength training) into per-set rows,
  joins them with the 1 Hz ``record`` heart-rate stream, and derives
  session-level aggregates (volume, working sets, top set, est. 1RM).

Exercise names are decoded with the FIT SDK profile bundled in ``fitparse``
(``exercise_category`` + per-category ``*_exercise_name`` enums), plus the
small ``_EXTRA_*`` tables below for codes newer than that profile.
"""
from __future__ import annotations

import io
import logging
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

log = logging.getLogger("fit_activity")

DEFAULT_FIT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "fit"
DOWNLOAD_PATH = "/download-service/files/activity/{activity_id}"
UNKNOWN_CATEGORY = 65534
MAX_FIT_BYTES = 64 * 1024 * 1024  # sanity bound for downloaded / unzipped payloads

# Codes missing from the bundled FIT profile (filled from observed data).
_EXTRA_CATEGORIES: Dict[int, str] = {}
_EXTRA_EXERCISES: Dict[int, Dict[int, str]] = {}


# ═══════════════════════════════════════════════════════════════
# Name decoding
# ═══════════════════════════════════════════════════════════════
def _profile_types() -> Dict[str, Any]:
    from fitparse.profile import FIELD_TYPES  # lazy import
    return FIELD_TYPES


def category_name(code: Optional[int]) -> Optional[str]:
    """FIT SDK ``exercise_category`` name for ``code`` (None -> None, 65534 -> 'unknown')."""
    if code is None:
        return None
    if code == UNKNOWN_CATEGORY:
        return "unknown"
    if code in _EXTRA_CATEGORIES:
        return _EXTRA_CATEGORIES[code]
    try:
        name = _profile_types()["exercise_category"].values.get(code)
    except Exception:  # pragma: no cover - fitparse missing/odd profile
        name = None
    return name or f"category_{code}"


def exercise_name(category: Optional[int], subtype: Optional[int]) -> Optional[str]:
    """Per-category exercise name (e.g. category 'squat', subtype 26 -> 'goblet_squat')."""
    if category is None or category == UNKNOWN_CATEGORY:
        return None
    cat = category_name(category)
    if subtype is None:
        return None
    extra = _EXTRA_EXERCISES.get(category, {})
    if subtype in extra:
        return extra[subtype]
    try:
        enum = _profile_types().get(f"{cat}_exercise_name")
        name = enum.values.get(subtype) if enum is not None else None
    except Exception:  # pragma: no cover
        name = None
    return name or f"{cat}_{subtype}"


def display_exercise(row: Dict[str, Any]) -> str:
    """Human label for a set row: exercise name, else category, else 'unknown'."""
    return row.get("exercise_name") or row.get("category_name") or "unknown"


# ═══════════════════════════════════════════════════════════════
# Download / cache
# ═══════════════════════════════════════════════════════════════
def extract_fit_bytes(payload: bytes) -> bytes:
    """Return raw FIT bytes from a download body (zip archive or bare FIT)."""
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            members = [i for i in zf.infolist() if i.filename.lower().endswith(".fit") and not i.is_dir()]
            if not members:
                raise ValueError("zip archive contains no .fit file")
            info = members[0]
            if info.file_size > MAX_FIT_BYTES:
                raise ValueError("FIT file in archive is unreasonably large")
            return zf.read(info)  # read in memory; the member name is never used as a path
    if payload[8:12] != b".FIT":
        raise ValueError("payload is neither a zip archive nor a FIT file")
    return payload


def fit_path(activity_id: Union[int, str], fit_dir: Optional[Path] = None) -> Path:
    return Path(fit_dir or DEFAULT_FIT_DIR) / f"{int(activity_id)}.fit"


def download_fit(api: Any, activity_id: Union[int, str], fit_dir: Optional[Path] = None,
                 force: bool = False) -> Path:
    """Ensure ``<fit_dir>/<activity_id>.fit`` exists (download+unzip when missing)."""
    path = fit_path(activity_id, fit_dir)
    if path.exists() and path.stat().st_size > 0 and not force:
        return path
    body = api.get_bytes(DOWNLOAD_PATH.format(activity_id=int(activity_id)))
    if not body:
        raise ValueError(f"empty FIT download for activity {activity_id}")
    if len(body) > MAX_FIT_BYTES:
        raise ValueError("FIT download is unreasonably large")
    data = extract_fit_bytes(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".fit.part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


# ═══════════════════════════════════════════════════════════════
# Parsing
# ═══════════════════════════════════════════════════════════════
def _as_tuple(v: Any) -> tuple:
    if v is None:
        return ()
    if isinstance(v, (tuple, list)):
        return tuple(v)
    return (v,)


def _as_int(v: Any) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _hr_series(records: Iterable[Any]) -> List[tuple]:
    """Sorted [(timestamp, hr)] from FIT ``record`` message value dicts."""
    out = []
    for r in records:
        ts, hr = r.get("timestamp"), r.get("heart_rate")
        if isinstance(ts, datetime) and isinstance(hr, (int, float)) and hr > 0:
            out.append((ts, int(hr)))
    out.sort(key=lambda x: x[0])
    return out


def _hr_stats(series: Sequence[tuple], start: datetime, end: datetime) -> Dict[str, Any]:
    window = [hr for ts, hr in series if start <= ts <= end]
    if not window:
        return {"hr_avg": None, "hr_max": None, "hr_min": None, "hr_end": None}
    # HR "at set end": last sample at or before the end (within 5 s), else last in window
    return {
        "hr_avg": round(sum(window) / len(window), 1),
        "hr_max": max(window),
        "hr_min": min(window),
        "hr_end": window[-1],
    }


def epley_1rm(weight_kg: Optional[float], reps: Optional[int]) -> Optional[float]:
    """Epley estimated 1RM; only for loaded sets with 1 <= reps <= 12."""
    if not weight_kg or weight_kg <= 0 or reps is None or not (1 <= reps <= 12):
        return None
    if reps == 1:
        return round(float(weight_kg), 1)
    return round(float(weight_kg) * (1 + reps / 30.0), 1)


def build_sets(set_msgs: Sequence[Dict[str, Any]], record_msgs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn raw FIT ``set`` / ``record`` value dicts into per-set rows (pure function)."""
    series = _hr_series(record_msgs)
    rows: List[Dict[str, Any]] = []
    ordered = sorted(
        enumerate(set_msgs),
        key=lambda iv: (iv[1].get("message_index") if _as_int(iv[1].get("message_index")) is not None else iv[0]),
    )
    for pos, (_, m) in enumerate(ordered):
        idx = _as_int(m.get("message_index"))
        idx = idx if idx is not None else pos
        set_type = m.get("set_type") if isinstance(m.get("set_type"), str) else ("rest" if m.get("set_type") == 0 else "active")
        start = m.get("start_time") if isinstance(m.get("start_time"), datetime) else m.get("timestamp")
        dur = m.get("duration")
        dur = float(dur) if isinstance(dur, (int, float)) else None
        cats = _as_tuple(m.get("category"))
        subs = _as_tuple(m.get("category_subtype"))
        cat = _as_int(cats[0]) if cats else None
        sub = _as_int(subs[0]) if subs else None
        reps = _as_int(m.get("repetitions"))
        w = m.get("weight")
        w = round(float(w), 2) if isinstance(w, (int, float)) else None
        candidates = []
        for i, c in enumerate(cats):
            if c is None:
                continue
            s = _as_int(subs[i]) if i < len(subs) else None
            candidates.append({"category": c, "category_name": category_name(c), "subtype": s,
                               "exercise_name": exercise_name(c, s)})
        hr = {"hr_avg": None, "hr_max": None, "hr_min": None, "hr_end": None}
        recovery = None
        if isinstance(start, datetime) and dur is not None:
            end = start + timedelta(seconds=dur)
            hr = _hr_stats(series, start, end)
            if set_type == "rest" and hr["hr_max"] is not None:
                first = next((h for ts, h in series if start <= ts <= end), None)
                recovery = first - hr["hr_min"] if first is not None else None
        active = set_type == "active"
        rows.append({
            "set_index": idx,
            "set_type": set_type,
            "start_time": start if isinstance(start, datetime) else None,
            "duration_sec": dur,
            "reps": reps,
            "weight_kg": w,
            "category_code": cat,
            "category_name": category_name(cat),
            "subtype_code": sub,
            "exercise_name": exercise_name(cat, sub),
            "candidates": candidates,
            **hr,
            "hr_recovery": recovery,
            "volume_kg": round(reps * w, 1) if active and reps and w and w > 0 else None,
            "est_1rm_kg": epley_1rm(w, reps) if active else None,
        })
    return rows


def parse_fit_sets(source: Union[str, Path, bytes]) -> List[Dict[str, Any]]:
    """Parse a FIT file (path or bytes) into per-set rows; [] when it has no ``set`` messages."""
    from fitparse import FitFile
    ff = FitFile(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source))
    set_msgs = [m.get_values() for m in ff.get_messages("set")]
    if not set_msgs:
        return []
    rec_msgs = [m.get_values() for m in ff.get_messages("record")]
    return build_sets(set_msgs, rec_msgs)


def summarize_session(sets: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Session aggregates: total volume, working sets, top set / best 1RM per exercise."""
    working = [s for s in sets if s.get("set_type") == "active" and (s.get("reps") or 0) > 0]
    per_ex: Dict[str, Dict[str, Any]] = {}
    for s in working:
        ex = per_ex.setdefault(display_exercise(s), {"sets": 0, "reps": 0, "volume_kg": 0.0,
                                                    "top_set": None, "best_est_1rm_kg": None, "_hr": []})
        ex["sets"] += 1
        ex["reps"] += s["reps"]
        ex["volume_kg"] += s.get("volume_kg") or 0.0
        if s.get("hr_avg") is not None:
            ex["_hr"].append(s["hr_avg"])
        w = s.get("weight_kg")
        top = ex["top_set"]
        if top is None or (w or 0, s["reps"]) > (top["weight_kg"] or 0, top["reps"]):
            ex["top_set"] = {"weight_kg": w, "reps": s["reps"], "set_index": s["set_index"]}
        e = s.get("est_1rm_kg")
        if e is not None and (ex["best_est_1rm_kg"] is None or e > ex["best_est_1rm_kg"]):
            ex["best_est_1rm_kg"] = e
    exercises = {}
    for name, ex in per_ex.items():
        hr = ex.pop("_hr")
        ex["volume_kg"] = round(ex["volume_kg"], 1)
        ex["avg_hr"] = round(sum(hr) / len(hr), 1) if hr else None
        exercises[name] = ex
    return {
        "total_sets": len(working),
        "total_reps": sum(s["reps"] for s in working),
        "total_volume_kg": round(sum(s.get("volume_kg") or 0.0 for s in working), 1),
        "exercises": exercises,
    }


def fetch_strength_sets(api: Any, activity_id: Union[int, str],
                        fit_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Download (cached) + parse one activity's sets; each row gets ``activity_id``."""
    path = download_fit(api, activity_id, fit_dir)
    rows = parse_fit_sets(path)
    for r in rows:
        r["activity_id"] = int(activity_id)
    return rows
