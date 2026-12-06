"""Running debrief from the FIT file: the laps the athlete pressed on the watch, and where the pace broke.

``analyse_run`` is pure (lap and record dicts with fitparse field names) so it is tested without a FIT
file. ``run_laps_for_activity`` reads ``data/raw/fit/<id>.fit`` and never raises: a missing or broken file
gives ``None`` and the debrief simply has no laps.

A run is described by what it shows now; nothing here compares with older runs.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

log = logging.getLogger("coach.run_laps")

TINY_LAP_M = 150.0
TINY_LAP_S = 40.0
ROLLING_S = 10.0           # window for the rolling speed
SLOW_FRACTION = 0.8        # slowdown = rolling speed below this share of the lap's average speed
SLOW_MIN_S = 5.0           # ... for at least this long
START_EDGE_M = 300.0       # ignore the start (getting up to speed) ...
END_EDGE_M = 100.0         # ... and the last stretch of the run
AFTER_MANUAL_S = 30.0      # a lap the athlete pressed starts a planned pace change: skip its first seconds
MAX_SLOWDOWNS = 3
STOPPED_MS = 0.3           # below this speed there is no meaningful pace


def _f(v: Any) -> Optional[float]:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _ts(v: Any) -> Optional[float]:
    if isinstance(v, datetime):
        return v.timestamp()
    return _f(v)


def pace_str(sec_per_km: Optional[float]) -> Optional[str]:
    if sec_per_km is None or sec_per_km <= 0:
        return None
    s = int(round(sec_per_km))
    return f"{s // 60}:{s % 60:02d}"


def time_str(seconds: Optional[float]) -> Optional[str]:
    if seconds is None or seconds < 0:
        return None
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"


def _lap_speed(lap: Dict[str, Any]) -> Optional[float]:
    v = _f(lap.get("enhanced_avg_speed")) or _f(lap.get("avg_speed"))
    if v:
        return v
    d, t = _f(lap.get("total_distance")), _f(lap.get("total_timer_time"))
    return d / t if d and t else None


def _build_laps(laps: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Optional[float]]]:
    out, speeds = [], []
    for i, lap in enumerate(laps, start=1):
        dist, secs = _f(lap.get("total_distance")) or 0.0, _f(lap.get("total_timer_time")) or 0.0
        speed = _lap_speed(lap)
        cad = None
        if lap.get("avg_running_cadence") is not None:
            cad = round((float(lap["avg_running_cadence"]) + float(lap.get("avg_fractional_cadence") or 0)) * 2)
        power = _f(lap.get("avg_power"))
        asc, desc = _f(lap.get("total_ascent")), _f(lap.get("total_descent"))
        out.append({
            "n": i,
            "distance_km": round(dist / 1000.0, 2),
            "time_str": time_str(secs),
            "pace_str": pace_str(1000.0 / speed) if speed else None,
            "ascent_m": None if asc is None else round(asc),
            "descent_m": None if desc is None else round(desc),
            "power_w": None if power is None else round(power),
            "cadence_spm": cad,
            "trigger": None if lap.get("lap_trigger") is None else str(lap["lap_trigger"]),
            "tiny": dist < TINY_LAP_M or secs < TINY_LAP_S,
        })
        speeds.append(speed)
    return out, speeds


def _slowdowns(laps: Sequence[Dict[str, Any]], built: List[Dict[str, Any]], speeds: List[Optional[float]],
               records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pts: List[Tuple[float, float, float]] = []  # (t, distance, speed)
    for r in records:
        t, d = _ts(r.get("timestamp")), _f(r.get("distance"))
        v = _f(r.get("enhanced_speed"))
        if v is None:
            v = _f(r.get("speed"))
        if t is not None and d is not None and v is not None:
            pts.append((t, d, v))
    if len(pts) < 3 or not laps:
        return []
    pts.sort(key=lambda p: p[0])
    total = pts[-1][1]
    dts = sorted(b[0] - a[0] for a, b in zip(pts, pts[1:]) if b[0] > a[0])
    step = dts[len(dts) // 2] if dts else 1.0

    # lap boundaries by cumulative distance
    bounds, acc = [], 0.0
    for lap in laps:
        acc += _f(lap.get("total_distance")) or 0.0
        bounds.append(acc)

    def lap_index(dist: float) -> int:
        for i, end in enumerate(bounds):
            if dist < end:
                return i
        return len(bounds) - 1

    events: List[Dict[str, Any]] = []
    cur: List[Tuple[int, float]] = []  # (point index, rolling speed)

    def close() -> None:
        if not cur:
            return
        t0, t1 = pts[cur[0][0]][0], pts[cur[-1][0]][0]
        secs = t1 - t0 + step
        if secs >= SLOW_MIN_S:
            slowest = min(v for _, v in cur)  # the slowest 10-second pace inside the stretch
            stopped = slowest < STOPPED_MS
            events.append({"at_km": round(pts[cur[0][0]][1] / 1000.0, 2), "seconds": int(round(secs)),
                           "pace_str": None if stopped else pace_str(1000.0 / slowest), "stopped": stopped})
        cur.clear()

    lo = 0
    lap_start_t: Dict[int, float] = {}
    for k, (t, d, _) in enumerate(pts):
        while pts[lo][0] <= t - ROLLING_S:
            lo += 1
        window = pts[lo:k + 1]
        rolling = sum(p[2] for p in window) / len(window)
        li = lap_index(d)
        lap_start_t.setdefault(li, t)
        after_manual = (li > 0 and str(laps[li - 1].get("lap_trigger")) == "manual"
                        and t - lap_start_t[li] < AFTER_MANUAL_S)
        avg = speeds[li] if li < len(speeds) else None
        slow = (avg is not None and not built[li]["tiny"] and not after_manual
                and START_EDGE_M <= d <= total - END_EDGE_M and rolling < SLOW_FRACTION * avg)
        if slow:
            cur.append((k, rolling))
        else:
            close()
    close()
    keep = sorted(events, key=lambda e: -e["seconds"])[:MAX_SLOWDOWNS]
    return sorted(keep, key=lambda e: e["at_km"])


def analyse_run(laps: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-lap table, slowdowns and fastest/slowest lap.

    ``fastest_lap`` / ``slowest_lap`` are 0-based indices into ``laps`` (non-tiny laps only; None when
    there are fewer than two of them, where "fastest" would mean nothing).
    """
    built, speeds = _build_laps(laps)
    real = [i for i, l in enumerate(built) if not l["tiny"] and speeds[i]]
    fastest = max(real, key=lambda i: speeds[i]) if len(real) >= 2 else None
    slowest = min(real, key=lambda i: speeds[i]) if len(real) >= 2 else None
    return {"laps": built, "slowdowns": _slowdowns(laps, built, speeds, records),
            "fastest_lap": fastest, "slowest_lap": slowest}


def read_fit(path: Union[str, Path]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from fitparse import FitFile
    ff = FitFile(str(path))
    laps = [m.get_values() for m in ff.get_messages("lap")]
    records = [m.get_values() for m in ff.get_messages("record")]
    return laps, records


def run_laps_for_activity(activity_id: Union[int, str], fit_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Lap analysis for an activity's FIT file, or None when there is no usable file."""
    try:
        try:
            from .. import fit_activity
        except ImportError:  # pragma: no cover
            import fit_activity
        path = fit_activity.fit_path(activity_id, fit_dir)
        if not path.exists() or path.stat().st_size == 0:
            return None
        laps, records = read_fit(path)
        if not laps:
            return None
        return analyse_run(laps, records)
    except Exception as e:  # never fail the debrief because of the FIT
        log.warning("run laps for %s unavailable: %s", activity_id, e)
        return None
