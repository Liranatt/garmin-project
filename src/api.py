"""
FastAPI backend contract for gps_presentation frontend integration.

Route handlers are defined here; shared utilities live in routes/helpers.py.
"""

from __future__ import annotations
import logging
import os
# Heroku provides DATABASE_URL; agent tools use POSTGRES_CONNECTION_STRING
if not os.getenv("POSTGRES_CONNECTION_STRING") and os.getenv("DATABASE_URL"):
    os.environ["POSTGRES_CONNECTION_STRING"] = os.getenv("DATABASE_URL")
import json
from datetime import date, datetime
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg2.pool

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import psycopg2.errors

from .routes.helpers import (
    _conn_str, _fetch_all, _fetch_one, _first_existing,
    _num, _text, _pick_row_value,
    _build_snapshot_payload, _build_history_rows,
    _workout_summary,
    _matches_sport, _sport_bucket, _pearson, _readiness_state,
    _parse_activity_date, _speed_to_kph,
)

from .routes import strength as _strength
from .routes import foods as _foods
from .routes import meals as _meals
from .routes import onboarding as _onboarding
from .routes import home as _home
from .routes import debriefs as _debriefs
from .routes import schedule as _schedule
from .routes import workouts as _workouts
from .routes import performance as _performance

try:
    from .pipeline.migrations import schema_audit
except ImportError:
    schema_audit = None

log = logging.getLogger("api")


# ─── DB connection pool lifecycle ──────────────────────────

@asynccontextmanager
async def _lifespan(application: FastAPI):
    """Startup: create DB pool.  Shutdown: close it."""
    # ── startup ──
    try:
        from .routes import helpers as _h
        cs = _conn_str()
        if not cs:
            log.warning("No DB connection string – pool not created")
        else:
            minconn = int(os.getenv("DB_POOL_MIN", "1"))
            maxconn = int(os.getenv("DB_POOL_MAX", "10"))
            _h._DB_POOL = psycopg2.pool.ThreadedConnectionPool(minconn, maxconn, cs)
            log.info("DB pool ready  (min=%s, max=%s)", minconn, maxconn)
            try:
                from .base_schema import ensure_nutrition_schema, ensure_onboarding_schema
                from .coach.debrief_schema import ensure_debrief_schema
                from .schedule.schema import ensure_schedule_schema
                from .coach.workout_schema import ensure_truth_view, ensure_workout_schema
                from .nutrition import db as _ndb
                with _ndb.cursor() as _cur:
                    ensure_nutrition_schema(_cur)
                    ensure_onboarding_schema(_cur)
                    ensure_debrief_schema(_cur)
                    ensure_schedule_schema(_cur)
                    ensure_workout_schema(_cur)
                    ensure_truth_view(_cur)   # the owner's logged sets win over Garmin's
            except Exception:
                log.exception("nutrition schema bootstrap failed")
    except Exception:
        log.exception("DB pool init failed – falling back to per-request connect")

    yield  # application runs here

    # ── shutdown ──
    try:
        from .routes import helpers as _h
        pool = getattr(_h, "_DB_POOL", None)
        if pool and not pool.closed:
            pool.closeall()
            log.info("DB pool closed")
    except Exception:
        pass


# ─── App setup ─────────────────────────────────────────────

try:
    # Newer FastAPI ships native OpenTelemetry hooks that crash with some opentelemetry-api
    # versions (get_logger signature mismatch -> every request 500s); we don't use them.
    app = FastAPI(title="Garmin Health API", version="1.0.0", lifespan=_lifespan,
                  telemetry={"tracing": False, "metrics": False, "logs": False})
except TypeError:  # older FastAPI without the `telemetry` argument
    app = FastAPI(title="Garmin Health API", version="1.0.0", lifespan=_lifespan)

_origin_env = os.getenv("FRONTEND_ORIGINS", "")
_origins = [o.strip() for o in _origin_env.split(",") if o.strip()] or [
    "https://liranattar.dev",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


app.include_router(_foods.router)  # before meals: POST /meals/quick
app.include_router(_meals.router)
app.include_router(_onboarding.router)
app.include_router(_home.router)
app.include_router(_debriefs.router)
app.include_router(_schedule.router)
app.include_router(_schedule.feed_router)  # /cal/<secret>.ics, served by Caddy without the site password
app.include_router(_workouts.router)
app.include_router(_performance.router)

# Local convenience: serve the dashboard at /ui/ so one address works without
# Caddy (on the server Caddy serves web/ and proxies /api).
_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if _WEB_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/ui", StaticFiles(directory=str(_WEB_DIR), html=True), name="ui")


# ─── Routes ────────────────────────────────────────────────

@app.get("/")
def root() -> Dict[str, Any]:
    return {"service": "garmin-health-api", "status": "ok"}


@app.get("/health-check")
def health_check() -> JSONResponse:
    try:
        _fetch_one("SELECT 1 AS ok")
        return JSONResponse({"status": "Online", "message": "Online"})
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "status": "Waking up",
                "message": f"Service starting or DB unavailable: {e}",
            },
        )


@app.get("/api/v1/snapshot/latest")
def snapshot_latest() -> Dict[str, Any]:
    try:
        date_col = _first_existing("daily_metrics", ["date", "created_at"])
        if not date_col:
            return {"snapshot": {}, "data": {}}

        field_map = {
            "date": date_col,
            "rhr": _first_existing("daily_metrics", ["resting_hr"]),
            "hrv": _first_existing("daily_metrics", ["hrv_last_night", "tr_hrv_weekly_avg", "hrv_weekly_avg"]),
            "sleep": _first_existing("daily_metrics", ["sleep_score"]),
            "battery": _first_existing("daily_metrics", ["bb_peak", "bb_charged", "bb_low"]),
            "stress": _first_existing("daily_metrics", ["stress_level", "avg_stress_level"]),
            "load": _first_existing("daily_metrics", ["tr_acute_load", "daily_load_acute", "bb_drained"]),
            "readiness": _first_existing("daily_metrics", ["training_readiness", "readiness"]),
            "steps": _first_existing("daily_metrics", ["total_steps", "steps"]),
        }

        select_cols = [c for c in field_map.values() if c]
        row = _fetch_one(
            f"""
            SELECT {", ".join(dict.fromkeys(select_cols))}
            FROM daily_metrics
            ORDER BY {date_col} DESC
            LIMIT 1
            """
        )
        if not row:
            return {"snapshot": {}, "data": {}}

        snapshot = _build_snapshot_payload(row, field_map)
        out = {"snapshot": snapshot, "data": snapshot}
        out.update(snapshot)
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/metrics/history")
def metrics_history(days: int = Query(default=60, ge=1, le=3650)) -> Dict[str, Any]:
    try:
        date_col = _first_existing("daily_metrics", ["date", "created_at"])
        if not date_col:
            return {"data": [], "history": []}

        field_map = {
            "date": date_col,
            "rhr": _first_existing("daily_metrics", ["resting_hr"]),
            "hrv": _first_existing("daily_metrics", ["hrv_last_night", "tr_hrv_weekly_avg", "hrv_weekly_avg"]),
            "sleep": _first_existing("daily_metrics", ["sleep_score"]),
            "stress": _first_existing("daily_metrics", ["stress_level", "avg_stress_level"]),
            "battery": _first_existing("daily_metrics", ["bb_peak", "bb_charged", "bb_low"]),
            "load": _first_existing("daily_metrics", ["daily_load_acute", "tr_acute_load", "bb_drained"]),
            "readiness": _first_existing("daily_metrics", ["training_readiness", "readiness"]),
            "weight": _first_existing("daily_metrics", ["weight_kg"]),
            "steps": _first_existing("daily_metrics", ["total_steps", "steps"]),
        }
        select_cols = [c for c in field_map.values() if c]
        rows = _fetch_all(
            f"""
            SELECT {", ".join(dict.fromkeys(select_cols))}
            FROM daily_metrics
            WHERE {date_col} >= CURRENT_DATE - (%s * INTERVAL '1 day')
            ORDER BY {date_col} ASC
            """,
            (days,),
        )
        items = _build_history_rows(rows, field_map)
        return {"data": items, "history": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/workouts/progress")
def workouts_progress(
    days: int = Query(default=30, ge=1, le=3650),
    sport: str = Query(default="all"),
) -> Dict[str, Any]:
    try:
        date_col = _first_existing("activities", ["date", "start_time_local", "start_time_gmt"])
        if not date_col:
            return {
                "data": [],
                "summary": {
                    "activity_types": [],
                    "strength_proxy_trend": {"note": "No activities date column found."},
                },
            }

        date_expr = "date" if date_col == "date" else f"({date_col})::timestamp::date"
        selected = {
            "date_raw": date_col,
            "activity_name": _first_existing("activities", ["activity_name"]),
            "activity_type": _first_existing("activities", ["activity_type", "sport_type"]),
            "duration_sec": _first_existing("activities", ["duration_sec", "elapsed_duration_sec", "moving_duration_sec"]),
            "distance_m": _first_existing("activities", ["distance_m"]),
            "average_hr": _first_existing("activities", ["average_hr", "avg_hr"]),
            "average_speed": _first_existing("activities", ["average_speed", "avg_speed"]),
            "avg_cadence": _first_existing("activities", ["avg_cadence"]),
            "training_load": _first_existing("activities", ["training_load"]),
        }

        select_parts = [f"{date_expr} AS workout_date"]
        for alias, col in selected.items():
            if col:
                select_parts.append(f"{col} AS {alias}")

        rows = _fetch_all(
            f"""
            SELECT {", ".join(select_parts)}
            FROM activities
            WHERE {date_expr} >= CURRENT_DATE - (%s * INTERVAL '1 day')
            ORDER BY workout_date ASC
            """,
            (days,),
        )

        items: List[Dict[str, Any]] = []
        for row in rows:
            duration_sec = _num(row.get("duration_sec"))
            distance_m = _num(row.get("distance_m"))
            duration_min = round(duration_sec / 60.0, 2) if duration_sec is not None else None
            distance_km = round(distance_m / 1000.0, 3) if distance_m is not None else None
            speed_kph = _speed_to_kph(row.get("average_speed"))
            avg_hr = _num(row.get("average_hr"))
            avg_cadence = _num(row.get("avg_cadence"))
            training_load = _num(row.get("training_load"))
            when = _parse_activity_date(row.get("workout_date"))
            activity_name = row.get("activity_name")
            activity_type = row.get("activity_type")

            item = {
                "date": when,
                "timestamp": when,
                "activity_name": activity_name,
                "activityName": activity_name,
                "activity_type": activity_type,
                "activityType": activity_type,
                "sport_type": activity_type,
                "sportType": activity_type,
                "duration_min": duration_min,
                "durationMin": duration_min,
                "duration_sec": duration_sec,
                "durationSec": duration_sec,
                "distance_km": distance_km,
                "distanceKm": distance_km,
                "distance_m": distance_m,
                "distanceM": distance_m,
                "average_hr": avg_hr,
                "avg_hr": avg_hr,
                "avgHr": avg_hr,
                "speed_kph": speed_kph,
                "speedKph": speed_kph,
                "avg_cadence": avg_cadence,
                "avgCadence": avg_cadence,
                "cadence": avg_cadence,
                "training_load": training_load,
                "trainingLoad": training_load,
            }
            items.append(item)

        filtered = [r for r in items if _matches_sport(_text(r.get("activity_type")), sport)]
        summary = _workout_summary(filtered)
        return {"data": filtered, "summary": summary, "selected_sport": sport}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/strength/sessions")
def strength_sessions(days: int = Query(default=90, ge=1, le=3650)) -> Dict[str, Any]:
    """Strength sessions (newest first) with a per-exercise summary (exact post-edit sets + FIT HR)."""
    try:
        sessions = _strength.build_sessions(_strength.working_set_rows(days))
        summary = {
            "sessions": len(sessions),
            "total_sets": sum(s["total_sets"] for s in sessions),
            "total_volume_kg": round(sum(s["total_volume_kg"] or 0 for s in sessions), 1),
        }
        return {"data": sessions, "summary": summary, "days": days}
    except psycopg2.errors.UndefinedTable:
        return {"data": [], "summary": {"sessions": 0, "total_sets": 0, "total_volume_kg": 0}, "days": days}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/strength/sets")
def strength_sets(activity_id: int = Query(...)) -> Dict[str, Any]:
    """All sets of one activity in order (exact label/reps/weight + FIT HR/rest); rest/recovery are columns."""
    try:
        rows = _strength.activity_set_rows(activity_id)
        return {"data": rows, "activity_id": activity_id, "count": len(rows)}
    except psycopg2.errors.UndefinedTable:
        return {"data": [], "activity_id": activity_id, "count": 0}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/strength/progress")
def strength_progress(
    exercise: str = Query(..., min_length=1),
    days: int = Query(default=180, ge=1, le=3650),
) -> Dict[str, Any]:
    """Per-session progression (top set weight, best est. 1RM, volume) for one exercise."""
    try:
        items = _strength.build_progress(_strength.working_set_rows(days, exercise))
        return {"data": items, "exercise": exercise, "days": days}
    except psycopg2.errors.UndefinedTable:
        return {"data": [], "exercise": exercise, "days": days}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/cross-effects")
def analytics_cross_effects(days: int = Query(default=90, ge=14, le=3650)) -> Dict[str, Any]:
    """Cross-activity effect estimates (Pearson + readiness-state transitions)."""
    try:
        act_date_col = _first_existing("activities", ["date", "start_time_local", "start_time_gmt"])
        dm_date_col = _first_existing("daily_metrics", ["date", "created_at"])
        if not act_date_col or not dm_date_col:
            return {"pearson_effects": [], "markov_effects": [], "summary": "Missing required date columns."}

        act_load_col = _first_existing("activities", ["training_load"])
        act_duration_col = _first_existing("activities", ["duration_sec", "elapsed_duration_sec", "moving_duration_sec"])
        act_type_col = _first_existing("activities", ["activity_type", "sport_type"])
        dm_cols = {
            "readiness": _first_existing("daily_metrics", ["training_readiness", "readiness"]),
            "sleep": _first_existing("daily_metrics", ["sleep_score"]),
            "stress": _first_existing("daily_metrics", ["stress_level", "avg_stress_level"]),
            "hrv": _first_existing("daily_metrics", ["hrv_last_night", "tr_hrv_weekly_avg", "hrv_weekly_avg"]),
            "rhr": _first_existing("daily_metrics", ["resting_hr"]),
        }
        if not act_type_col:
            return {"pearson_effects": [], "markov_effects": [], "summary": "Activity type column missing."}

        act_date_expr = "date" if act_date_col == "date" else f"({act_date_col})::timestamp::date"
        act_select = [f"{act_date_expr} AS d", f"{act_type_col} AS activity_type"]
        if act_load_col:
            act_select.append(f"{act_load_col} AS training_load")
        if act_duration_col:
            act_select.append(f"{act_duration_col} AS duration_sec")
        act_rows = _fetch_all(
            f"""
            SELECT {", ".join(act_select)}
            FROM activities
            WHERE {act_date_expr} >= CURRENT_DATE - (%s * INTERVAL '1 day')
            """,
            (days + 2,),
        )

        dm_select = [f"{dm_date_col} AS d"]
        for alias, col in dm_cols.items():
            if col:
                dm_select.append(f"{col} AS {alias}")
        dm_rows = _fetch_all(
            f"""
            SELECT {", ".join(dm_select)}
            FROM daily_metrics
            WHERE {dm_date_col} >= CURRENT_DATE - (%s * INTERVAL '1 day')
            ORDER BY {dm_date_col} ASC
            """,
            (days + 2,),
        )

        # Aggregate activity stimulus per day and sport bucket.
        stimulus_by_day: Dict[str, Dict[str, float]] = {}
        for row in act_rows:
            day = _parse_activity_date(row.get("d"))
            if not day:
                continue
            bucket = _sport_bucket(_text(row.get("activity_type")))
            load = _num(row.get("training_load"))
            if load is None:
                duration = _num(row.get("duration_sec"))
                load = (duration / 60.0) if duration is not None else None
            if load is None:
                continue
            stimulus_by_day.setdefault(day, {})
            stimulus_by_day[day][bucket] = stimulus_by_day[day].get(bucket, 0.0) + float(load)

        # Build daily_metrics lookup
        dm_by_day: Dict[str, Dict[str, Any]] = {}
        for row in dm_rows:
            day = _parse_activity_date(row.get("d"))
            if day:
                dm_by_day[day] = row

        sorted_days = sorted(dm_by_day.keys())

        # Pearson effects: for each sport bucket, correlate stimulus with next-day outcomes
        sport_buckets = sorted({b for stim in stimulus_by_day.values() for b in stim})
        pearson_effects: List[Dict[str, Any]] = []
        for bucket in sport_buckets:
            for outcome_key in ("readiness", "sleep", "stress", "hrv", "rhr"):
                xs: List[float] = []
                ys: List[float] = []
                for i, day in enumerate(sorted_days[:-1]):
                    next_day = sorted_days[i + 1]
                    stim = (stimulus_by_day.get(day) or {}).get(bucket)
                    if stim is None:
                        continue
                    outcome = _num((dm_by_day.get(next_day) or {}).get(outcome_key))
                    if outcome is None:
                        continue
                    xs.append(stim)
                    ys.append(outcome)
                r = _pearson(xs, ys)
                if r is not None:
                    pearson_effects.append({
                        "sport": bucket,
                        "outcome": outcome_key,
                        "r": round(r, 3),
                        "n": len(xs),
                        "interpretation": (
                            "strong" if abs(r) > 0.7 else
                            "moderate" if abs(r) > 0.4 else
                            "weak" if abs(r) > 0.2 else "negligible"
                        ),
                    })

        # Markov effects: readiness state transitions after each sport
        markov_effects: List[Dict[str, Any]] = []
        readiness_key = "readiness"
        for bucket in sport_buckets:
            transitions: Dict[str, Dict[str, int]] = {}
            for i, day in enumerate(sorted_days[:-1]):
                next_day = sorted_days[i + 1]
                stim = (stimulus_by_day.get(day) or {}).get(bucket)
                if stim is None:
                    continue
                state_today = _readiness_state((dm_by_day.get(day) or {}).get(readiness_key))
                state_tomorrow = _readiness_state((dm_by_day.get(next_day) or {}).get(readiness_key))
                if state_today is None or state_tomorrow is None:
                    continue
                transitions.setdefault(state_today, {})
                transitions[state_today][state_tomorrow] = transitions[state_today].get(state_tomorrow, 0) + 1

            if transitions:
                markov_effects.append({
                    "sport": bucket,
                    "transitions": transitions,
                    "total_observations": sum(
                        sum(to_counts.values())
                        for to_counts in transitions.values()
                    ),
                })

        summary_parts = []
        for pe in sorted(pearson_effects, key=lambda x: abs(x["r"]), reverse=True)[:5]:
            summary_parts.append(
                f"{pe['sport']} → next-day {pe['outcome']}: r={pe['r']:.2f} ({pe['interpretation']}, n={pe['n']})"
            )
        cross_summary = "; ".join(summary_parts) if summary_parts else "Not enough cross-effect data yet."

        return {
            "pearson_effects": pearson_effects,
            "markov_effects": markov_effects,
            "summary": cross_summary,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/admin/migration-audit")
def migration_audit() -> Dict[str, Any]:
    if schema_audit is None:
        raise HTTPException(status_code=500, detail="migration module not available")
    try:
        return schema_audit(_conn_str())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
