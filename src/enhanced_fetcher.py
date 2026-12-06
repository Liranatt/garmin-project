"""
Enhanced Garmin Data Fetcher
============================
Fetches Garmin data through the official Garmin **Personal API**
(see ``garmin_personal_api.py``) and stores it either

* in PostgreSQL (when ``POSTGRES_CONNECTION_STRING`` / ``DATABASE_URL`` is set), or
* locally under ``data/`` (``daily_metrics.csv``, ``activities.csv`` and raw
  JSON under ``data/raw/<source>/``) when no DB is configured or ``local=True``.
"""
import json
import logging
import os
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

try:
    from .garmin_personal_api import (
        GarminAPIError, GarminAuthError, GarminNotAvailable, GarminPersonalAPI, date_chunks,
    )
except ImportError:
    from garmin_personal_api import (
        GarminAPIError, GarminAuthError, GarminNotAvailable, GarminPersonalAPI, date_chunks,
    )

try:
    from .db_utils import get_conn_str
except ImportError:
    from db_utils import get_conn_str

try:
    from . import fit_activity
except ImportError:
    import fit_activity
try:
    from . import strength_summary
except ImportError:
    import strength_summary

load_dotenv()
log = logging.getLogger("enhanced_fetcher")

# ═══════════════════════════════════════════════════════════════
# CONSTANTS & CONFIG
# ═══════════════════════════════════════════════════════════════
DAILY_COLS = [
    "date", "resting_hr", "max_hr", "min_hr", "hrv_last_night", "hrv_5min_high",
    "hrv_weekly_avg", "hrv_status", "stress_level", "rest_stress_sec",
    "low_stress_sec", "medium_stress_sec", "high_stress_sec", "sleep_seconds",
    "deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec", "awake_sleep_sec",
    "sleep_score", "sleep_score_qualifier", "avg_respiration", "lowest_respiration",
    "highest_respiration", "avg_sleep_stress", "awake_count", "sleep_start_local",
    "sleep_end_local", "body_battery_change", "resting_hr_sleep", "skin_temp_deviation",
    "sleep_need_baseline_min", "sleep_need_actual_min", "deep_sleep_pct",
    "light_sleep_pct", "rem_sleep_pct", "total_steps", "total_distance_m",
    "step_goal", "bb_charged", "bb_drained", "bb_peak", "bb_low",
    "moderate_intensity_min", "vigorous_intensity_min", "intensity_goal",
    "training_readiness", "tr_sleep_score", "tr_sleep_score_pct", "tr_recovery_time",
    "tr_recovery_pct", "tr_hrv_weekly_avg", "tr_hrv_pct", "tr_stress_history_pct",
    "tr_acwr_pct", "tr_sleep_history_pct", "tr_acute_load", "tr_level",
    "weight_grams", "weight_kg", "hydration_goal_ml", "hydration_value_ml", "sweat_loss_ml",
    "kcal_total", "kcal_resting", "kcal_active",
]

def _int_or_none(v: Any) -> Optional[int]:
    try:
        return None if v is None else int(round(float(v)))
    except (TypeError, ValueError):
        return None


ACTIVITY_COLS = [
    "activity_id", "date", "start_time_local", "name", "type_key", "duration", "elapsed_duration",
    "distance", "calories", "average_hr", "max_hr", "steps", "aerobic_te", "anaerobic_te",
    "training_load", "moderate_intensity_min", "vigorous_intensity_min", "bb_difference",
    "total_sets", "total_reps", "elevation_gain", "avg_speed", "hr_zone_1_sec", "hr_zone_2_sec",
    "hr_zone_3_sec", "hr_zone_4_sec", "hr_zone_5_sec", "water_estimated_ml",
]

# fetcher/CSV column -> activities table column
ACTIVITY_DB_MAP = {
    "activity_id": "activity_id",
    "date": "date",
    "start_time_local": "start_time_local",
    "name": "activity_name",
    "type_key": "activity_type",
    "duration": "duration_sec",
    "elapsed_duration": "elapsed_duration_sec",
    "distance": "distance_m",
    "calories": "calories",
    "average_hr": "average_hr",
    "max_hr": "max_hr",
    "steps": "steps",
    "aerobic_te": "aerobic_training_effect",
    "anaerobic_te": "anaerobic_training_effect",
    "training_load": "training_load",
    "moderate_intensity_min": "moderate_intensity_min",
    "vigorous_intensity_min": "vigorous_intensity_min",
    "bb_difference": "bb_difference",
    "total_sets": "total_sets",
    "total_reps": "total_reps",
    "elevation_gain": "elevation_gain_m",
    "avg_speed": "average_speed",
    "hr_zone_1_sec": "hr_zone_1_sec",
    "hr_zone_2_sec": "hr_zone_2_sec",
    "hr_zone_3_sec": "hr_zone_3_sec",
    "hr_zone_4_sec": "hr_zone_4_sec",
    "hr_zone_5_sec": "hr_zone_5_sec",
    "water_estimated_ml": "water_estimated_ml",
}
# DB columns derived from another field (not present in the CSV)
ACTIVITY_DERIVED = {"sport_type": "type_key"}


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ═══════════════════════════════════════════════════════════════
# EXCEPTIONS
# ═══════════════════════════════════════════════════════════════
class GarminFetcherError(Exception):
    pass

class AuthenticationError(GarminFetcherError):
    pass

class DatabaseError(GarminFetcherError):
    pass

# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def deep_vars(obj: Any, prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    try:
        attrs = vars(obj)
    except TypeError:
        return flat
    for k, v in attrs.items():
        if k.startswith("_"): continue
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if v is None or isinstance(v, (str, int, float, bool)):
            flat[key] = v
        elif isinstance(v, (date, datetime)):
            flat[key] = str(v)
        elif isinstance(v, list):
            flat[key] = v if len(v) <= 10 else f"[{len(v)} items]"
        elif isinstance(v, dict):
            flat[key] = v
        else:
            nested = deep_vars(v, key)
            if nested: flat.update(nested)
            else: flat[key] = str(v)[:80]
    return flat

def _safe_val(v: Any) -> Any:
    if v is None: return None
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)): return None
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if hasattr(pd, "isna") and pd.isna(v): return None
    return v

def _ms_to_local_str(ms: Any) -> Optional[str]:
    """Garmin '...TimestampLocal' epoch-ms (local wall clock encoded as UTC) -> 'YYYY-MM-DD HH:MM:SS'."""
    if ms is None:
        return None
    try:
        return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OverflowError, OSError, TypeError):
        return None

def _get(d: Any, *path: str) -> Any:
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d

def _pct(part: Any, total: Any) -> Optional[float]:
    if part is None or not total:
        return None
    return round(100.0 * part / total, 1)

def _nonneg(v: Any) -> Any:
    """Garmin uses -1/-2 as 'no data' sentinels."""
    if isinstance(v, (int, float)) and v < 0:
        return None
    return v

# ═══════════════════════════════════════════════════════════════
# FETCHER CLASS
# ═══════════════════════════════════════════════════════════════
class EnhancedGarminDataFetcher:
    def __init__(self, local: Optional[bool] = None, data_dir: Optional[Path] = None,
                 api: Optional[GarminPersonalAPI] = None):
        self.conn_str = get_conn_str()
        self.local = bool(local) or not self.conn_str
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.api = api
        self.authenticated = False
        self._last_data: Dict[str, Any] = {}
        self._raw_activities: List[Dict[str, Any]] = []
        self.failures: Counter = Counter()
        self.unavailable: set = set()

    # ── auth / API ────────────────────────────────────────────
    def authenticate(self) -> None:
        """Exchange the Personal API key (GARMIN_TOKEN) for a JWT."""
        try:
            if self.api is None:
                self.api = GarminPersonalAPI()
            self.api.authenticate()
        except GarminAuthError as e:
            raise AuthenticationError(str(e)) from e
        self.authenticated = True
        log.info("Garmin Personal API authenticated.")

    def _call(self, source: str, path: str, **params: Any) -> Any:
        """GET with per-source failure accounting; returns None on failure/204/404."""
        try:
            return self.api.get(path, **params)
        except GarminNotAvailable:
            if source not in self.unavailable:
                log.warning("Endpoint for '%s' is not available via the Personal API (404).", source)
                self.unavailable.add(source)
            self.failures[source] += 1
            return None
        except GarminAuthError:
            raise
        except GarminAPIError as e:
            self.failures[source] += 1
            log.warning("%s failed: %s", source, e)
            return None

    def _apply_quality_fixes(self, daily: Dict[str, Dict]) -> Dict[str, Dict]:
        for d, row in daily.items():
            if row.get("tr_hrv_weekly_avg") == 511:
                row["tr_hrv_weekly_avg"] = None
        return daily

    # ── main entry ────────────────────────────────────────────
    def fetch_and_store(self, days: Optional[int] = 7, start: Optional[date] = None,
                        end: Optional[date] = None) -> Dict[str, int]:
        if not self.authenticated:
            raise AuthenticationError("Fetcher not authenticated.")

        end = end or date.today()
        if start is None:
            start = end - timedelta(days=days if days is not None else 7)
        if start > end:
            raise GarminFetcherError(f"start {start} is after end {end}")

        log.info("Fetching data %s to %s (%s mode)", start, end, "local" if self.local else "database")
        self.failures.clear()
        self._last_data = self._fetch_all_sources(start, end)
        daily = self._build_daily_rows(self._last_data)
        daily = self._apply_quality_fixes(daily)

        if self.failures:
            log.warning("Endpoint failures: %s", dict(self.failures))

        strength = self._fetch_fit_data(self._last_data.get("activities"))
        summaries = strength_summary.summary_rows_for_activities(self._raw_activities)

        if self.local:
            res = self._store_local(daily, self._last_data.get("activities"))
            res["strength_sets"] = self._store_strength_local(strength)
            res["strength_exercise_summary"] = self._store_summary_local(summaries)
            return res

        import psycopg2  # lazy: not needed in local mode
        try:
            from .base_schema import ensure_daily_metrics_columns
        except ImportError:
            from base_schema import ensure_daily_metrics_columns
        log.info("Writing results to database...")
        with psycopg2.connect(self.conn_str) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                ensure_daily_metrics_columns(cur)  # idempotent: live DBs gain new columns on the next sync
                return {
                    "daily_metrics": self._upsert_daily_metrics(cur, daily),
                    "activities": self._upsert_activities(cur, self._last_data.get("activities")),
                    "bb_events": self._upsert_bb_events(cur, self._last_data.get("body_battery")),
                    "strength_sets": self._upsert_strength(cur, strength),
                    "strength_exercise_summary": self._upsert_summary(cur, summaries),
                }

    def classify_training_intensity(self) -> Dict[str, Any]:
        if not self._last_data or "activities" not in self._last_data:
            return {}

        df = self._last_data["activities"]
        if df is None or df.empty: return {}

        training = {}
        for _, r in df.iterrows():
            d = str(r.get("start_time_local", ""))[:10]
            if not d: continue

            dur = _safe_val(r.get("duration")) or 0
            dur = dur / 60.0
            hr_avg = _safe_val(r.get("average_hr")) or 0

            intensity = "recovery"
            if hr_avg > 150: intensity = "high"
            elif hr_avg > 130: intensity = "moderate"

            if d not in training:
                training[d] = {"intensity": intensity, "hard_minutes": 0}

            if intensity != "recovery":
                training[d]["hard_minutes"] += int(dur)

            if intensity == "high": training[d]["intensity"] = "high"
            elif intensity == "moderate" and training[d]["intensity"] == "recovery":
                training[d]["intensity"] = "moderate"
        return training

    # ── fetching ──────────────────────────────────────────────
    def _save_raw(self, source: str, key: str, payload: Any) -> None:
        if not self.local or payload is None:
            return
        folder = self.data_dir / "raw" / source
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{key}.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

    def _fetch_range(self, source: str, path_tpl: str, start: date, end: date,
                     params_style: bool = False, unwrap: Optional[str] = None) -> List[Any]:
        """Fetch a ranged endpoint in <=28-day chunks and concatenate list results."""
        out: List[Any] = []
        for s, e in date_chunks(start, end):
            if params_style:
                res = self._call(source, path_tpl, startDate=s.isoformat(), endDate=e.isoformat())
            else:
                res = self._call(source, path_tpl.format(start=s, end=e))
            self._save_raw(source, f"{s}_{e}", res)
            if unwrap and isinstance(res, dict):
                res = res.get(unwrap)
            if isinstance(res, list):
                out.extend(res)
        return out

    def _fetch_per_day(self, source: str, path: str, param: str, start: date, end: date) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        failed: List[date] = []
        d = start
        while d <= end:
            before = self.failures[source]
            res = self._call(source, path, **{param: d.isoformat()})
            if isinstance(res, dict) and res:
                out[d.isoformat()] = res
                self._save_raw(source, d.isoformat(), res)
            elif self.failures[source] > before and source not in self.unavailable:
                failed.append(d)  # e.g. 429 after backoff: retry once at the end
            d += timedelta(days=1)
        if failed:
            log.info("Retrying %d failed %s day(s) after a pause.", len(failed), source)
            time.sleep(30)
            for d in failed:
                res = self._call(source, path, **{param: d.isoformat()})
                if isinstance(res, dict) and res:
                    out[d.isoformat()] = res
                    self._save_raw(source, d.isoformat(), res)
                    self.failures[source] -= 1
        return out

    def _fetch_activities(self, start: date, end: date) -> List[Dict[str, Any]]:
        acts: List[Dict[str, Any]] = []
        page, offset = 100, 0
        while True:
            res = self._call("activities", "/activitylist-service/activities/search/activities",
                             start=offset, limit=page, startDate=start.isoformat(), endDate=end.isoformat())
            if not isinstance(res, list) or not res:
                break
            acts.extend(res)
            if len(res) < page:
                break
            offset += page
        self._save_raw("activities", f"{start}_{end}", acts)
        self._raw_activities = acts
        return acts

    def _fetch_all_sources(self, start: date, end: date) -> Dict[str, Any]:
        raw: Dict[str, Any] = {}
        raw["daily_summaries"] = self._fetch_range(
            "daily_summaries", "/usersummary-service/v2/dailysummaries", start, end,
            params_style=True, unwrap="data")
        raw["steps"] = self._fetch_range(
            "steps", "/usersummary-service/stats/steps/daily/{start}/{end}", start, end)
        raw["stress"] = self._fetch_range(
            "stress", "/usersummary-service/stats/stress/daily/{start}/{end}", start, end)
        raw["body_battery"] = self._fetch_range(
            "body_battery", "/wellness-service/wellness/bodyBattery/reports/daily", start, end,
            params_style=True)
        raw["hrv"] = self._fetch_range(
            "hrv", "/hrv-service/hrv/daily/{start}/{end}", start, end, unwrap="hrvSummaries")

        weight: List[Any] = []
        for s, e in date_chunks(start, end, max_days=366):
            res = self._call("weight", f"/weight-service/weight/range/{s}/{e}", includeAll="true")
            self._save_raw("weight", f"{s}_{e}", res)
            if isinstance(res, dict):
                weight.extend(res.get("dailyWeightSummaries") or [])
        raw["weight"] = weight

        raw["heart_rate"] = self._fetch_per_day("heart_rate", "/wellness-service/wellness/dailyHeartRate", "date", start, end)
        raw["sleep"] = self._fetch_per_day("sleep", "/sleep-service/sleep/dailySleep", "date", start, end)

        # Training readiness / status are not exposed by the Personal API.
        log.info("Training readiness is not exposed by the Personal API; tr_* columns stay empty.")

        acts = self._fetch_activities(start, end)
        raw["activities"] = self._activities_frame(acts)
        return raw

    # ── FIT files / strength sets ─────────────────────────────
    def _fetch_fit_data(self, acts: Optional[pd.DataFrame]) -> List[Dict[str, Any]]:
        """Download (cached) FIT files for fetched activities; parse sets of strength ones.

        A failure for one activity is logged and skipped - it never breaks the fetch.
        """
        rows: List[Dict[str, Any]] = []
        if acts is None or acts.empty or self.api is None:
            return rows
        fit_dir = self.data_dir / "raw" / "fit"
        for _, a in acts.iterrows():
            aid = _safe_val(a.get("activity_id"))
            if aid is None:
                continue
            try:
                if a.get("type_key") == "strength_training":
                    rows.extend(fit_activity.fetch_strength_sets(self.api, aid, fit_dir))
                else:
                    fit_activity.download_fit(self.api, aid, fit_dir)
            except GarminAuthError:
                raise
            except Exception as e:  # noqa: BLE001 - isolate per-activity failures
                self.failures["fit"] += 1
                log.warning("FIT download/parse failed for activity %s: %s", aid, e)
        return rows

    def _store_strength_local(self, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        cols = ["activity_id", "set_index", "set_type", "start_time", "duration_sec", "reps", "weight_kg",
                "category_code", "category_name", "subtype_code", "exercise_name", "hr_avg", "hr_max",
                "hr_min", "hr_end", "hr_recovery", "volume_kg", "est_1rm_kg"]
        df = pd.DataFrame(rows).reindex(columns=cols)
        path = self.data_dir / "strength_sets.csv"
        if path.exists():
            old = pd.read_csv(path, dtype=object).reindex(columns=cols)
            for frame in (df, old):
                frame["activity_id"] = frame["activity_id"].astype(str)
                frame["set_index"] = frame["set_index"].astype(str)
            df = df.astype(object)
            df = df.set_index(["activity_id", "set_index"]).combine_first(
                old.set_index(["activity_id", "set_index"])).reset_index()
        df = df.reindex(columns=cols)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return len(rows)

    def _store_summary_local(self, rows: List[Dict[str, Any]]) -> int:
        """Merge edited per-exercise summaries into ``strength_exercise_summary.csv``."""
        if not rows:
            return 0
        cols = strength_summary.SUMMARY_COLS
        key = ["activity_id", "category", "sub_category"]
        df = pd.DataFrame(rows).reindex(columns=cols).astype(object)
        path = self.data_dir / "strength_exercise_summary.csv"
        if path.exists():
            old = pd.read_csv(path, dtype=object, keep_default_na=False).reindex(columns=cols)
            for frame in (df, old):
                for c in key:
                    frame[c] = frame[c].fillna("").astype(str)
            df = df.set_index(key).combine_first(old.set_index(key)).reset_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.reindex(columns=cols).to_csv(path, index=False)
        return len(rows)

    def _upsert_summary(self, cur: Any, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        try:
            from .base_schema import ensure_strength_sets_table, upsert_strength_summary
        except ImportError:
            from base_schema import ensure_strength_sets_table, upsert_strength_summary
        try:
            ensure_strength_sets_table(cur)
            return upsert_strength_summary(cur, rows)
        except Exception as e:  # noqa: BLE001
            log.warning("strength_exercise_summary upsert failed: %s", e)
            return 0

    def _upsert_strength(self, cur: Any, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        try:
            from .base_schema import ensure_strength_sets_table, upsert_strength_sets
        except ImportError:
            from base_schema import ensure_strength_sets_table, upsert_strength_sets
        try:
            ensure_strength_sets_table(cur)
            return upsert_strength_sets(cur, rows)
        except Exception as e:  # noqa: BLE001
            log.warning("strength_sets upsert failed: %s", e)
            return 0

    # ── mapping ───────────────────────────────────────────────
    @staticmethod
    def _activities_frame(acts: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for a in acts or []:
            if not isinstance(a, dict) or a.get("activityId") is None:
                continue
            zones = {f"hr_zone_{i}_sec": a.get(f"hrTimeInZone_{i}") for i in range(1, 6)}
            rows.append({
                "activity_id": a.get("activityId"),
                "date": str(a.get("startTimeLocal") or "")[:10],
                "start_time_local": a.get("startTimeLocal"),
                "name": a.get("activityName"),
                "type_key": _get(a, "activityType", "typeKey"),
                "duration": a.get("duration"),
                "elapsed_duration": a.get("elapsedDuration"),
                "distance": a.get("distance"),
                "calories": a.get("calories"),
                "average_hr": a.get("averageHR"),
                "max_hr": a.get("maxHR"),
                "steps": a.get("steps"),
                "aerobic_te": a.get("aerobicTrainingEffect"),
                "anaerobic_te": a.get("anaerobicTrainingEffect"),
                "training_load": a.get("activityTrainingLoad"),
                "moderate_intensity_min": a.get("moderateIntensityMinutes"),
                "vigorous_intensity_min": a.get("vigorousIntensityMinutes"),
                "bb_difference": a.get("differenceBodyBattery"),
                "total_sets": a.get("totalSets"),
                "total_reps": a.get("totalReps"),
                "elevation_gain": a.get("elevationGain"),
                "avg_speed": a.get("averageSpeed"),
                "water_estimated_ml": a.get("waterEstimated"),
                **zones,
            })
        return pd.DataFrame(rows, columns=ACTIVITY_COLS)

    def _build_daily_rows(self, raw: Dict[str, Any]) -> Dict[str, Dict]:
        daily: Dict[str, Dict] = {}

        def row(d: Any) -> Optional[Dict]:
            if not d:
                return None
            d = str(d)[:10]
            return daily.setdefault(d, {"date": d})

        def put(r: Dict, **kv: Any) -> None:
            for k, v in kv.items():
                v = _safe_val(v)
                if v is not None:
                    r[k] = v

        # 1) combined daily summaries (fallback values, overridden by specific endpoints)
        for s in raw.get("daily_summaries") or []:
            r = row(s.get("calendarDate"))
            if r is None:
                continue
            sleep_evt = next((e for e in (_get(s, "bodyBattery", "activityEvents") or [])
                              if e.get("eventType") == "SLEEP"), None)
            put(r,
                total_steps=_get(s, "movement", "steps", "value"),
                total_distance_m=_get(s, "movement", "steps", "distanceInMeters"),
                step_goal=_get(s, "movement", "steps", "goal"),
                resting_hr=_get(s, "heartRate", "restingValue"),
                max_hr=_get(s, "heartRate", "maxValue"),
                min_hr=_get(s, "heartRate", "minValue"),
                moderate_intensity_min=_get(s, "intensityMinutes", "moderate"),
                vigorous_intensity_min=_get(s, "intensityMinutes", "vigorous"),
                intensity_goal=_get(s, "intensityMinutes", "goal"),
                stress_level=_nonneg(_get(s, "stress", "avgLevel")),
                bb_charged=_get(s, "bodyBattery", "chargedValue"),
                bb_drained=_get(s, "bodyBattery", "drainedValue"),
                bb_peak=_get(s, "bodyBattery", "maxValue"),
                bb_low=_get(s, "bodyBattery", "minValue"),
                body_battery_change=sleep_evt.get("bodyBatteryImpact") if sleep_evt else None,
                hydration_goal_ml=_get(s, "hydration", "goalInMl"),
                hydration_value_ml=_get(s, "hydration", "consumedInMl"),
                sweat_loss_ml=_get(s, "hydration", "sweatLossInMl"),
                kcal_total=_int_or_none(_get(s, "calories", "burnedTotal")),
                kcal_resting=_int_or_none(_get(s, "calories", "burnedResting")),
                kcal_active=_int_or_none(_get(s, "calories", "burnedActive")))
            for key, src in (("rest_stress_sec", "restDurationInMillis"), ("low_stress_sec", "lowStressDurationInMillis"),
                             ("medium_stress_sec", "mediumStressDurationInMillis"),
                             ("high_stress_sec", "highStressDurationInMillis")):
                ms = _get(s, "stress", src)
                if ms is not None:
                    put(r, **{key: int(ms // 1000)})

        # 2) steps
        for s in raw.get("steps") or []:
            r = row(s.get("calendarDate"))
            if r is not None:
                put(r, total_steps=s.get("totalSteps"), total_distance_m=s.get("totalDistance"),
                    step_goal=s.get("stepGoal"))

        # 3) stress
        for s in raw.get("stress") or []:
            r = row(s.get("calendarDate"))
            v = s.get("values") or {}
            if r is not None:
                put(r, stress_level=_nonneg(v.get("overallStressLevel")),
                    rest_stress_sec=v.get("restStressDuration"), low_stress_sec=v.get("lowStressDuration"),
                    medium_stress_sec=v.get("mediumStressDuration"), high_stress_sec=v.get("highStressDuration"))

        # 4) body battery
        for b in raw.get("body_battery") or []:
            r = row(b.get("date"))
            if r is None:
                continue
            vals = [p[1] for p in (b.get("bodyBatteryValuesArray") or [])
                    if isinstance(p, (list, tuple)) and len(p) > 1 and isinstance(p[1], (int, float))]
            put(r, bb_charged=b.get("charged"), bb_drained=b.get("drained"),
                bb_peak=max(vals) if vals else None, bb_low=min(vals) if vals else None)

        # 5) HRV
        for h in raw.get("hrv") or []:
            r = row(h.get("calendarDate"))
            if r is not None:
                put(r, hrv_last_night=h.get("lastNightAvg"), hrv_5min_high=h.get("lastNight5MinHigh"),
                    hrv_weekly_avg=h.get("weeklyAvg"), hrv_status=h.get("status"))

        # 6) heart rate (per day)
        for d, h in (raw.get("heart_rate") or {}).items():
            r = row(d)
            if r is not None:
                put(r, resting_hr=h.get("restingHeartRate"), max_hr=h.get("maxHeartRate"),
                    min_hr=h.get("minHeartRate"))

        # 7) sleep (per day; empty days come back with all-null fields)
        for d, s in (raw.get("sleep") or {}).items():
            total = s.get("sleepTimeSeconds")
            if not total:
                continue
            r = row(s.get("calendarDate") or d)
            put(r,
                sleep_seconds=total,
                deep_sleep_sec=s.get("deepSleepSeconds"), light_sleep_sec=s.get("lightSleepSeconds"),
                rem_sleep_sec=s.get("remSleepSeconds"), awake_sleep_sec=s.get("awakeSleepSeconds"),
                sleep_score=_get(s, "sleepScores", "overall", "value"),
                sleep_score_qualifier=_get(s, "sleepScores", "overall", "qualifierKey"),
                avg_respiration=s.get("averageRespirationValue"),
                lowest_respiration=s.get("lowestRespirationValue"),
                highest_respiration=s.get("highestRespirationValue"),
                avg_sleep_stress=s.get("avgSleepStress"), awake_count=s.get("awakeCount"),
                sleep_start_local=_ms_to_local_str(s.get("sleepStartTimestampLocal")),
                sleep_end_local=_ms_to_local_str(s.get("sleepEndTimestampLocal")),
                skin_temp_deviation=s.get("skinTempDeviation") or s.get("avgSkinTempDeviation"),
                sleep_need_baseline_min=_get(s, "sleepNeed", "baseline"),
                sleep_need_actual_min=_get(s, "sleepNeed", "actual"),
                deep_sleep_pct=_pct(s.get("deepSleepSeconds"), total),
                light_sleep_pct=_pct(s.get("lightSleepSeconds"), total),
                rem_sleep_pct=_pct(s.get("remSleepSeconds"), total))

        # 8) weight (grams -> kg)
        for w in raw.get("weight") or []:
            r = row(w.get("summaryDate") or _get(w, "latestWeight", "calendarDate"))
            grams = _get(w, "latestWeight", "weight") or w.get("minWeight")
            if r is not None and grams:
                put(r, weight_grams=grams, weight_kg=round(grams / 1000.0, 2))

        daily = {d: v for d, v in daily.items() if len(v) > 1}
        if not daily:
            raise GarminFetcherError("No daily metrics could be constructed from raw data.")
        return daily

    # ── local storage ─────────────────────────────────────────
    @staticmethod
    def _merge_csv(path: Path, new: pd.DataFrame, key: str, cols: List[str]) -> pd.DataFrame:
        """Upsert ``new`` into the CSV at ``path`` by ``key``; new non-null values win."""
        new = new.reindex(columns=cols).astype(object)
        if path.exists():
            old = pd.read_csv(path, dtype=object)
            old = old.reindex(columns=cols)
            new[key] = new[key].astype(str)
            old[key] = old[key].astype(str)
            merged = new.set_index(key).combine_first(old.set_index(key)).reset_index()
        else:
            merged = new
        merged = merged.reindex(columns=cols).sort_values(key).reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path, index=False)
        return merged

    def _store_local(self, daily: Dict[str, Dict], acts: Optional[pd.DataFrame]) -> Dict[str, int]:
        daily_df = pd.DataFrame([daily[d] for d in sorted(daily)])
        merged = self._merge_csv(self.data_dir / "daily_metrics.csv", daily_df, "date", DAILY_COLS)
        n_acts = 0
        if acts is not None and not acts.empty:
            a = self._merge_csv(self.data_dir / "activities.csv", acts, "activity_id", ACTIVITY_COLS)
            n_acts = len(acts)
            log.info("activities.csv now has %d rows", len(a))
        log.info("Local data written to %s (daily_metrics.csv: %d rows)", self.data_dir, len(merged))
        return {"daily_metrics": len(daily_df), "activities": n_acts, "bb_events": 0}

    # ── database storage ──────────────────────────────────────
    def _upsert_daily_metrics(self, cur: Any, daily: Dict[str, Dict]) -> int:
        count = 0
        for d_key in sorted(daily):
            row = daily[d_key]
            cols = [c for c in DAILY_COLS if c in row and row[c] is not None]
            if not cols or (len(cols) == 1 and cols[0] == "date"):
                continue

            vals = [_safe_val(row[c]) for c in cols]
            upd = ", ".join([f"{c} = EXCLUDED.{c}" for c in cols if c != "date"])
            sql = (
                f"INSERT INTO daily_metrics ({','.join(cols)}) "
                f"VALUES ({','.join(['%s'] * len(cols))}) "
                f"ON CONFLICT (date) DO UPDATE SET {upd}, updated_at = NOW()"
            )
            cur.execute(sql, vals)
            count += 1
        return count

    def _upsert_activities(self, cur: Any, df: pd.DataFrame) -> int:
        """Upsert activities (all rich fields) by activity_id; new non-null values win."""
        if df is None or df.empty:
            return 0
        n = 0
        for _, r in df.iterrows():
            rec = {}
            for src, dst in ACTIVITY_DB_MAP.items():
                v = _safe_val(r.get(src))
                if src == "date" and not v:
                    v = str(r.get("start_time_local", ""))[:10] or None
                rec[dst] = v
            if rec.get("activity_id") is None:
                continue
            rec["activity_id"] = int(rec["activity_id"])
            rec["sport_type"] = rec.get("activity_type")
            cols = [c for c, v in rec.items() if v is not None]
            upd = ", ".join(f"{c} = COALESCE(EXCLUDED.{c}, activities.{c})" for c in cols if c != "activity_id")
            cur.execute(
                f"INSERT INTO activities ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) "
                f"ON CONFLICT (activity_id) DO UPDATE SET {upd}, updated_at = NOW()",
                [rec[c] for c in cols],
            )
            n += 1
        return n

    def _upsert_bb_events(self, cur: Any, df: Any) -> int:
        return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    fetcher = EnhancedGarminDataFetcher()
    fetcher.authenticate()
    res = fetcher.fetch_and_store(days=2)
    log.info("Sync complete: %s", res)
