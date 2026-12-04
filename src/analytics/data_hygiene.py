"""Analysis-time data hygiene for wearable data (never touches the DB).

Non-wear rule (applied to the rows loaded for analysis only)
------------------------------------------------------------
Garmin stores watch-off days as real zeros / tiny values, which fabricate
trends and inflate short-window correlations. Day and night wear are judged
separately ("no sleep record" = sleep_seconds and sleep_score both missing):

* FULL non-wear  -> no sleep record AND (``total_steps < 1000`` or steps
  missing): every wearable-derived column is set to NaN.
* NIGHT-ONLY non-wear -> no sleep record but ``total_steps >= 1000``: the
  watch was worn during the day only. The overnight columns (``bb_charged``
  is stored as a fake 0-6, and resting/min HR are then daytime minima, ~4-6
  bpm too high) are set to NaN; steps, stress, body-battery drain, intensity
  minutes are real and kept. (Review 2026-12: the earlier rule
  ``bb_charged == 0 & no sleep -> full`` deleted ~13 such day-worn days with
  up to 9k steps and recorded workouts, while keeping identical days whose
  fake ``bb_charged`` happened to be 2-6.)
* DAYTIME-ONLY non-wear -> ``total_steps < 1000`` *with* a sleep record: the
  watch was worn at night but not during the day, so only the daytime
  columns (steps, stress, body-battery drain, HR summary, intensity minutes)
  are set to NaN; the overnight columns (sleep, HRV, bb_charged) are kept.

Columns that are not wearable output (goals, weight, hydration log,
user-reported wellness, timestamps) are never masked.

Additionally, rows dated today (or later) are dropped: today's row is an
incomplete partial day.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

LOW_STEPS_THRESHOLD = 1000

NON_WEARABLE_COLS = {
    "date", "created_at", "updated_at",
    "step_goal", "intensity_goal", "hydration_goal_ml", "hydration_value_ml",
    "weight_grams", "weight_kg",
    "caffeine_intake", "alcohol_intake", "illness_severity", "injury_severity",
    "overall_stress_level", "energy_level", "workout_feeling", "muscle_soreness",
}

DAYTIME_COLS = {
    "resting_hr", "max_hr", "min_hr", "total_steps", "total_distance_m",
    "stress_level", "rest_stress_sec", "low_stress_sec", "medium_stress_sec",
    "high_stress_sec", "bb_drained", "bb_peak", "bb_low",
    "moderate_intensity_min", "vigorous_intensity_min",
}

# Columns that are only meaningful when the night was recorded (names as stored
# in daily_metrics, i.e. before the engine's tr_* rename).
NIGHT_COLS = {
    "sleep_seconds", "deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec",
    "awake_sleep_sec", "awake_count", "sleep_score", "deep_sleep_pct",
    "light_sleep_pct", "rem_sleep_pct", "avg_sleep_stress", "resting_hr_sleep",
    "avg_respiration", "lowest_respiration", "highest_respiration",
    "skin_temp_deviation", "sleep_need_actual_min",
    "hrv_last_night", "hrv_5min_high",
    "bb_charged", "body_battery_change",
    "resting_hr", "min_hr",  # without the night these are daytime minima (biased high)
    "training_readiness", "tr_sleep_score", "tr_sleep_score_pct",
}


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def _wear_flags(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    sleep_missing = _col(df, "sleep_seconds").isna() & _col(df, "sleep_score").isna()
    steps = _col(df, "total_steps")
    low_steps = steps < LOW_STEPS_THRESHOLD  # NaN compares False
    full = sleep_missing & (low_steps | steps.isna())
    daytime = low_steps & ~sleep_missing
    night = sleep_missing & ~full
    return full, daytime, night


def classify_non_wear(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Return boolean Series ``(full_non_wear, daytime_only)`` for ``df``."""
    full, daytime, _ = _wear_flags(df)
    return full, daytime


def classify_night_only(df: pd.DataFrame) -> pd.Series:
    """True where the watch was worn during the day but no night was recorded."""
    return _wear_flags(df)[2]


def apply_data_hygiene(df: pd.DataFrame, today: Optional[date] = None,
                       date_col: str = "date") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Mask non-wear days to NaN and drop today's partial row.

    Returns ``(clean_df, report)``. ``report`` has ``n_masked_full``,
    ``n_masked_daytime_only``, ``n_masked_night_only``, ``n_masked_total``
    (days that actually had values removed), ``n_dropped_today`` and the
    masked dates.
    """
    today = today or date.today()
    out = df.copy()
    report: Dict[str, Any] = {
        "rule": ("no sleep & (steps<%d or no steps) -> all wearable metrics NaN; no sleep & steps>=%d -> "
                 "overnight metrics (incl. bb_charged, resting/min HR) NaN; steps<%d with sleep -> daytime "
                 "metrics NaN; today's partial row dropped"
                 % (LOW_STEPS_THRESHOLD, LOW_STEPS_THRESHOLD, LOW_STEPS_THRESHOLD)),
        "n_dropped_today": 0, "n_masked_full": 0, "n_masked_daytime_only": 0,
        "n_masked_night_only": 0, "n_masked_total": 0, "masked_dates": [],
    }
    if date_col in out.columns:
        dts = pd.to_datetime(out[date_col])
        keep = (dts.dt.date < today).values
        report["n_dropped_today"] = int((~keep).sum())
        out = out.loc[keep].reset_index(drop=True)

    full, daytime, night = _wear_flags(out)
    skip = NON_WEARABLE_COLS | {date_col}
    wear_cols: List[str] = [c for c in out.columns if c not in skip]
    day_cols = [c for c in wear_cols if c in DAYTIME_COLS]
    night_cols = [c for c in wear_cols if c in NIGHT_COLS]

    def _mask(rows: pd.Series, cols: List[str]) -> pd.Series:
        had = pd.Series(False, index=out.index)
        if rows.any() and cols:
            had[rows] = out.loc[rows, cols].notna().any(axis=1)
            out.loc[rows, cols] = np.nan
        return had

    had_full = _mask(full, wear_cols)
    had_day = _mask(daytime, day_cols)
    had_night = _mask(night, night_cols)

    report["n_masked_full"] = int(had_full.sum())
    report["n_masked_daytime_only"] = int(had_day.sum())
    report["n_masked_night_only"] = int(had_night.sum())
    report["n_masked_total"] = int((had_full | had_day | had_night).sum())
    if date_col in out.columns:
        idx = out.index[had_full | had_day | had_night]
        report["masked_dates"] = [str(pd.Timestamp(out.loc[i, date_col]).date()) for i in idx]
    return out, report
