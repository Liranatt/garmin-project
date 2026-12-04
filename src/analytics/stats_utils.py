"""Statistical helpers shared by the correlation engine.

* ``same_family`` - explicit map of metrics that measure the same thing
  (definitional pairs such as X_sec vs X_pct) so they are never reported as
  "findings".
* ``adjusted_pearson`` - Pearson r with a p-value that accounts for serial
  correlation via an effective sample size (Bartlett / Bayley-Hammersley
  AR(1) approximation using the lag-1 autocorrelation of both series).
* ``benjamini_hochberg`` - FDR q-values.

All lag logic is calendar based: series must be indexed by a daily
DatetimeIndex (use ``to_calendar``), so ``shift(1)`` always means "the
previous calendar day" and never pairs days across a gap.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# --------------------------------------------------------------------------
# Measurement families (pairs inside a family are definitional / redundant)
# --------------------------------------------------------------------------
FAMILY_GROUPS: Dict[str, frozenset] = {
    "rem_sleep": frozenset({"rem_sleep_sec", "rem_sleep_pct"}),
    "deep_sleep": frozenset({"deep_sleep_sec", "deep_sleep_pct"}),
    "light_sleep": frozenset({"light_sleep_sec", "light_sleep_pct"}),
    "sleep_duration": frozenset({
        "sleep_seconds", "deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec",
        "deep_sleep_pct", "light_sleep_pct", "rem_sleep_pct",
    }),
    "awake": frozenset({"awake_sleep_sec", "awake_count"}),
    "steps_distance": frozenset({"total_steps", "total_distance_m", "step_goal"}),
    # Garmin adaptive targets are derived from the user's own history, not independent measurements
    "adaptive_goals": frozenset({"step_goal", "intensity_goal", "hydration_goal_ml",
                                 "sleep_need_baseline_min", "sleep_need_actual_min"}),
    "resting_hr": frozenset({"resting_hr", "min_hr", "resting_hr_sleep"}),
    "hrv": frozenset({
        "hrv_last_night", "hrv_5min_high", "hrv_weekly_avg", "hrv_weekly_mean",
        "hrv_weekly_cv", "ln_hrv", "training_hrv_weekly_avg", "training_hrv_pct",
    }),
    "body_battery": frozenset({
        "bb_charged", "bb_drained", "bb_peak", "bb_low", "body_battery_change",
    }),
    "stress_day": frozenset({
        "stress_level", "rest_stress_sec", "low_stress_sec",
        "medium_stress_sec", "high_stress_sec",
    }),
    "respiration": frozenset({"avg_respiration", "lowest_respiration", "highest_respiration"}),
    "weight": frozenset({"weight_kg", "weight_grams"}),
    "training_load": frozenset({
        "train_load", "train_ctl", "train_atl", "train_tsb", "train_acwr",
        "active_min_strength", "active_min_run", "active_min_bike",
        "active_min_walk", "active_min_swim", "active_min_sport",
        "active_min_other", "training_hard_minutes", "training_has_upper",
        "training_has_lower", "acwr", "daily_load_acute", "daily_load_chronic",
        "training_acute_load", "training_load_ratio_pct",
        "moderate_intensity_min", "vigorous_intensity_min",  # derived from the same activities
        # the day's max HR is the workout peak; Garmin raises the hydration goal by
        # the activities' estimated sweat loss
        "max_hr", "hydration_goal_ml", "sweat_loss_ml",
    }),
    # ---- Garmin algorithmic couplings (review 2026-12): one metric is computed
    # from the others by the device firmware, so a correlation is not a finding.
    # Sleep score = f(duration, stages, awake time, overnight stress).
    "sleep_score_inputs": frozenset({
        "sleep_score", "sleep_seconds", "deep_sleep_sec", "light_sleep_sec",
        "rem_sleep_sec", "awake_sleep_sec", "awake_count", "deep_sleep_pct",
        "light_sleep_pct", "rem_sleep_pct", "avg_sleep_stress",
        "training_sleep_score", "training_sleep_pct",
    }),
    # Body Battery recharge accrues per minute of low-stress rest/sleep.
    "body_battery_recharge": frozenset({
        "bb_charged", "bb_peak", "body_battery_change", "sleep_seconds", "sleep_score",
        "deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec", "deep_sleep_pct",
        "light_sleep_pct", "rem_sleep_pct", "avg_sleep_stress", "rest_stress_sec",
    }),
    # Body Battery drain is modelled from the day's stress (and activity).
    "body_battery_drain": frozenset({
        "bb_drained", "bb_low", "stress_level", "medium_stress_sec", "high_stress_sec",
    }),
    # Garmin stress is computed from HRV, so overnight stress vs overnight HRV is definitional.
    "stress_from_hrv": frozenset({
        "avg_sleep_stress", "hrv_last_night", "hrv_5min_high", "ln_hrv",
    }),
    # ... and the overnight recharge rate is driven by that HRV-based stress.
    "bb_from_hrv": frozenset({
        "bb_charged", "bb_peak", "body_battery_change",
        "hrv_last_night", "hrv_5min_high", "ln_hrv",
    }),
    # The all-day stress average and stress-time buckets include the sleep period.
    "stress_incl_sleep": frozenset({
        "avg_sleep_stress", "stress_level", "rest_stress_sec", "low_stress_sec",
        "medium_stress_sec", "high_stress_sec",
    }),
}

# A series needs at least this many values different from its most common value
# (inside the tested sample) for a Pearson test; zero-inflated series such as
# active minutes of a sport done twice would otherwise produce leverage-driven
# "findings" from 1-2 days.
MIN_NONMODAL = 10


def same_family(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` measure the same underlying quantity."""
    if a == b:
        return True
    return any(a in grp and b in grp for grp in FAMILY_GROUPS.values())


# --------------------------------------------------------------------------
# Calendar helpers
# --------------------------------------------------------------------------
def to_calendar(frame: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Return ``frame`` on a full daily DatetimeIndex (gaps become NaN rows).

    Accepts a frame with a ``date`` column, a DatetimeIndex, or (fallback) a
    plain RangeIndex which is assumed to already be contiguous daily data.
    """
    out = frame
    if date_col in out.columns:
        out = out.copy()
        out.index = pd.DatetimeIndex(pd.to_datetime(out[date_col]))
        out = out.drop(columns=[date_col])
    if isinstance(out.index, pd.DatetimeIndex):
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out = out.asfreq("D")
    return out


def lag1_autocorr(s: pd.Series) -> float:
    """Calendar-aware lag-1 autocorrelation (NaN-safe, 0.0 if undefined)."""
    s = pd.Series(s)
    if isinstance(s.index, pd.DatetimeIndex):
        s = s.asfreq("D")
    pair = pd.DataFrame({"a": s, "b": s.shift(1)}).dropna()
    if len(pair) < 5 or pair["a"].std() < 1e-12 or pair["b"].std() < 1e-12:
        return 0.0
    r = float(np.corrcoef(pair["a"], pair["b"])[0, 1])
    return 0.0 if math.isnan(r) else r


def effective_n(n: int, rx: float, ry: float) -> float:
    """Bartlett / Bayley-Hammersley effective sample size (AR(1) form).

        n_eff = n * (1 - rx*ry) / (1 + rx*ry)

    Clipped to [3, n]: negative products would *increase* n_eff, which we do
    not allow (conservative).
    """
    prod = rx * ry
    if prod <= 0:
        return float(n)
    return float(min(n, max(3.0, n * (1 - prod) / (1 + prod))))


def _n_nonmodal(v: np.ndarray) -> int:
    """Number of values that differ from the most common value."""
    if len(v) == 0:
        return 0
    _, counts = np.unique(v, return_counts=True)
    return int(len(v) - counts.max())


def adjusted_pearson_arrays(x: np.ndarray, y: np.ndarray, rx: float, ry: float,
                            min_n: int = 5,
                            min_nonmodal: int = MIN_NONMODAL) -> Optional[Dict[str, float]]:
    """Core of ``adjusted_pearson`` on aligned numpy arrays (NaN = missing)."""
    mask = ~(np.isnan(x) | np.isnan(y))
    n = int(mask.sum())
    if n < min_n:
        return None
    xs, ys = x[mask], y[mask]
    if xs.std() < 1e-10 or ys.std() < 1e-10:
        return None
    if min(_n_nonmodal(xs), _n_nonmodal(ys)) < min_nonmodal:
        return None  # zero-inflated / near-constant: r would be driven by a handful of days
    r, p_naive = sp_stats.pearsonr(xs, ys)
    if math.isnan(r):
        return None
    n_eff = effective_n(n, rx, ry)
    if abs(r) >= 1.0:
        p_adj = float(p_naive)
    elif n_eff <= 3:
        p_adj = 1.0
    else:
        t = r * math.sqrt((n_eff - 2) / max(1e-15, 1 - r * r))
        p_adj = float(2 * sp_stats.t.sf(abs(t), n_eff - 2))
    return {"r": float(r), "n": n, "n_eff": float(n_eff),
            "p_naive": float(p_naive), "p": p_adj}


def adjusted_pearson(x: pd.Series, y: pd.Series, min_n: int = 5,
                     rx: Optional[float] = None,
                     ry: Optional[float] = None) -> Optional[Dict[str, float]]:
    """Pearson r between two aligned daily series with n_eff-adjusted p.

    ``x`` and ``y`` must share a daily DatetimeIndex (apply ``.shift`` first
    for lagged predictors). Returns None if the pair is untestable.
    ``rx``/``ry`` optionally supply cached lag-1 autocorrelations.
    """
    rx = lag1_autocorr(x) if rx is None else rx
    ry = lag1_autocorr(y) if ry is None else ry
    return adjusted_pearson_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                                   rx, ry, min_n=min_n)


def benjamini_hochberg(pvals: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values (same order as input).

    Non-finite p-values (untestable) get q = NaN and are not counted in m; without
    this a single NaN propagated through ``np.minimum.accumulate`` and turned
    every q-value into NaN (silently flagging nothing).
    """
    p = np.asarray(list(pvals), dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_ok = np.empty(m)
    q_ok[order] = np.clip(q_sorted, 0, 1)
    q[ok] = q_ok
    return q
