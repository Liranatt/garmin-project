"""Full-history daily training features computed from the ``activities`` table.

Replaces the old zero-filled ``training_days`` dict (which only covered the
7-day fetch window).  Features (one row per calendar day):

* ``train_load``           daily total training load (Garmin EPOC) - sum of
                           ``activities.training_load``
* ``active_min_<group>``   daily active minutes by sport group
                           (strength, run, bike, walk, swim, sport, other)
* ``train_ctl``            Banister "fitness": EWMA of daily load, tau = 42 d
* ``train_atl``            Banister "fatigue": EWMA of daily load, tau = 7 d
* ``train_tsb``            Banister "form" = CTL - ATL (end-of-day values)
* ``train_acwr``           EWMA acute:chronic workload ratio
                           (Williams 2017; spans 7 and 28 days)

CTL/ATL use ``x_t = x_{t-1} + (1 - exp(-1/tau)) * (load_t - x_{t-1})`` seeded
at 0 on the first calendar day with data, so the first ~tau days are warm-up
(values understate).  ACWR is NaN until 28 days of history and whenever the
chronic EWMA is below 1 EPOC.

Rest days count as zero load for CTL/ATL/ACWR.  The daily ``train_load`` and
``active_min_*`` columns are NaN only on days with no activity *and* no
wearable evidence (``observed`` False), i.e. days where nothing is known.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

TAU_CTL = 42.0
TAU_ATL = 7.0
ACWR_ACUTE_SPAN = 7
ACWR_CHRONIC_SPAN = 28

SPORT_GROUPS: Dict[str, str] = {
    "strength_training": "strength", "pilates": "strength", "yoga": "strength",
    "running": "run", "trail_running": "run", "treadmill_running": "run",
    "road_biking": "bike", "cycling": "bike", "mountain_biking": "bike",
    "indoor_cycling": "bike", "gravel_cycling": "bike",
    "walking": "walk", "hiking": "walk",
    "lap_swimming": "swim", "open_water_swimming": "swim", "swimming": "swim",
    "basketball": "sport", "soccer": "sport", "tennis": "sport",
}
GROUPS = ["strength", "run", "bike", "walk", "swim", "sport", "other"]
FEATURE_COLUMNS = (["train_load"] + [f"active_min_{g}" for g in GROUPS]
                   + ["train_ctl", "train_atl", "train_tsb", "train_acwr"])


def sport_group(sport_type: Optional[str]) -> str:
    return SPORT_GROUPS.get(str(sport_type or "").lower(), "other")


def _ewma_recursive(load: np.ndarray, tau: float) -> np.ndarray:
    k = 1.0 - np.exp(-1.0 / tau)
    out = np.zeros(len(load))
    prev = 0.0
    for i, x in enumerate(load):
        prev = prev + k * (x - prev)
        out[i] = prev
    return out


def daily_training_features(
    activities: pd.DataFrame,
    index: pd.DatetimeIndex,
    observed: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Compute training features for each day of ``index``.

    Parameters
    ----------
    activities : DataFrame with columns ``date``, ``sport_type``,
        ``duration_sec``, ``training_load`` (one row per activity; may be empty).
    index : daily DatetimeIndex to report on. History *before* ``index[0]``
        is still used for CTL/ATL/ACWR (computed from the first activity).
    observed : optional boolean Series indexed like ``index``; True where the
        wearable produced data that day (used only to decide whether a
        no-activity day is a real rest day (0) or unknown (NaN)).
    """
    index = pd.DatetimeIndex(index).normalize()
    act = activities.copy() if activities is not None else pd.DataFrame()
    if act.empty:
        out = pd.DataFrame(np.nan, index=index, columns=FEATURE_COLUMNS)
        return out

    act["date"] = pd.to_datetime(act["date"]).dt.normalize()
    act["training_load"] = pd.to_numeric(act["training_load"], errors="coerce")
    act["duration_sec"] = pd.to_numeric(act["duration_sec"], errors="coerce")
    act["group"] = act["sport_type"].map(sport_group)

    start = min(act["date"].min(), index.min())
    end = max(act["date"].max(), index.max())
    cal = pd.date_range(start, end, freq="D")

    load = act.groupby("date")["training_load"].sum().reindex(cal).fillna(0.0)
    mins = (act.assign(minutes=act["duration_sec"] / 60.0)
            .pivot_table(index="date", columns="group", values="minutes",
                         aggfunc="sum", fill_value=0.0)
            .reindex(cal).fillna(0.0))
    for g in GROUPS:
        if g not in mins.columns:
            mins[g] = 0.0

    ctl = _ewma_recursive(load.values, TAU_CTL)
    atl = _ewma_recursive(load.values, TAU_ATL)
    acute = load.ewm(span=ACWR_ACUTE_SPAN, adjust=False).mean()
    chronic = load.ewm(span=ACWR_CHRONIC_SPAN, adjust=False).mean()
    acwr = (acute / chronic.where(chronic >= 1.0)).copy()
    # burn-in counts from the first recorded activity (not from the start of the
    # requested index, which may lie long before any activity history)
    acwr[cal < act["date"].min() + pd.Timedelta(days=ACWR_CHRONIC_SPAN)] = np.nan

    feats = pd.DataFrame(index=cal)
    feats["train_load"] = load
    for g in GROUPS:
        feats[f"active_min_{g}"] = mins[g]
    feats["train_ctl"] = ctl
    feats["train_atl"] = atl
    feats["train_tsb"] = ctl - atl
    feats["train_acwr"] = acwr
    feats = feats.reindex(index)

    # Days with no activity AND no wearable evidence are unknown, not rest.
    has_act = pd.Series(index.isin(act["date"].unique()), index=index)
    if observed is not None:
        obs = pd.Series(observed).reindex(index).fillna(False).astype(bool)
    else:
        obs = pd.Series(True, index=index)
    unknown = ~has_act & ~obs
    daily_cols = ["train_load"] + [f"active_min_{g}" for g in GROUPS]
    feats.loc[unknown, daily_cols] = np.nan
    # Days before the first recorded activity have no history for the EWMAs.
    feats.loc[feats.index < act["date"].min(), ["train_ctl", "train_atl", "train_tsb", "train_acwr"]] = np.nan
    return feats


def load_activities(conn) -> pd.DataFrame:
    """Read the columns needed from the ``activities`` table."""
    return pd.read_sql_query(
        "SELECT date, sport_type, duration_sec, training_load FROM activities", conn
    )
