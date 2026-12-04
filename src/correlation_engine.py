"""
Correlation Matrix Engine ג€” Production Version
================================================
Pre-computes statistical matrices from daily_metrics for AI agent
consumption and trend analysis.

Architecture (4 layers):
  Layer 0 ג€” Data loading + cleaning:  Auto-discover numeric columns,
            rename tr_ abbreviations, fix sentinels, add training intensity.
  Layer 1 ג€” Pearson:  NxN same-day + lag-1 correlations with p-values.
  Layer 2 ג€” Conditional:
            AR(1) for all metrics, conditioned AR(1) with top predictors,
            Markov transition matrices for non-normal metrics,
            KL-divergence ranking.
  Layer 3 ג€” Agent Summary:  ~2-3 KB natural-language digest that replaces
            raw SQL in agent prompts.

Key mathematical fixes (proven in test_matrices.py):
  ג€¢ Marginal matrix uses ADAPTIVE kernel smoothing (־± = BASE/גˆn, clamped
    to [0.02, 0.25]) ג€” heavy smoothing for sparse data, light for large n.
  ג€¢ KL-divergence only computed when BOTH conditioning levels have ג‰¥5
    transitions ג€” prevents noise from dominating the divergence ranking.
  ג€¢ Adjusted Rֲ² is required ג€” raw Rֲ² with nג‰ˆ10, p=3 is meaningless.
  ג€¢ HRV sentinel 511 ג†’ NaN.
  ג€¢ Data quality disclaimer when n < 20.
  ג€¢ Confidence tiers on Markov: HIGH (ג‰¥100), GOOD (ג‰¥30), MODERATE (ג‰¥15),
    PRELIMINARY (<15).
"""

from __future__ import annotations

import os
import json
import math
import logging
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import psycopg2
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import adfuller
from dotenv import load_dotenv
from analytics.markov_layer import compute_markov_layer
from analytics.stats_utils import (
    same_family, to_calendar, lag1_autocorr, adjusted_pearson,
    adjusted_pearson_arrays, benjamini_hochberg,
)
from analytics.data_hygiene import apply_data_hygiene
from analytics.training_load import daily_training_features, load_activities
from analytics.hypothesis_models import (
    fit_hypothesis_models, format_hypothesis_section, LOAD_COL,
)

try:
    from .db_utils import get_conn_str, with_sslmode
except ImportError:
    from db_utils import get_conn_str, with_sslmode

load_dotenv()

log = logging.getLogger("correlation_engine")


# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•
#  CONSTANTS
# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•

# Columns to skip when auto-discovering numeric metrics
SKIP_COLS = {
    "created_at", "updated_at", "date",
    "sleep_score_qualifier", "hrv_status", "tr_level",
    "sleep_start_local", "sleep_end_local",
}

# Rename tr_ abbreviations to human-readable names
RENAME_MAP = {
    "tr_sleep_score":       "training_sleep_score",
    "tr_sleep_score_pct":   "training_sleep_pct",
    "tr_recovery_time":     "training_recovery_hours",
    "tr_recovery_pct":      "training_recovery_pct",
    "tr_acute_load":        "training_acute_load",
    "tr_acwr_pct":          "training_load_ratio_pct",
    "tr_hrv_weekly_avg":    "training_hrv_weekly_avg",
    "tr_hrv_pct":           "training_hrv_pct",
    "tr_stress_history_pct": "training_stress_history_pct",
    "tr_sleep_history_pct": "training_sleep_history_pct",
}

# Key targets for conditioned AR(1) analysis
KEY_TARGETS = [
    "training_readiness", "sleep_score", "hrv_last_night",
    "stress_level", "bb_charged", "resting_hr",
    "vo2_max_running",
]

# Key metrics to include in the metric-ranges section of the summary
KEY_RANGE_METRICS = [
    "resting_hr", "sleep_score", "hrv_last_night", "stress_level",
    "training_readiness", "bb_charged", "bb_drained", "total_steps",
    "deep_sleep_sec", "rem_sleep_sec",
    "train_load", "train_ctl", "train_atl", "train_tsb", "train_acwr",
    "vo2_max_running", "vo2_max_running_delta", "acwr",
    "daily_load_acute", "daily_load_chronic",
    "race_time_5k", "race_time_5k_delta",
    "heat_acclimation_pct",
    # Derived metrics (Plews 2012, Esco 2025)
    "ln_hrv", "hrv_weekly_mean", "hrv_weekly_cv",
    # User-reported (wellness_log)
    "caffeine_intake", "alcohol_intake", "energy_level",
    "overall_stress_level", "workout_feeling", "muscle_soreness",
]

# Markov discretisation
N_BINS = 3
BIN_LABELS = ["LOW", "MED", "HIGH"]

# ACWR evidence-based thresholds (Gabbett 2016, BJSM, 2597 citations)
# Used instead of percentile bins for the acwr metric specifically.
ACWR_EDGES = [0, 0.8, 1.3, 1.5, 999]
ACWR_LABELS = ["UNDERTRAINED", "SWEET_SPOT", "HIGH_RISK", "DANGER"]

# Smoothing alpha for Markov transitions (must be same for marginal & conditional)
# Now adaptive: ־± = max(SMOOTH_ALPHA_MIN, SMOOTH_ALPHA_BASE / sqrt(n_transitions))
# This gives more smoothing when data is sparse and lets empirical
# distributions dominate as the dataset grows (neural-net flavoured
# kernel smoothing).
SMOOTH_ALPHA_BASE = 0.50   # numerator for ־± = base / גˆn
SMOOTH_ALPHA_MIN  = 0.02   # floor ג€” always keep a tiny uniform mix
SMOOTH_ALPHA_MAX  = 0.25   # ceiling ג€” cap smoothing for very small n

# Minimum transitions per conditioning level for KL to be computed
MIN_TRANSITIONS_KL = 5

# Statistical-control settings (review of 2026-12)
FDR_Q = 0.10            # Benjamini-Hochberg q threshold for flagging pairs
FLAG_ABS_R = 0.3        # ... and minimum effect size
MIN_N_MODEL = 40        # minimum complete cases for conditioned AR(1) models
N_PERMUTATIONS = 200    # circular-shift permutations for the KL null
MIN_IMPROVEMENT = 0.01   # conditioned AR(1): required adjusted-R2 gain over AR(1) on the same sample
MIN_N_PAIR = 30         # minimum complete pairs for a correlation to be tested at all


def _adaptive_alpha(n_transitions: int) -> float:
    """Compute kernel smoothing strength from sample size.

    ־± = clamp(BASE / גˆn, MIN, MAX)

    With 4 transitions  ג†’ ־± ג‰ˆ 0.25 (heavy smoothing, sparse data)
    With 10 transitions ג†’ ־± ג‰ˆ 0.16
    With 50 transitions ג†’ ־± ג‰ˆ 0.07
    With 200+           ג†’ ־± ג‰ˆ 0.04 (light smoothing, data speaks)
    """
    if n_transitions <= 0:
        return SMOOTH_ALPHA_MAX
    raw = SMOOTH_ALPHA_BASE / math.sqrt(n_transitions)
    return max(SMOOTH_ALPHA_MIN, min(SMOOTH_ALPHA_MAX, raw))

# Benchmark periods: (key, label, days)
# days=None ג†’ "current week" = Monday of this week ג†’ ref_date
# All others are rolling windows: ref_date גˆ’ (daysגˆ’1) ג†’ ref_date
BENCHMARK_PERIODS = [
    ("current_week",  "Current Week",    None),
    ("1_week",        "Last 7 Days",     7),
    ("2_weeks",       "Last 14 Days",    14),
    ("3_weeks",       "Last 21 Days",    21),
    ("1_month",       "Last 30 Days",    30),
    ("2_months",      "Last 60 Days",    60),
    ("3_months",      "Last 90 Days",    90),
    ("6_months",      "Last 180 Days",   180),
    ("1_year",        "Last 365 Days",   365),
]

# Exercise categories for body-part detection (shared — see constants.py)
try:
    from .constants import UPPER_BODY_CATS, LOWER_BODY_CATS  # noqa: E402
except ImportError:
    from constants import UPPER_BODY_CATS, LOWER_BODY_CATS  # noqa: E402


# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•
#  SCHEMA ג€” tables for stored results
# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•

CORRELATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matrix_summaries (
    id           SERIAL PRIMARY KEY,
    computed_at  DATE NOT NULL UNIQUE,
    summary_text TEXT NOT NULL,
    token_est    INTEGER NOT NULL
);
"""


# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•
#  ENGINE
# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•

class CorrelationEngine:
    """
    Orchestrates all four layers of correlation computation.
    Standalone ג€” uses psycopg2 directly, no external DatabaseManager.
    """

    def __init__(self, conn_str: Optional[str] = None):
        self.conn_str = with_sslmode(conn_str) if conn_str else get_conn_str()

    # ג”€ג”€ג”€ Schema bootstrap ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def bootstrap_schema(self):
        """Create engine tables if they don't exist."""
        conn = psycopg2.connect(self.conn_str)
        conn.autocommit = True
        cur = conn.cursor()
        for stmt in CORRELATION_SCHEMA_SQL.split(";"):
            stmt = stmt.strip()
            if stmt:
                cur.execute(stmt)
        cur.close()
        conn.close()

    # ג”€ג”€ג”€ MAIN ENTRY ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def compute_weekly(self, training_days: Optional[Dict] = None) -> str:
        """
        Run the full pipeline and return the agent-ready summary.

        Parameters
        ----------
        training_days : dict, optional
            {date: {intensity, hard_minutes, has_upper, has_lower, ...}}
            from EnhancedGarminDataFetcher.classify_training_intensity().
            If None, training info is omitted from the summary.
        """
        log.info("\nCorrelation Engine - computing weekly matrices...")
        self.bootstrap_schema()
        run_result = self._compute_raw_with_status(training_days)
        summary = run_result["summary"]
        if run_result["analysis_status"] != "success":
            log.warning(
                "Weekly correlation status=%s (%s)",
                run_result["analysis_status"],
                ", ".join(run_result.get("degraded_reasons", [])) or "no details",
            )
        if summary:
            self._store_summary(summary)
            log.info("Correlation engine complete\n")
        return summary

    # Raw computation (no storage)
    def _compute_raw(self, training_days: Optional[Dict] = None, date_start=None, date_end=None) -> str:
        """Compatibility wrapper: return only summary text."""
        return self._compute_raw_with_status(
            training_days=training_days,
            date_start=date_start,
            date_end=date_end,
        )["summary"]

    def _compute_raw_with_status(
        self, training_days: Optional[Dict] = None, date_start=None, date_end=None
    ) -> Dict[str, Any]:
        """Run layers 0-3 and return summary plus analysis_status metadata.

        ``training_days`` (the fetcher's 7-day intensity classification) is now
        informational only (printed in the summary); model features come from
        the full-history ``activities``-derived columns added in layer 0.
        """
        result: Dict[str, Any] = {
            "summary": "",
            "analysis_status": "success",
            "degraded_reasons": [],
        }

        df, metrics = self._layer0_load_and_clean(date_start=date_start, date_end=date_end)
        if df is None or len(df) < 5:
            msg = "Not enough data for correlation analysis (need >= 5 days)."
            log.info("   %s", msg)
            result["summary"] = msg
            result["analysis_status"] = "degraded"
            result["degraded_reasons"] = ["insufficient_daily_rows"]
            return result

        n_days = len(df)
        hygiene = getattr(df, "attrs", {}).get("hygiene")
        training_for_summary = None
        if training_days:
            def _to_date(val):
                if isinstance(val, str):  # classify_training_intensity keys are ISO strings
                    return date.fromisoformat(val[:10])
                if hasattr(val, "date"):
                    return val.date()
                return val

            min_date = _to_date(df["date"].min())
            max_date = _to_date(df["date"].max())
            training_for_summary = {d: v for d, v in training_days.items()
                                    if min_date <= _to_date(d) <= max_date} or None

        # Calendar-indexed frame (full daily DatetimeIndex): every shift is calendar-based.
        data = to_calendar(df[["date", *metrics]])
        data_with_date = df[["date", *metrics]].copy()

        self._pair_diag = {}
        try:
            sig_pairs, lag1_results = self._layer1_pearson(data, metrics)
            normality = self._layer2a_normality(data, metrics)
            ar1_results = self._layer2b_ar1(data, metrics)
            anomalies = self._layer2c_anomalies(df, data, metrics)
            cond_ar1_results = self._layer2d_conditioned_ar1(data, metrics, normality)
            rolling_corr_results = self._layer2f_rolling_correlation(data, sig_pairs)
            multi_lag_results = self._multi_lag_carryover(data, metrics)
        except Exception as e:
            log.exception("Core correlation layers failed: %s", e)
            result["summary"] = f"Correlation analysis failed: {e}"
            result["analysis_status"] = "failed"
            result["degraded_reasons"] = ["core_layer_failure"]
            return result
        pair_diag = dict(getattr(self, "_pair_diag", {}) or {})

        hypothesis: Dict[str, Any] = {"rows": [], "n_tests": 0, "skipped": []}
        try:
            if LOAD_COL in data.columns:
                hypothesis = fit_hypothesis_models(data)
        except Exception as e:
            log.warning("Hypothesis models failed; continuing in degraded mode: %s", e)
            result["analysis_status"] = "degraded"
            result["degraded_reasons"].append("hypothesis_models_failed")

        replication = None
        try:
            replication = self._split_half_replication(data, sig_pairs, lag1_results)
        except Exception as e:
            log.warning("Split-half replication failed: %s", e)

        markov_results: List[Dict[str, Any]] = []
        try:
            markov_results = self._layer2e_markov(data_with_date, metrics, normality)
        except Exception as e:
            log.warning("Markov/KL layer failed; continuing in degraded mode: %s", e)
            result["analysis_status"] = "degraded"
            result["degraded_reasons"].append("markov_layer_failed")

        summary = self._layer3_summary(
            df,
            n_days,
            metrics,
            sig_pairs,
            lag1_results,
            normality,
            ar1_results,
            anomalies,
            cond_ar1_results,
            markov_results,
            rolling_corr_results,
            multi_lag_results,
            training_for_summary,
            hygiene=hygiene,
            hypothesis=hypothesis,
            replication=replication,
            pair_diag=pair_diag,
        )

        if result["degraded_reasons"]:
            summary = (
                f"{summary}\n\n[ANALYSIS STATUS]\n"
                f"  status={result['analysis_status']}\n"
                f"  reasons={', '.join(result['degraded_reasons'])}"
            )

        n_normal = sum(1 for s, _ in normality.values() if s == "normal")
        n_nonnorm = sum(1 for s, _ in normality.values() if s == "non_normal")
        n_markov_reliable = sum(1 for mr in markov_results if mr["confidence"] in ("HIGH", "GOOD"))
        n_kl_sig = sum(1 for mr in markov_results if mr.get("kl_significant"))
        log.info(
            "\n   COMPUTATION DIGEST (%s, %d days)\n"
            "   Layer 0 Load & Clean    : %d metrics\n"
            "   Layer 1a Same-day       : %d flagged pairs (FDR)\n"
            "   Layer 1b Lag-1          : %d flagged predictors (FDR)\n"
            "   Layer 2a Normality      : %d normal, %d non-normal\n"
            "   Layer 2b AR(1)          : %d models\n"
            "   Layer 2c Anomalies      : %d anomalies\n"
            "   Layer 2d Cond AR        : %d models\n"
            "   Hypothesis models       : %d tested coefficients\n"
            "   Layer 2e Markov + KL    : %d models (%d reliable, %d KL findings p<0.05)\n"
            "   Layer 3 Summary         : %d chars (~%d tokens)",
            f"{df['date'].min()} -> {df['date'].max()}",
            n_days,
            len(metrics),
            len(sig_pairs),
            len(lag1_results),
            n_normal,
            n_nonnorm,
            len(ar1_results),
            len(anomalies),
            len(cond_ar1_results),
            hypothesis.get("n_tests", 0),
            len(markov_results),
            n_markov_reliable,
            n_kl_sig,
            len(summary),
            len(summary) // 4,
        )

        result["summary"] = summary
        # Attach raw layer data for storage (JSON-safe)
        result["raw_results"] = {
            "pearson_pairs": [self._pair_json(p) for p in sig_pairs] if sig_pairs else [],
            "lag1_pairs": [self._pair_json(l) for l in lag1_results] if lag1_results else [],
            "ar1_results": {a[0]: {"phi": float(a[1]), "r2": float(a[2])}
                            for a in ar1_results} if ar1_results else {},
            "n_anomalies": len(anomalies),
            "n_cond_ar1": len(cond_ar1_results),
            "n_markov": len(markov_results),
            "n_metrics": len(metrics),
            "n_days": n_days,
            "pair_diag": pair_diag,
            "hygiene": {k: v for k, v in (hygiene or {}).items() if k != "masked_dates"},
            "hypothesis_models": hypothesis.get("rows", []),
            "replication": ({k: v for k, v in replication.items() if k != "rows"} | {
                "rows": [r for r in replication["rows"] if r["replicated"]]}) if replication else None,
            "kl_findings": [
                {"target": m["target"], "cond": m["best_cond"], "kl": float(m["best_kl"]),
                 "perm_p": m["perm_p"], "perm_q": m.get("perm_q"),
                 "n_perm": m.get("n_perm", 0)}
                for m in markov_results if m.get("kl_significant")
            ],
        }
        return result

    @staticmethod
    def _pair_json(p: Tuple) -> Dict[str, Any]:
        out = {"m1": p[0], "m2": p[1], "r": float(p[2]),
               "p": float(p[3]) if len(p) > 3 else 0.0,
               "n": int(p[4]) if len(p) > 4 else 0}
        if len(p) > 5:
            out["q"] = float(p[5])
        if len(p) > 6:
            out["n_eff"] = round(float(p[6]), 1)
        return out

    def _get_data_range(self):
        """Return (earliest_date, latest_date, total_days) from daily_metrics."""
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        cur.execute(
            "SELECT MIN(date), MAX(date), COUNT(DISTINCT date) FROM daily_metrics"
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row[0] is None:
            return None, None, 0
        return row[0], row[1], row[2]

    # ג”€ג”€ג”€ Benchmark entry point ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def compute_benchmarks(self, training_days: Optional[Dict] = None,
                           ref_date=None) -> Dict[str, Any]:
        """Compute correlation matrices for every benchmark period that
        has sufficient data (ג‰¥5 days).

        Benchmark windows (all ending at *ref_date*):
          current_week  = Monday of this week ג†’ today (may be partial)
          1_week        = last 7 days
          2_weeks       = last 14 days
          ג€¦up to 1_year = last 365 days

        Returns
        -------
        dict with keys:
            benchmarks : {period_key: summary_text}
            available  : [period_keys that were computed]
            longest    : key of the longest computed period
            comparison : structured comparison text for comparator agent
            data_days  : total distinct days in the database
        """
        ref = ref_date or date.today()
        log.info(f"\nנ“ Correlation Engine ג€” benchmark analysis (ref {ref})ג€¦")
        self.bootstrap_schema()

        # 1. Discover data range
        earliest, latest, total_days = self._get_data_range()
        if earliest is None:
            log.info("   ג ן¸  No data in daily_metrics.")
            return {
                "benchmarks": {},
                "available": [],
                "longest": None,
                "comparison": "",
                "data_days": 0,
                "analysis_status": "failed",
                "status_by_period": {},
                "degraded_reasons": ["no_daily_metrics_data"],
            }
        log.info(f"   Data range: {earliest} ג†’ {latest}  ({total_days} distinct days)")

        # 2. Build candidate windows
        candidates: List[Tuple[str, str, date, date]] = []
        seen_ranges: set = set()  # deduplicate identical clamped ranges
        for key, label, days in BENCHMARK_PERIODS:
            if days is None:
                # Current week: Monday ג†’ ref
                monday = ref - timedelta(days=ref.weekday())
                ds, de = monday, ref
            else:
                ds = ref - timedelta(days=days - 1)
                de = ref

            # Clamp start to earliest available data
            actual_start = max(ds, earliest)
            # today's row is an incomplete partial day and is dropped in layer 0, so it
            # does not count towards a window's available days
            actual_end = min(de, latest, date.today() - timedelta(days=1))
            potential_days = (actual_end - actual_start).days + 1

            if potential_days < 5:
                log.info(f"   ג­ן¸  {label}: skipping ({potential_days} potential days, need ג‰¥5)")
                continue

            # Skip current_week if it would be identical to 1_week
            if key == "current_week":
                one_week_start = ref - timedelta(days=6)
                if ds <= one_week_start:
                    log.info(f"   ג­ן¸  {label}: same as Last 7 Days, skipping duplicate")
                    continue

            # Deduplicate: if clamped range is same as a previous candidate, skip
            range_key = (actual_start, actual_end)
            if range_key in seen_ranges:
                log.info(f"   ג­ן¸  {label}: same effective range as a shorter window, skipping")
                continue
            seen_ranges.add(range_key)

            candidates.append((key, label, ds, de))

        # 3. Compute each benchmark
        benchmarks: Dict[str, str] = {}
        computed: List[Tuple[str, str, date, date]] = []
        status_by_period: Dict[str, Dict[str, Any]] = {}
        all_reasons: List[str] = []
        overall_status = "success"

        for key, label, ds, de in candidates:
            log.info(f"\nג•ג• BENCHMARK: {label} ({ds} ג†’ {de}) ג•ג•")
            run_result = self._compute_raw_with_status(training_days, date_start=ds, date_end=de)
            benchmarks[key] = run_result["summary"]
            # Store raw results in correlation_results table
            self._store_correlation_result(
                window_label=label, date_start=ds, date_end=de,
                run_result=run_result,
            )
            period_status = run_result.get("analysis_status", "success")
            period_reasons = run_result.get("degraded_reasons", [])
            status_by_period[key] = {
                "analysis_status": period_status,
                "degraded_reasons": list(period_reasons),
            }
            if period_status == "failed":
                overall_status = "failed"
            elif period_status == "degraded" and overall_status != "failed":
                overall_status = "degraded"
            for reason in period_reasons:
                if reason not in all_reasons:
                    all_reasons.append(reason)
            computed.append((key, label, ds, de))

        # 4. Determine longest
        longest_key = None
        for key, *_ in reversed(computed):
            if status_by_period.get(key, {}).get("analysis_status") != "failed":
                longest_key = key
                break

        # 5. Build comparison
        comparison = self._build_benchmark_comparison(benchmarks, computed)

        # 6. Store the longest summary
        if longest_key and benchmarks.get(longest_key):
            self._store_summary(benchmarks[longest_key])
            log.info(f"   נ’¾ Stored summary for '{longest_key}' "
                     f"({len(benchmarks[longest_key])} chars) ג†’ matrix_summaries")

        # ג”€ג”€ Final overview ג”€ג”€
        log.info("\n" + "ג•" * 55)
        log.info("  BENCHMARK SUMMARY")
        log.info("ג•" * 55)
        for key, label, ds, de in computed:
            span = (de - ds).days + 1
            sz = len(benchmarks.get(key, ""))
            status = status_by_period.get(key, {}).get("analysis_status", "unknown")
            log.info(f"  ג“ {label:20s}  {span:3d} days  {sz:5d} chars  status={status}")
        log.info(f"  Stored to DB: {longest_key or 'none'}")
        log.info(f"  Comparison context: {len(comparison)} chars")
        log.info(f"  Overall analysis status: {overall_status}")
        log.info("ג•" * 55 + "\n")

        return {
            "benchmarks": benchmarks,
            "available": [c[0] for c in computed],
            "longest": longest_key,
            "comparison": comparison,
            "data_days": total_days,
            "analysis_status": overall_status,
            "status_by_period": status_by_period,
            "degraded_reasons": all_reasons,
        }

    # ג”€ג”€ג”€ Legacy multi-period wrapper ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def compute_multi_period(self, training_days: Optional[Dict] = None,
                              week1_start=None, week1_end=None,
                              week2_start=None, week2_end=None) -> Dict[str, str]:
        """
        Compute matrices for week1, week2, combined 2-week, and comparison.
        Returns dict with keys: week1, week2, combined, comparison.
        """
        log.info("\nנ“ Correlation Engine ג€” multi-period analysisג€¦")
        self.bootstrap_schema()

        results: Dict[str, str] = {}

        log.info("\nג•ג•ג• Week 1 ג•ג•ג•")
        results["week1"] = self._compute_raw(training_days,
                                              date_start=week1_start,
                                              date_end=week1_end)

        log.info("\nג•ג•ג• Week 2 ג•ג•ג•")
        results["week2"] = self._compute_raw(training_days,
                                              date_start=week2_start,
                                              date_end=week2_end)

        log.info("\nג•ג•ג• Combined 2-week ג•ג•ג•")
        results["combined"] = self._compute_raw(training_days,
                                                 date_start=week1_start,
                                                 date_end=week2_end)

        results["comparison"] = self._build_comparison(
            results["week1"], results["week2"], results["combined"]
        )

        self._store_summary(results["combined"])

        # ג”€ג”€ Multi-period overview ג”€ג”€
        log.info("\n" + "ג•" * 55)
        log.info("  MULTI-PERIOD SUMMARY")
        log.info("ג•" * 55)
        log.info(f"  ג“ Week 1    : {len(results['week1']):5d} chars")
        log.info(f"  ג“ Week 2    : {len(results['week2']):5d} chars")
        log.info(f"  ג“ Combined  : {len(results['combined']):5d} chars")
        log.info(f"  ג“ Comparison: {len(results['comparison']):5d} chars")
        log.info(f"  Stored to DB: combined ({len(results['combined'])} chars)")
        log.info("ג•" * 55 + "\n")
        return results

    # ג”€ג”€ג”€ Comparison builder ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _build_comparison(self, summary_w1: str, summary_w2: str,
                           summary_combined: str) -> str:
        """Build a structured comparison between week1 and week2 matrices.

        Includes FULL per-week summaries and the combined 2-week summary
        so the comparator agent can do real quantitative comparison.
        """
        lines: List[str] = []
        lines.append("=== WEEK-OVER-WEEK MATRIX COMPARISON ===\n")

        # ג”€ג”€ Full Week 1 matrix ג”€ג”€
        lines.append("=" * 50)
        lines.append("[WEEK 1 ג€” FULL CORRELATION MATRIX]")
        lines.append("=" * 50)
        lines.append(summary_w1)
        lines.append("")

        # ג”€ג”€ Full Week 2 matrix ג”€ג”€
        lines.append("=" * 50)
        lines.append("[WEEK 2 ג€” FULL CORRELATION MATRIX]")
        lines.append("=" * 50)
        lines.append(summary_w2)
        lines.append("")

        # ג”€ג”€ Full Combined 2-week matrix ג”€ג”€
        lines.append("=" * 50)
        lines.append("[COMBINED 2-WEEK ג€” FULL CORRELATION MATRIX]")
        lines.append("=" * 50)
        lines.append(summary_combined)
        lines.append("")

        # ג”€ג”€ Instructions ג”€ג”€
        lines.append("=" * 50)
        lines.append("[INSTRUCTIONS FOR COMPARATOR AGENT]")
        lines.append("=" * 50)
        lines.append("You have the FULL matrices for Week 1, Week 2, and the")
        lines.append("combined 2-week period above. Compare them quantitatively:\n")
        lines.append("1. Pearson pairs: which correlations strengthened/weakened?")
        lines.append("   Compare the actual r values side by side.")
        lines.append("2. Next-day predictors: did the same variables remain predictive?")
        lines.append("   Compare r values and sample sizes.")
        lines.append("3. AR(1) persistence: compare Rֲ² values for each metric.")
        lines.append("   A change of >0.10 in Rֲ² is meaningful.")
        lines.append("4. Markov transitions: compare state stickiness (diagonal probs).")
        lines.append("   Note the number of transitions in each week.")
        lines.append("5. KL-divergence: compare KL values and conditioning metrics.")
        lines.append("   A shift of >0.03 is meaningful.")
        lines.append("6. Metric ranges: compare means, stds, min/max side by side.")
        lines.append("   Changes >10% or >1 std are meaningful.")
        lines.append("7. STABILITY: findings in BOTH weeks AND combined = high confidence.")
        lines.append("   Findings in only one week = preliminary / evolving.")
        lines.append("8. If a week has too few data points for a section, note that")
        lines.append("   the absence is due to DATA SPARSITY, not physiological change.")

        return "\n".join(lines)

    # ג”€ג”€ג”€ Benchmark comparison builder ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _build_benchmark_comparison(self, benchmarks: Dict[str, str],
                                     computed: List[Tuple[str, str, date, date]]) -> str:
        """Build a structured comparison across ALL computed benchmark periods.

        Includes FULL summaries for every period so the comparator agent
        can do genuine quantitative cross-timeframe comparison.
        """
        if not computed:
            return "No benchmark periods were computed (insufficient data)."

        lines: List[str] = []
        lines.append("=== MULTI-SCALE BENCHMARK COMPARISON ===")
        lines.append(f"Computed {len(computed)} benchmark periods:\n")

        # ג”€ג”€ Coverage table ג”€ג”€
        for key, label, ds, de in computed:
            span = (de - ds).days + 1
            lines.append(f"  ג€¢ {label:20s}  {ds} ג†’ {de}  ({span} days)")
        lines.append("")

        # ג”€ג”€ Full summaries for each period ג”€ג”€
        for key, label, ds, de in computed:
            span = (de - ds).days + 1
            lines.append("=" * 60)
            lines.append(f"[{label.upper()} ({ds} ג†’ {de}, {span} days) ג€” "
                         f"FULL CORRELATION MATRIX]")
            lines.append("=" * 60)
            lines.append(benchmarks.get(key, "(not computed)"))
            lines.append("")

        # ג”€ג”€ Instructions for comparator ג”€ג”€
        lines.append("=" * 60)
        lines.append("[INSTRUCTIONS FOR COMPARATOR AGENT]")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"You have FULL correlation matrices for {len(computed)}")
        lines.append("benchmark periods above. Your job is CROSS-TIMEFRAME")
        lines.append("STABILITY ANALYSIS ג€” how do statistical patterns evolve")
        lines.append("as the analysis window grows?\n")

        lines.append("AVAILABLE WINDOWS:")
        for key, label, ds, de in computed:
            span = (de - ds).days + 1
            lines.append(f"  ג€¢ {label} ג€” {span} days of data")
        lines.append("")

        lines.append("REQUIRED ANALYSIS:")
        lines.append("")
        lines.append("1. CORRELATION EVOLUTION: For the strongest Pearson pairs,")
        lines.append("   track how r values change across benchmark windows.")
        lines.append("   Example: resting_hr ֳ— bb_charged: 7d r=-0.91, 14d r=-0.96,")
        lines.append("   30d r=-0.88 ג†’ STABLE across scales.")
        lines.append("   A change of >0.15 in r IS meaningful.")
        lines.append("")
        lines.append("2. PREDICTOR STABILITY: Do next-day predictors remain")
        lines.append("   significant at longer windows? Rising n should improve")
        lines.append("   reliability. Track r and n across windows.")
        lines.append("")
        lines.append("3. PERSISTENCE EVOLUTION: Compare AR(1) Rֲ² at each window.")
        lines.append("   Metrics with CONSISTENT Rֲ² across windows are truly")
        lines.append("   persistent. A change >0.10 is meaningful.")
        lines.append("")
        lines.append("4. MARKOV & KL MATURATION: These need more data.")
        lines.append("   Note which window first produces Markov/KL results")
        lines.append("   (the \"emergence window\"). Below 20 transitions = PRELIMINARY.")
        lines.append("")
        lines.append("5. METRIC RANGES: How do means and variability change")
        lines.append("   across windows? Useful for spotting recent shifts vs")
        lines.append("   long-term baselines.")
        lines.append("")
        lines.append("6. REPLICATION (NOT cross-window agreement):")
        lines.append("   The windows above are NESTED (every window ends today and the long")
        lines.append("   windows contain the short ones), so a finding appearing in several")
        lines.append("   windows is mostly the same data counted repeatedly. It is NOT replication.")
        lines.append("   Use ONLY the [SPLIT-HALF REPLICATION] section of each long window and the")
        lines.append("   split-half flag on the [STATED-HYPOTHESIS MODELS] rows:")
        lines.append("   - REPLICATED: same sign and p<0.05 in BOTH non-overlapping halves of")
        lines.append("     the history -> supported.")
        lines.append("   - NOT REPLICATED: report as unconfirmed / exploratory.")
        lines.append("   - SPARSE: window too short (<60 days) to split -> no replication claim.")
        lines.append("   Window-to-window changes in r are descriptive (recent vs long baseline).")
        lines.append("")
        lines.append("7. KEY INSIGHT: Prefer the stated-hypothesis models (FDR-controlled, HAC")
        lines.append("   errors, calendar lags) over exploratory screening lists. Short windows")
        lines.append("   (<30 days) have too little data for reliable pair screening.")

        return "\n".join(lines)

    def _extract_section(self, summary: str, section_name: str) -> str:
        """Extract a named section from a summary string."""
        marker = f"[{section_name}"
        start = summary.find(marker)
        if start < 0:
            return ""
        next_bracket = summary.find("\n[", start + 1)
        if next_bracket < 0:
            return summary[start:].strip()
        return summary[start:next_bracket].strip()

    # ג”€ג”€ג”€ LAYER 0: Load + Clean ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer0_load_and_clean(self, date_start=None,
                                date_end=None) -> Tuple[Optional[pd.DataFrame], List[str]]:
        """Load daily_metrics, apply quality fixes, discover numeric cols."""
        log.info("   Layer 0: loading dataג€¦")

        conn = psycopg2.connect(self.conn_str)
        query = "SELECT * FROM daily_metrics"
        params: list = []
        clauses: list = []
        if date_start:
            clauses.append("date >= %s")
            params.append(date_start)
        if date_end:
            clauses.append("date <= %s")
            params.append(date_end)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY date"
        df = pd.read_sql_query(query, conn, params=params or None)

        # Also load wellness_log and nutrition_log for user-reported data
        try:
            df_wellness = pd.read_sql_query(
                "SELECT date, caffeine_intake, alcohol_intake, "
                "illness_severity, injury_severity, overall_stress_level, "
                "energy_level, workout_feeling, muscle_soreness "
                "FROM wellness_log ORDER BY date", conn
            )
        except Exception:
            df_wellness = pd.DataFrame()



        conn.close()

        if df.empty:
            return None, []

        log.info(f"   Loaded {len(df)} days ({df['date'].min()} ג†’ {df['date'].max()})")

        # All-NULL / NUMERIC columns arrive as object dtype (None/Decimal); make them
        # numeric so np.log etc. work.  Genuinely textual columns are left untouched.
        for _c in df.columns:
            if _c != "date" and df[_c].dtype == object:
                try:
                    df[_c] = pd.to_numeric(df[_c])
                except (ValueError, TypeError):
                    pass

        # Fix 0: Enforce daily continuity ג€” fill date gaps with NaN rows
        # so that .shift(1) and positional [1:]/[:-1] operations correctly
        # skip non-consecutive days (NaN pairs naturally drop via .dropna()).
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").asfreq("D").reset_index()
        n_filled = df.shape[0] - len(df.dropna(how="all", subset=[c for c in df.columns if c != "date"]))
        if n_filled > 0:
            log.info(f"   Inserted {n_filled} gap-fill rows for date continuity")

        # Data hygiene (analysis-time only; DB rows are never touched):
        # non-wear days -> NaN, today's partial row dropped. See analytics/data_hygiene.py.
        _raw_dates = df.loc[df.drop(columns=["date"]).notna().any(axis=1)
                            & (df["date"].dt.date < date.today()), "date"]
        df, hygiene = apply_data_hygiene(df)
        if df.empty or _raw_dates.empty:
            return None, []
        df = df.set_index("date").asfreq("D").reset_index()
        # dropping today can leave trailing gap-fill rows: end the window at the last real day
        df = df[df["date"] <= _raw_dates.max()].reset_index(drop=True)
        # Daytime wear evidence AFTER hygiene: watch-off days store steps/HR as real
        # zeros, so measuring this before masking turned them into 0-load "rest days".
        _obs_cols = [c for c in ("total_steps", "resting_hr") if c in df.columns]
        observed = df[_obs_cols].notna().any(axis=1) if _obs_cols else pd.Series(False, index=df.index)
        observed.index = pd.DatetimeIndex(df["date"])
        log.info("   Hygiene: masked %d non-wear days (%d full, %d daytime-only, %d night-only); "
                 "dropped %d partial day(s)",
                 hygiene["n_masked_total"], hygiene["n_masked_full"],
                 hygiene["n_masked_daytime_only"], hygiene.get("n_masked_night_only", 0),
                 hygiene["n_dropped_today"])

        # Merge wellness_log and nutrition_log (user-reported subjective data)
        if not df_wellness.empty:
            df_wellness["date"] = pd.to_datetime(df_wellness["date"])
            df = df.merge(df_wellness, on="date", how="left")
            n_wellness = df_wellness.shape[0]
            log.info(f"   Merged {n_wellness} wellness_log entries")



        # Fix 1: HRV sentinel 511 ג†’ NaN
        if "tr_hrv_weekly_avg" in df.columns:
            n_511 = (df["tr_hrv_weekly_avg"] == 511).sum()
            df.loc[df["tr_hrv_weekly_avg"] == 511, "tr_hrv_weekly_avg"] = np.nan
            if n_511 > 0:
                log.info(f"   Fixed {n_511} HRV sentinel values (511ג†’NaN)")



        # Fix 3: Rename tr_ abbreviations
        actual_renames = {k: v for k, v in RENAME_MAP.items() if k in df.columns}
        df.rename(columns=actual_renames, inplace=True)

        # Fix 4: Log-transform HRV (Esco 2025, Plews 2012)
        # RMSSD is right-skewed; lnRMSSD is standard in the literature.
        # Pearson assumes normality ג€” use lnRMSSD instead of raw HRV.
        # (bug fix: this used the all-NULL training_hrv_weekly_avg; HRV source is hrv_last_night)
        hrv_col = "hrv_last_night"
        if hrv_col in df.columns:
            df["ln_hrv"] = np.log(df[hrv_col].clip(lower=1))
            log.info("   Derived: ln_hrv (log-transformed HRV)")

        # Fix 5: Weekly HRV Mean + CV (Plews 2012, Esco 2025)
        # The coefficient of variation of HRV over a rolling 7-day window
        # is a stronger marker of recovery status than the mean alone.
        if "hrv_last_night" in df.columns:
            hrv_series = df["hrv_last_night"]
            rolling_mean = hrv_series.rolling(7, min_periods=3).mean()
            rolling_std = hrv_series.rolling(7, min_periods=3).std()
            df["hrv_weekly_mean"] = rolling_mean
            df["hrv_weekly_cv"] = (rolling_std / rolling_mean.clip(lower=1)) * 100
            log.info("   Derived: hrv_weekly_mean, hrv_weekly_cv (7-day rolling)")

        # Full-history training features from the activities table
        df = self._attach_training_features(df, observed)

        # Auto-discover numeric columns with ג‰¥5 non-null values
        candidate_cols = [
            c for c in df.columns
            if c not in SKIP_COLS
            and c not in {"training_intensity"}  # categorical
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        # Also skip any renamed SKIP targets
        renamed_skips = {RENAME_MAP.get(s, s) for s in SKIP_COLS}
        candidate_cols = [c for c in candidate_cols if c not in renamed_skips]

        metrics = [c for c in candidate_cols if df[c].notna().sum() >= 5]
        log.info(f"   {len(metrics)} metrics with ג‰¥5 data points")

        df.attrs["hygiene"] = hygiene
        return df, metrics

    def _attach_training_features(self, df: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
        """Join full-history daily training features computed from ``activities``.

        Replaces the zero-filled 7-day ``training_days`` columns. Failures are
        non-fatal (columns simply absent).
        """
        try:
            conn = psycopg2.connect(self.conn_str)
            try:
                act = load_activities(conn)
            finally:
                conn.close()
            idx = pd.DatetimeIndex(df["date"])
            feats = daily_training_features(act, idx, observed.reindex(idx))
            feats.index = df.index
            for c in feats.columns:
                df[c] = feats[c].values
            log.info("   Added %d training features from activities (full history)", feats.shape[1])
        except Exception as e:
            log.warning("   Training features unavailable: %s", e)
        return df

    # ג”€ג”€ג”€ LAYER 1: Pearson ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer1_pearson(self, data: pd.DataFrame,
                        metrics: List[str]) -> Tuple[List, List]:
        """Same-day + lag-1 Pearson correlations, FDR-controlled.

        * Pairs inside one measurement family (analytics.stats_utils.FAMILY_GROUPS,
          e.g. X_sec vs X_pct, steps vs distance, a metric vs its rolling mean)
          are definitional and never tested.
        * Lags are calendar based (``data`` is put on a full daily index first).
        * p-values use an effective sample size (Bartlett / Bayley-Hammersley,
          lag-1 autocorrelation of both series), then Benjamini-Hochberg q-values
          are computed across ALL tested same-day + lag-1 pairs of the window.
        * Pairs with fewer than MIN_N_PAIR complete days are not tested (so windows
          shorter than ~30 days produce no screening results by design).
        * A pair is flagged only if q < FDR_Q and |r| > FLAG_ABS_R.

        Returns (sig_pairs, lag1_results); each tuple is
        (m1, m2, r, p_adj, n, q, n_eff), sorted by |r|.
        """
        log.info("   Layer 1: Pearson correlations...")
        data = to_calendar(data)
        arr = {m: data[m].values.astype(float) for m in metrics}
        ac = {m: lag1_autocorr(data[m]) for m in metrics}

        tests: List[Tuple[str, str, str, Dict[str, float]]] = []
        n_family_skipped = 0
        for i, ci in enumerate(metrics):
            for cj in metrics[i + 1:]:
                if same_family(ci, cj):
                    n_family_skipped += 1
                    continue
                st = adjusted_pearson_arrays(arr[ci], arr[cj], ac[ci], ac[cj], min_n=MIN_N_PAIR)
                if st is not None:
                    tests.append(("same", ci, cj, st))
        for pred in metrics:
            xp = arr[pred][:-1]
            for tgt in metrics:
                if pred == tgt:
                    continue
                if same_family(pred, tgt):
                    n_family_skipped += 1
                    continue
                st = adjusted_pearson_arrays(xp, arr[tgt][1:], ac[pred], ac[tgt], min_n=MIN_N_PAIR)
                if st is not None:
                    tests.append(("lag1", pred, tgt, st))

        q = benjamini_hochberg([t[3]["p"] for t in tests])
        sig_pairs: List[Tuple] = []
        lag1_results: List[Tuple] = []
        naive = {"same": 0, "lag1": 0}
        n_tests = {"same": 0, "lag1": 0}
        for (kind, a, b, st), qi in zip(tests, q):
            n_tests[kind] += 1
            if st["p_naive"] < 0.05 and abs(st["r"]) > FLAG_ABS_R:
                naive[kind] += 1
            if qi < FDR_Q and abs(st["r"]) > FLAG_ABS_R:
                tup = (a, b, st["r"], st["p"], st["n"], float(qi), st["n_eff"])
                (sig_pairs if kind == "same" else lag1_results).append(tup)
        sig_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        lag1_results.sort(key=lambda x: abs(x[2]), reverse=True)

        self._pair_diag = {
            "n_tests_same": n_tests["same"], "n_tests_lag1": n_tests["lag1"],
            "n_family_excluded": n_family_skipped,
            "n_naive_flagged_same": naive["same"], "n_naive_flagged_lag1": naive["lag1"],
            "n_flagged_same": len(sig_pairs), "n_flagged_lag1": len(lag1_results),
        }
        log.info(f"   -> {len(sig_pairs)} same-day, {len(lag1_results)} lag-1 pairs "
                 f"(q<{FDR_Q}, |r|>{FLAG_ABS_R}; {len(tests)} tests, "
                 f"{n_family_skipped} definitional pairs excluded)")
        return sig_pairs, lag1_results

    # ג”€ג”€ג”€ LAYER 2a: Normality ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer2a_normality(self, data: pd.DataFrame,
                           metrics: List[str]) -> Dict[str, Tuple[str, float]]:
        """Shapiro-Wilk normality test for each metric.

        Tests Hג‚€: metric ~ Normal.  The W statistic measures how well
        the ordered sample matches expected normal order statistics:

            W = (־£ aבµ¢ x_(i))ֲ² / ־£ (xבµ¢ - xּ„)ֲ²

        Decision: p > 0.05 ג†’ assume normal, else non-normal.
        Non-normal metrics are preferred candidates for Markov analysis
        (Layer 2e) since their distributions benefit from state-based
        modelling over linear assumptions.

        Truncates to first 5 000 values (scipy limit).
        """
        log.info("   Layer 2a: normality testsג€¦")
        normality: Dict[str, Tuple[str, float]] = {}
        for m in metrics:
            vals = data[m].dropna()
            if len(vals) < 5:
                normality[m] = ("assumed_normal", 1.0)
            else:
                _, p = sp_stats.shapiro(vals.values[:5000])
                normality[m] = ("normal" if p > 0.05 else "non_normal", p)
        n_norm = sum(1 for s, _ in normality.values() if s == "normal")
        log.info(f"   ג“ {n_norm}/{len(metrics)} normal")
        return normality

    # ג”€ג”€ג”€ LAYER 2b: AR(1) ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer2b_ar1(self, data: pd.DataFrame,
                     metrics: List[str]) -> List[Tuple]:
        """First-order autoregressive model: does yesterday predict today?

        For each metric x, fits x_t = phi * x_{t-1} + c + e_t by OLS using
        CALENDAR lags: ``data`` is reindexed to a full daily index and shifted
        by one calendar day, so a gap never pairs non-adjacent days (the old
        positional shift on dropna()'d values did).

        Returns tuples (metric, phi, r2, p, n, is_stationary) sorted by R2.
        """
        log.info("   Layer 2b: AR(1) persistence...")
        data = to_calendar(data)
        results = []
        for m in metrics:
            s = data[m]
            pair = pd.DataFrame({"y": s, "x": s.shift(1)}).dropna()
            if len(pair) < 5:
                continue
            x = pair["x"].values
            y = pair["y"].values
            if np.std(x) < 1e-10 or np.std(y) < 1e-10:
                continue

            # ADF stationarity test (Daza 2018)
            is_stationary = True
            try:
                vals = s.dropna()
                if len(vals) >= 8:
                    adf_p = adfuller(vals.values, maxlag=1)[1]
                    is_stationary = adf_p < 0.05
            except Exception:
                pass  # fallback: assume stationary

            slope, intercept, r, p, se = sp_stats.linregress(x, y)
            results.append((m, slope, r**2, p, len(y), is_stationary))
        results.sort(key=lambda x: x[2], reverse=True)
        log.info(f"   -> {len(results)} AR(1) models")
        return results

    # ג”€ג”€ג”€ LAYER 2c: Anomalies ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer2c_anomalies(self, df: pd.DataFrame, data: pd.DataFrame,
                           metrics: List[str]) -> List[Tuple]:
        """Detect recent statistical anomalies via percentile thresholds.

        For each metric computes the 5th and 95th percentiles over the
        full window.  Flags the 3 most recent values that fall outside
        these bounds as anomalies, labelled HIGH (> p95) or LOW (< p5).

        Also reports the z-score for context:  z = (x גˆ’ ־¼) / ֿƒ

        Using percentiles instead of z-scores is distribution-agnostic
        ג€” works equally well for normal and skewed metrics (e.g. HRV).
        """
        anomalies = []
        for m in metrics:
            vals = data[m].dropna()
            if len(vals) < 5:
                continue
            mu, sd = vals.mean(), vals.std()
            if sd < 1e-10:
                continue
            p5 = np.percentile(vals, 5)
            p95 = np.percentile(vals, 95)
            recent = df[["date", m]].dropna().tail(3)
            for _, row in recent.iterrows():
                val = row[m]
                if val < p5 or val > p95:
                    z = (val - mu) / sd
                    direction = "HIGH" if val > p95 else "LOW"
                    anomalies.append((str(row["date"]), m, val, z, direction))
        return anomalies

    # ג”€ג”€ג”€ LAYER 2d: Conditioned AR(1) ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    @staticmethod
    def _ols_r2(X: np.ndarray, y: np.ndarray):
        """OLS via lstsq; returns (beta, r2, adj_r2)."""
        n, k = X.shape
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        ss_res = float(np.sum((y - X @ beta) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        p_vars = k - 1  # excluding intercept
        adj = 1 - (1 - r2) * (n - 1) / (n - p_vars - 1) if n > p_vars + 1 else float("nan")
        return beta, r2, adj

    def _layer2d_conditioned_ar1(self, data: pd.DataFrame,
                                  metrics: List[str],
                                  normality: Dict) -> List[Tuple]:
        """Multi-variable next-day prediction, compared on IDENTICAL samples.

        Level 1: x_t = b0*x_{t-1} + b1*z_{t-1} + c      (one conditioner z)
        Level 2: x_t = b0*x_{t-1} + b1*z1_{t-1} + b2*z2_{t-1} + c

        Fixes vs the original:
          * lags are calendar based (reindexed daily frame), not positional;
          * the AR(1)-only baseline is fitted on exactly the rows used by the
            conditioned model, so "improvement" = adjusted R2 difference on
            the same sample (not raw R2 on different samples);
          * models are ranked by ADJUSTED R2 and need n >= MIN_N_MODEL, so
            tiny-sample models (e.g. n=9 weight) can never lead;
          * conditioners in the same measurement family as the target are
            skipped (definitional).

        Only models whose adjusted R2 beats the same-sample AR(1) baseline are kept.
        Returns tuples
        (target, [conds], phi, beta_cond|None, r2, improvement_adj, n, r2_adj, r2_adj_baseline)
        sorted by adjusted R2. Selection among ~40 conditioners is NOT
        corrected: treat as descriptive, not inferential.
        """
        log.info("   Layer 2d: conditioned AR(1)...")
        data = to_calendar(data)
        targets_actual = []
        for t in KEY_TARGETS:
            if t in metrics:
                targets_actual.append(t)
            elif RENAME_MAP.get(t, t) in metrics:
                targets_actual.append(RENAME_MAP[t])

        results = []
        for target in targets_actual:
            y_full = data[target]
            y1_full = y_full.shift(1)
            other = [m for m in metrics if m != target and not same_family(target, m)]

            def _fit_set(conds):
                frame = pd.DataFrame({"y": y_full, "y1": y1_full})
                for c in conds:
                    frame[c] = data[c].shift(1)
                frame = frame.dropna()
                n = len(frame)
                if n < MIN_N_MODEL:
                    return None
                if frame["y1"].std() < 1e-10 or frame["y"].std() < 1e-10:
                    return None
                if any(frame[c].std() < 1e-10 for c in conds):
                    return None
                ones = np.ones(n)
                y = frame["y"].values
                try:
                    _, _, adj_base = self._ols_r2(np.column_stack([frame["y1"].values, ones]), y)
                    beta, r2, adj = self._ols_r2(
                        np.column_stack([frame["y1"].values] + [frame[c].values for c in conds] + [ones]), y)
                except np.linalg.LinAlgError:
                    return None
                return beta, r2, adj, adj_base, n

            level1_hits = []
            for cond in other:
                fit = _fit_set([cond])
                if fit is None:
                    continue
                beta, r2, adj, adj_base, n = fit
                if adj > 0.1 and adj - adj_base > MIN_IMPROVEMENT:
                    level1_hits.append((target, [cond], beta[0], beta[1], r2,
                                        adj - adj_base, n, adj, adj_base))
            level1_hits.sort(key=lambda x: x[7], reverse=True)
            results.extend(level1_hits[:5])

            if len(level1_hits) >= 2:
                top_conds = [h[1][0] for h in level1_hits[:5]]
                for a_i in range(len(top_conds)):
                    for b_i in range(a_i + 1, len(top_conds)):
                        c1, c2 = top_conds[a_i], top_conds[b_i]
                        if same_family(c1, c2):
                            continue
                        fit = _fit_set([c1, c2])
                        if fit is None:
                            continue
                        beta, r2, adj, adj_base, n = fit
                        if adj > 0.15 and adj - adj_base > MIN_IMPROVEMENT:
                            results.append((target, [c1, c2], beta[0], None, r2,
                                            adj - adj_base, n, adj, adj_base))

        results.sort(key=lambda x: x[7], reverse=True)
        log.info(f"   -> {len(results)} conditioned AR(1) models (n>={MIN_N_MODEL}, ranked by adjusted R2)")
        return results

    # ג”€ג”€ג”€ LAYER 2e: Markov + KL ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer2e_markov(self, data: pd.DataFrame, metrics: List[str],
                        normality: Dict) -> List[Dict]:
        """Markov transition matrices with permutation-tested KL conditioning."""
        skip = {m: {c for c in metrics if same_family(m, c)} for m in metrics}
        return compute_markov_layer(
            data=data,
            metrics=metrics,
            normality=normality,
            key_targets=KEY_TARGETS,
            rename_map=RENAME_MAP,
            n_bins=N_BINS,
            bin_labels=BIN_LABELS,
            acwr_edges=ACWR_EDGES,
            acwr_labels=ACWR_LABELS,
            min_transitions_kl=MIN_TRANSITIONS_KL,
            adaptive_alpha_fn=_adaptive_alpha,
            logger=log,
            n_perm=N_PERMUTATIONS,
            skip_conditioners=skip,
        )

    # ג”€ג”€ג”€ Multi-Lag Carryover Detection (Daza 2018) ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _multi_lag_carryover(self, data: pd.DataFrame,
                              metrics: List[str]) -> List[Tuple]:
        """Check lag-2 and lag-3 correlations for KEY_TARGETS.

        Calendar-based lags, definitional (same-family) pairs excluded,
        n_eff-adjusted p-values and BH-FDR across all lag-2/lag-3 tests of
        the window. Flagged when q < FDR_Q and |r| > FLAG_ABS_R.
        Returns tuples (predictor, target, lag, r, p_adj, n, q).
        """
        log.info("   Multi-lag carryover detection...")
        data = to_calendar(data)
        targets_actual = [
            RENAME_MAP.get(t, t) for t in KEY_TARGETS
            if RENAME_MAP.get(t, t) in metrics
        ]
        ac = {m: lag1_autocorr(data[m]) for m in metrics}
        tests = []
        for lag in [2, 3]:
            for predictor in metrics:
                xp = data[predictor].shift(lag).values.astype(float)
                for target in targets_actual:
                    if predictor == target or same_family(predictor, target):
                        continue
                    st = adjusted_pearson_arrays(xp, data[target].values.astype(float),
                                                 ac[predictor], ac[target], min_n=MIN_N_PAIR)
                    if st is not None:
                        tests.append((predictor, target, lag, st))
        q = benjamini_hochberg([t[3]["p"] for t in tests])
        results = [(a, b, lag, st["r"], st["p"], st["n"], float(qi))
                   for (a, b, lag, st), qi in zip(tests, q)
                   if qi < FDR_Q and abs(st["r"]) > FLAG_ABS_R]
        results.sort(key=lambda x: abs(x[3]), reverse=True)
        log.info(f"   -> {len(results)} multi-lag carryover pairs ({len(tests)} tests)")
        return results

    # ג”€ג”€ג”€ LAYER 2f: Rolling Correlation Stationarity ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer2f_rolling_correlation(self, data: pd.DataFrame,
                                      sig_pairs: List[Tuple]) -> List[Dict]:
        """Check whether top correlations are stable over time.

        For each of the top-10 flagged same-day pairs, compute a rolling
        30-CALENDAR-day Pearson r (needs >= 15 complete pairs per window).
        High variance of rolling-r means the relationship is non-stationary.

        Returns list of dicts with pair, mean_r, std_r and stability
        ("STABLE" std < 0.15, "MODERATE" std < 0.25, else "UNSTABLE").
        """
        log.info("   Layer 2f: rolling correlation stationarity...")
        data = to_calendar(data)
        results = []
        window = 30

        for a, b, r_overall, p, *_rest in sig_pairs[:10]:
            sub = data[[a, b]]
            if sub.dropna().shape[0] < window + 5 or len(sub) < window:
                continue
            rolling_r = []
            for start in range(len(sub) - window + 1):
                chunk = sub.iloc[start:start + window].dropna()
                if len(chunk) < 15:
                    continue
                if chunk[a].std() < 1e-10 or chunk[b].std() < 1e-10:
                    continue
                r_win, _ = sp_stats.pearsonr(chunk[a], chunk[b])
                rolling_r.append(r_win)

            if len(rolling_r) < 3:
                continue
            arr = np.array(rolling_r)
            std_r = float(np.std(arr))
            mean_r = float(np.mean(arr))

            if std_r < 0.15:
                stability = "STABLE"
            elif std_r < 0.25:
                stability = "MODERATE"
            else:
                stability = "UNSTABLE"

            results.append({
                "pair": (a, b),
                "mean_r": mean_r,
                "std_r": std_r,
                "stability": stability,
            })

        log.info(f"   -> {len(results)} rolling correlation checks")
        return results

    # --- Split-half replication (replaces the nested-window "ROBUST" rule) ---

    def _split_half_replication(self, data: pd.DataFrame, sig_pairs: List[Tuple],
                                lag1_results: List[Tuple], min_days: int = 60,
                                max_pairs: int = 250) -> Optional[Dict[str, Any]]:
        """Replication check on NON-OVERLAPPING halves of the window.

        The benchmark windows are nested (all end today), so agreement across
        them is not replication. Instead each flagged pair is re-estimated in
        the first and second half of the window separately (n_eff-adjusted p);
        REPLICATED = same sign as the full-window r AND p < 0.05 in both halves.
        Returns None if the window has fewer than ``min_days`` days.
        """
        data = to_calendar(data)
        if len(data) < min_days:
            return None
        mid = len(data) // 2
        halves = (data.iloc[:mid], data.iloc[mid:])
        rows = []
        for kind, pairs in (("same_day", sig_pairs), ("lag1", lag1_results)):
            for tup in pairs[:max_pairs]:
                a, b, r_full = tup[0], tup[1], tup[2]
                est = []
                for h in halves:
                    x = h[a].shift(1) if kind == "lag1" else h[a]
                    est.append(adjusted_pearson(x, h[b]))
                ok = all(e is not None for e in est)
                rep = bool(ok and all(np.sign(e["r"]) == np.sign(r_full) and e["p"] < 0.05 for e in est))
                rows.append({
                    "kind": kind, "m1": a, "m2": b, "r_full": float(r_full),
                    "r1": est[0]["r"] if est[0] else None, "p1": est[0]["p"] if est[0] else None,
                    "r2": est[1]["r"] if est[1] else None, "p2": est[1]["p"] if est[1] else None,
                    "replicated": rep,
                })
        return {
            "first_half": f"{halves[0].index[0].date()}..{halves[0].index[-1].date()}",
            "second_half": f"{halves[1].index[0].date()}..{halves[1].index[-1].date()}",
            "n_checked": len(rows),
            "n_replicated": sum(1 for r in rows if r["replicated"]),
            "rows": rows,
        }

    # ג”€ג”€ג”€ LAYER 3: Agent Summary ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _layer3_summary(self, df, n_days, metrics, sig_pairs, lag1_results,
                        normality, ar1_results, anomalies,
                        cond_ar1_results, markov_results,
                        rolling_corr_results, multi_lag_results,
                        training_days, hygiene=None, hypothesis=None,
                        replication=None, pair_diag=None) -> str:
        """Build natural-language summary for agent consumption."""
        log.info("   Layer 3: building agent summary...")
        lines: List[str] = []
        hypothesis = hypothesis or {"rows": []}
        pair_diag = pair_diag or {}

        lines.append(f"=== CORRELATION MATRIX ANALYSIS ({df['date'].max()}) ===")
        lines.append(f"Data: {n_days} calendar days, {len(metrics)} numeric metrics")

        if n_days < 21:
            lines.append(
                f"NOTE*: Only {n_days} days of data collected so far. "
                f"All multi-variable models are PRELIMINARY - treat R2 values "
                f"and transition probabilities as directional, not definitive. "
                f"Confidence improves significantly after 21+ days."
            )
        lines.append("")

        # Data hygiene
        if hygiene:
            lines.append("[DATA HYGIENE]")
            lines.append(
                f"  Non-wear days masked to missing (not deleted): {hygiene.get('n_masked_total', 0)} "
                f"({hygiene.get('n_masked_full', 0)} full-day, "
                f"{hygiene.get('n_masked_daytime_only', 0)} daytime-only, "
                f"{hygiene.get('n_masked_night_only', 0)} night-only); "
                f"today's partial row dropped: {hygiene.get('n_dropped_today', 0)}."
            )
            lines.append("  Rule: no sleep record and steps<1000 (or no steps) -> all wearable metrics missing; "
                         "no sleep record but steps>=1000 -> overnight metrics (sleep, HRV, bb_charged, "
                         "resting/min HR) missing; steps<1000 with sleep -> daytime metrics missing.")
            lines.append("")

        # Stated-hypothesis models (primary evidence)
        lines.extend(format_hypothesis_section(hypothesis, n_days))

        lines.append("[HOW TO READ THE SCREENING SECTIONS BELOW]")
        lines.append(
            f"  Screening results are EXPLORATORY. Definitional pairs (same measurement family) are excluded, "
            f"p-values use an autocorrelation-adjusted effective sample size, and a pair is listed only if "
            f"BH-FDR q<{FDR_Q} across all {pair_diag.get('n_tests_same', 0) + pair_diag.get('n_tests_lag1', 0)} "
            f"tested pairs of this window and |r|>{FLAG_ABS_R}. "
            f"Cross-window agreement is NOT replication (windows are nested); see [SPLIT-HALF REPLICATION]."
        )
        if pair_diag:
            lines.append(
                f"  Flagged: {pair_diag.get('n_flagged_same', 0)} same-day, {pair_diag.get('n_flagged_lag1', 0)} "
                f"next-day (naive p<0.05 & |r|>{FLAG_ABS_R} would have flagged "
                f"{pair_diag.get('n_naive_flagged_same', 0)} and {pair_diag.get('n_naive_flagged_lag1', 0)})."
            )
        lines.append("")

        # Training intensity (fetch-window classification, informational)
        if training_days:
            lines.append("[TRAINING INTENSITY CLASSIFICATION (recent fetch window, informational)]")
            lines.append("  Rules: gym >30min = HARD, running HR>130 = HARD, "
                         "basketball >30min = HARD")
            lines.append("  Body part detection from Garmin exercise sets "
                         "(PULL_UP/ROW = UPPER, SQUAT/LUNGE = LOWER)")
            for d in sorted(training_days.keys()):
                info = training_days[d]
                body = []
                if info.get("has_upper"):
                    body.append("UPPER")
                if info.get("has_lower"):
                    body.append("LOWER")
                body_str = "+".join(body) if body else "none"
                types = ", ".join(info.get("activity_types", []))
                lines.append(
                    f"  {d}: {info['intensity']} "
                    f"({info['hard_minutes']:.0f}min hard, "
                    f"body={body_str}, types={types})"
                )
            lines.append("")

        # Same-day correlations
        lines.append("[SAME-DAY CORRELATIONS (FDR-flagged, strongest pairs)]")
        if not sig_pairs:
            lines.append("  none survive FDR control in this window")
        for a, b, r, p, *rest in sig_pairs[:12]:
            n = rest[0] if rest else None
            q = rest[1] if len(rest) > 1 else None
            n_eff = rest[2] if len(rest) > 2 else None
            arrow = "UP/UP" if r > 0 else "UP/DOWN"
            n_str = f", n={n}" if n is not None else ""
            q_str = f", q={q:.3f}" if q is not None else ""
            ne_str = f", n_eff={n_eff:.0f}" if n_eff is not None else ""
            lines.append(f"  {arrow} {a} x {b}: r={r:+.3f} (p_adj={p:.4f}{q_str}{n_str}{ne_str})")
        if sig_pairs:
            top_a, top_b, top_r = sig_pairs[0][0], sig_pairs[0][1], sig_pairs[0][2]
            direction = "positively" if top_r > 0 else "inversely"
            lines.append(f"  => Strongest same-day link: {top_a} and {top_b} move {direction} together")
        lines.append("")

        # Next-day predictors
        lines.append("[NEXT-DAY PREDICTORS (what yesterday predicts about today; FDR-flagged)]")
        if not lag1_results:
            lines.append("  none survive FDR control in this window")
        for pred, tgt, r, p, n, *rest in lag1_results[:8]:
            q_str = f", q={rest[0]:.3f}" if rest else ""
            lines.append(f"  {pred} -> {tgt}: r={r:+.3f} (p_adj={p:.4f}{q_str}, n={n})")
        if lag1_results:
            top_pred, top_tgt = lag1_results[0][0], lag1_results[0][1]
            lines.append(f"  => Yesterday's {top_pred} is the strongest predictor of today's {top_tgt}")
        lines.append("")

        # AR(1) persistence
        lines.append("[AUTOREGRESSIVE PERSISTENCE (calendar-day lags)]")
        for entry in ar1_results[:8]:
            m, phi, r2, p, n = entry[:5]
            is_stationary = entry[5] if len(entry) > 5 else True
            label = ("strong" if r2 > 0.4
                     else ("moderate" if r2 > 0.15 else "weak"))
            flag = "" if is_stationary else " [TREND-DOMINATED]"
            lines.append(f"  {m}: phi={phi:+.3f}, R2={r2:.3f} ({label}), n={n}{flag}")
        lines.append("")

        # Distributions
        normal_m = [m for m, (s, _) in normality.items() if s == "normal"]
        nonnorm_m = [m for m, (s, _) in normality.items() if s == "non_normal"]
        lines.append("[DISTRIBUTIONS]")
        lines.append(f"  {len(normal_m)} normal, {len(nonnorm_m)} non-normal"
                     f" (incl: {', '.join(nonnorm_m[:5])})")
        lines.append("")

        # Anomalies
        if anomalies:
            lines.append("[RECENT ANOMALIES (last 3 days, outside 5th/95th percentile)]")
            for dt, m, val, z, d in anomalies:
                lines.append(f"  {dt} - {m}={val:.1f} (z={z:+.2f}, {d})")
            lines.append("")

        # Multi-lag carryover
        if multi_lag_results:
            lines.append("[MULTI-DAY CARRYOVER (lag-2 and lag-3, FDR-flagged)]")
            for pred, tgt, lag, r, p, n, *rest in multi_lag_results:
                q_str = f", q={rest[0]:.3f}" if rest else ""
                lines.append(
                    f"  {pred} -> {tgt} (lag-{lag}): r={r:+.3f} (p_adj={p:.4f}{q_str}, n={n})"
                )
            lines.append("")

        # Rolling correlation stability
        if rolling_corr_results:
            lines.append("[CORRELATION STABILITY (30-day rolling window)]")
            for rc in rolling_corr_results:
                a, b = rc["pair"]
                lines.append(
                    f"  {a} x {b}: mean_r={rc['mean_r']:+.3f}, "
                    f"std={rc['std_r']:.3f} ({rc['stability']})"
                )
            lines.append("")

        # Split-half replication
        lines.append("[SPLIT-HALF REPLICATION (the only replication evidence)]")
        if replication is None:
            lines.append("  Window too short (<60 days) to split into two non-overlapping halves; "
                         "no replication claim possible.")
        else:
            lines.append(
                f"  First half {replication['first_half']} vs second half {replication['second_half']} "
                f"(non-overlapping). REPLICATED = same sign and p<0.05 in BOTH halves."
            )
            lines.append(
                f"  {replication['n_replicated']} of {replication['n_checked']} FDR-flagged pairs replicate."
            )
            for r in [x for x in replication["rows"] if x["replicated"]][:10]:
                lines.append(
                    f"  REPLICATED {r['kind']}: {r['m1']} {'->' if r['kind']=='lag1' else 'x'} {r['m2']}: "
                    f"r_full={r['r_full']:+.2f}, half1 r={r['r1']:+.2f}, half2 r={r['r2']:+.2f}"
                )
        lines.append("")

        # Conditioned AR(1)
        lines.append("[CONDITIONED AR(1) - MULTI-VARIABLE NEXT-DAY PREDICTION (descriptive)]")
        lines.append(f"  Ranked by ADJUSTED R2 (n>={MIN_N_MODEL}); improvement = adjusted R2 minus the AR(1)-only "
                     "model fitted on the identical rows. Not corrected for choosing among many conditioners.")
        for entry in cond_ar1_results[:10]:
            target, conds, phi, beta_c, r2, improv, n = entry[:7]
            r2_adj = entry[7] if len(entry) > 7 else r2
            cond_str = " + ".join(conds)
            if improv > 0.05:
                interp = f"adding {cond_str} improves adjusted R2 by {improv:+.3f}"
            elif improv > 0:
                interp = f"{cond_str} adds slight predictive value"
            else:
                interp = f"{cond_str} does not help beyond lag"
            lines.append(
                f"  {target} ~ lag + {cond_str}: adj R2={r2_adj:.3f} (R2={r2:.3f}; "
                f"{improv:+.3f} vs AR(1) on same sample, n={n}) - {interp}"
            )
        lines.append("")

        # Markov transitions
        lines.append("[MARKOV STATE TRANSITIONS]")
        lines.append("  Each metric split into LOW/MED/HIGH by percentile. High diagonal = 'sticky' state. "
                     "Confidence is based on the standard errors of the transition probabilities "
                     "(HIGH max SE<=0.05, GOOD<=0.07, MODERATE<=0.10, else PRELIMINARY), not on n alone.")
        for mr in markov_results[:8]:
            labels = mr.get("labels", BIN_LABELS[:mr["bins"]])
            se_txt = (f", max SE={mr['max_transition_se']:.2f}"
                      if mr.get("max_transition_se") is not None and not np.isnan(mr["max_transition_se"]) else "")
            lines.append(
                f"\n  {mr['target']} ({mr['n_transitions']} transitions, "
                f"alpha={mr['smooth_alpha']:.3f}, "
                f"confidence={mr['confidence']}{se_txt}, "
                f"bins: {np.round(mr['edges'], 1)}):"
                + (" [collapsed bins - unreliable]" if mr.get("collapsed_bins") else "")
            )
            stat_desc = ", ".join(
                f"{labels[i]}={mr['stationary'][i]:.0%}"
                for i in range(mr["bins"])
            )
            lines.append(f"    Long-run: {stat_desc}")
            for i in range(mr["bins"]):
                diag = mr["marginal"][i, i]
                if diag > 0.5:
                    lines.append(
                        f"    When {labels[i]}, {diag:.0%} stays {labels[i]}"
                    )
                else:
                    nxt = int(np.argmax(mr["marginal"][i]))
                    lines.append(
                        f"    When {labels[i]}, "
                        f"{mr['marginal'][i, nxt]:.0%} -> {labels[nxt]}"
                    )
        lines.append("")

        # KL divergence - permutation-tested findings only
        n_perm_used = max((mr.get("n_perm", 0) for mr in markov_results), default=0)
        lines.append("[KL-DIVERGENCE: CONDITIONS THAT CHANGE PREDICTIONS (permutation-tested)]")
        lines.append(f"  Null: conditioning series circularly shifted ({n_perm_used} permutations), max KL over all "
                     "conditioners per target, so selection of the best conditioner is accounted for. "
                     "Only findings with permutation p<0.05 and adequate support per state are listed.")
        n_kl_targets = sum(1 for mr in markov_results if mr.get("perm_p") is not None)
        lines.append(f"  {n_kl_targets} targets were tested, so about {0.05 * n_kl_targets:.0f} false positives at p<0.05 are "
                     "expected by chance; the BH q across targets is shown - treat q>0.10 as exploratory only.")
        sig_kl = sorted((mr for mr in markov_results if mr.get("kl_significant")),
                        key=lambda m: m["best_kl"], reverse=True)
        if not sig_kl:
            lines.append("  No KL finding survives the permutation null in this window. "
                         "Do NOT interpret conditional Markov differences as real effects.")
            tested = [m for m in markov_results if m.get("perm_p") is not None]
            if tested:
                top = max(tested, key=lambda m: m["best_kl"])
                p95 = top.get("null_max_p95")
                p95_txt = f" vs null 95th pct {p95:.3f}" if p95 is not None else ""
                lines.append(f"  (Largest raw KL: {top['target']} | {top['best_cond']} KL={top['best_kl']:.3f}"
                             f"{p95_txt}, permutation p={top['perm_p']:.3f} -> not significant)")
        for mr in sig_kl[:10]:
            target, cond, kl = mr["target"], mr["best_cond"], mr["best_kl"]
            q_txt = f", q={mr['perm_q']:.3f} across targets" if mr.get("perm_q") is not None else ""
            lines.append(
                f"  {target} conditioned on {cond}: KL={kl:.4f}, permutation p={mr['perm_p']:.4f}{q_txt}"
            )
            if mr["best_cond_T"]:
                labels_k = mr.get("labels", BIN_LABELS[:mr["bins"]])
                max_diff = 0
                diff_desc = ""
                for i in range(mr["bins"]):
                    for j in range(mr["bins"]):
                        for cl, cl_lbl in [(0, "LOW"), (1, "HIGH")]:
                            d = abs(mr["best_cond_T"][cl][i, j] - mr["marginal"][i, j])
                            if d > max_diff:
                                max_diff = d
                                diff_desc = (
                                    f"When {cond} is {cl_lbl}, "
                                    f"{target} {labels_k[i]}->{labels_k[j]} "
                                    f"changes by {d:+.2f}"
                                )
                if diff_desc:
                    lines.append(f"    -> {diff_desc}")
        lines.append("")

        # Post-workout timeline (raw data, no interpretation)
        if training_days:
            hard_days = sorted(
                [(d, info) for d, info in training_days.items()
                 if info.get("intensity") == "HARD"],
                key=lambda x: x[1].get("hard_minutes", 0),
                reverse=True
            )[:3]
            if hard_days:
                lines.append("[POST-WORKOUT TIMELINE (raw data -- agent must check lag correlations)]")
                timeline_cols = ["hrv_last_night", "stress_level", "bb_charged",
                                 "sleep_score", "resting_hr_sleep"]
                for d, info in hard_days:
                    types = ", ".join(info.get("activity_types", []))
                    lines.append(
                        f"  {d}: {info['intensity']} ({info['hard_minutes']:.0f}min, {types})"
                    )
                    for lag_label, lag_offset in [("day+1", 1), ("day+2", 2)]:
                        try:
                            d_date = pd.Timestamp(d).date() if not hasattr(d, "date") else (d.date() if hasattr(d, "date") and callable(d.date) else d)
                            target_date = d_date + pd.Timedelta(days=lag_offset)
                            row = df[df["date"].apply(
                                lambda x: x.date() if hasattr(x, "date") and callable(x.date) else x
                            ) == target_date]
                            if len(row) > 0:
                                vals = []
                                for col in timeline_cols:
                                    if col in row.columns:
                                        v = row[col].iloc[0]
                                        if pd.notna(v):
                                            vals.append(f"{col}={v:.0f}")
                                if vals:
                                    lines.append(f"    {lag_label} ({target_date}): {', '.join(vals)}")
                        except Exception:
                            pass
                lines.append("  NOTE: Check MULTI-DAY CARRYOVER for which lag is significant")
                lines.append("")

        # Week activity summary (from activities table)
        try:
            import psycopg2 as _pg2
            conn = _pg2.connect(self.conn_str)
            max_date = df["date"].max()
            min_date = max_date - pd.Timedelta(days=7)
            act_df = pd.read_sql_query(
                "SELECT sport_type, COUNT(*) as cnt, "
                "AVG(average_hr) as avg_hr, "
                "SUM(duration_sec) as total_sec, "
                "AVG(aerobic_training_effect) as avg_te, "
                "SUM(training_load) as total_epoc "
                "FROM activities "
                "WHERE date >= %s AND date <= %s "
                "GROUP BY sport_type ORDER BY cnt DESC",
                conn, params=(min_date, max_date)
            )
            conn.close()
            if len(act_df) > 0:
                lines.append("[WEEK ACTIVITY SUMMARY]")
                for _, row in act_df.iterrows():
                    sport = row["sport_type"] or "unknown"
                    cnt = int(row["cnt"])
                    hr = f"avg HR {row['avg_hr']:.0f}" if pd.notna(row["avg_hr"]) else ""
                    mins = f"{row['total_sec']/60:.0f}min" if pd.notna(row["total_sec"]) else ""
                    te = f"effect {row['avg_te']:.1f}" if pd.notna(row["avg_te"]) else ""
                    parts = [p for p in [f"{cnt}x", hr, mins, te] if p]
                    lines.append(f"  {sport}: {', '.join(parts)}")
                total_epoc = act_df["total_epoc"].sum()
                if pd.notna(total_epoc) and total_epoc > 0:
                    lines.append(f"  Week total EPOC: {total_epoc:.0f}")
                conn2 = _pg2.connect(self.conn_str)
                act_dates = pd.read_sql_query(
                    "SELECT DISTINCT date FROM activities "
                    "WHERE date >= %s AND date <= %s",
                    conn2, params=(min_date, max_date)
                )
                conn2.close()
                if len(act_dates) > 0:
                    rest_days = 7 - len(act_dates)
                    lines.append(f"  Rest days: {rest_days}")
                lines.append("")
        except Exception as e:
            log.warning("Could not build activity summary: %s", e)

        # Current training-state (Banister fitness/fatigue/form + ACWR) snapshot
        try:
            if "train_ctl" in df.columns and df["train_ctl"].notna().any():
                last = df.dropna(subset=["train_ctl"]).iloc[-1]
                acwr_txt = (f", EWMA ACWR={last['train_acwr']:.2f}"
                            if "train_acwr" in df.columns and pd.notna(last.get("train_acwr")) else "")
                lines.append("[CURRENT TRAINING STATE (from full activity history)]")
                lines.append(
                    f"  as of {pd.Timestamp(last['date']).date()}: fitness CTL={last['train_ctl']:.1f}, "
                    f"fatigue ATL={last['train_atl']:.1f}, form TSB={last['train_tsb']:+.1f}{acwr_txt} "
                    f"(EPOC-based; CTL tau=42d, ATL tau=7d)"
                )
                lines.append("")
        except Exception as e:
            log.warning("Could not build training-state snapshot: %s", e)

        lines.append(f"[METRIC RANGES + DELTAS (last {n_days} days)]")
        last_7_mask = df["date"] >= (df["date"].max() - pd.Timedelta(days=7))
        for m in KEY_RANGE_METRICS:
            actual = m
            if m not in df.columns:
                actual = RENAME_MAP.get(m, m)
            if actual in df.columns:
                vals = df[actual].dropna()
                if len(vals) > 0:
                    full_mean = vals.mean()
                    recent = df.loc[last_7_mask, actual].dropna() if actual in df.columns else pd.Series()
                    if len(recent) >= 3 and full_mean != 0:
                        recent_mean = recent.mean()
                        delta_pct = ((recent_mean - full_mean) / abs(full_mean)) * 100
                        trend = "IMPROVING" if abs(delta_pct) > 3 else "STABLE"
                        lower_is_better = actual in ("resting_hr", "stress_level", "resting_hr_sleep",
                                                     "race_time_5k", "race_time_10k")
                        if lower_is_better and delta_pct < -3:
                            trend = "IMPROVING"
                        elif lower_is_better and delta_pct > 3:
                            trend = "DECLINING"
                        elif not lower_is_better and delta_pct > 3:
                            trend = "IMPROVING"
                        elif not lower_is_better and delta_pct < -3:
                            trend = "DECLINING"
                        lines.append(
                            f"  {actual}: {vals.min():.0f}-{vals.max():.0f} "
                            f"(mean {full_mean:.1f}) | 7d: {recent_mean:.1f} "
                            f"| delta: {delta_pct:+.1f}% {trend}"
                        )
                    else:
                        lines.append(
                            f"  {actual}: min={vals.min():.0f}, max={vals.max():.0f}, "
                            f"mean={vals.mean():.1f}, std={vals.std():.1f}"
                        )

        summary = "\n".join(lines)
        log.info(f"   -> Summary: {len(summary)} chars (~{len(summary)//4} tokens)")
        return summary

    # ג”€ג”€ג”€ Storage ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def _store_summary(self, summary: str):
        """Persist agent summary to database."""
        today = date.today()
        token_est = len(summary) // 4
        conn = psycopg2.connect(self.conn_str)
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO matrix_summaries (computed_at, summary_text, token_est)
               VALUES (%s, %s, %s)
               ON CONFLICT (computed_at) DO UPDATE SET
                   summary_text = EXCLUDED.summary_text,
                   token_est = EXCLUDED.token_est""",
            (today, summary, token_est),
        )
        cur.close()
        conn.close()

    def _store_correlation_result(self, window_label: str, date_start, date_end,
                                  run_result: Dict[str, Any]):
        """Persist raw correlation layer outputs to correlation_results table.

        No schema change: the new outputs live inside the existing JSONB
        columns (anomalies <- hygiene + pair diagnostics + replication,
        cond_ar1 <- hypothesis models, metric_ranges <- KL findings).
        """
        raw = run_result.get("raw_results", {})
        if not raw:
            return
        today = date.today()
        try:
            conn = psycopg2.connect(self.conn_str)
            conn.autocommit = True
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO correlation_results
                   (computed_at, window_label, date_start, date_end,
                    n_days, n_metrics, analysis_status,
                    pearson_pairs, lag1_pairs, ar1_results,
                    anomalies, cond_ar1, metric_ranges)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (computed_at, window_label) DO UPDATE SET
                       date_start = EXCLUDED.date_start,
                       date_end = EXCLUDED.date_end,
                       n_days = EXCLUDED.n_days,
                       n_metrics = EXCLUDED.n_metrics,
                       analysis_status = EXCLUDED.analysis_status,
                       pearson_pairs = EXCLUDED.pearson_pairs,
                       lag1_pairs = EXCLUDED.lag1_pairs,
                       ar1_results = EXCLUDED.ar1_results,
                       anomalies = EXCLUDED.anomalies,
                       cond_ar1 = EXCLUDED.cond_ar1,
                       metric_ranges = EXCLUDED.metric_ranges
                """,
                (
                    today, window_label, date_start, date_end,
                    raw.get("n_days", 0), raw.get("n_metrics", 0),
                    run_result.get("analysis_status", "unknown"),
                    json.dumps(raw.get("pearson_pairs", [])),
                    json.dumps(raw.get("lag1_pairs", [])),
                    json.dumps(raw.get("ar1_results", {})),
                    json.dumps({"n_anomalies": raw.get("n_anomalies", 0),
                                "hygiene": raw.get("hygiene"),
                                "pair_diag": raw.get("pair_diag"),
                                "replication": raw.get("replication")}, default=str),
                    json.dumps({"n_cond_ar1": raw.get("n_cond_ar1", 0),
                                "hypothesis_models": raw.get("hypothesis_models", [])}, default=str),
                    json.dumps({"n_markov": raw.get("n_markov", 0),
                                "kl_findings": raw.get("kl_findings", [])}, default=str),
                ),
            )
            cur.close()
            conn.close()
            log.info("   Stored correlation_results for %s (%s)", window_label, today)
        except Exception as e:
            log.warning("   Failed to store correlation_results: %s", e)

    # ג”€ג”€ג”€ Public API ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€ג”€

    def get_latest_summary(self) -> Optional[str]:
        """Return the most recent matrix summary, or None."""
        conn = psycopg2.connect(self.conn_str)
        cur = conn.cursor()
        cur.execute(
            "SELECT summary_text FROM matrix_summaries "
            "ORDER BY computed_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        return row[0] if row else None


# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•
#  CLI
# ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•ג•

if __name__ == "__main__":
    engine = CorrelationEngine()
    summary = engine.compute_weekly()
    log.info("\n" + summary)

