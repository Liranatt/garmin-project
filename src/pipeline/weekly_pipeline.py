"""Weekly pipeline orchestration with explicit health signaling."""

from __future__ import annotations

import json
import logging
import os
import traceback
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional

try:
    import psycopg2
except ImportError:  # DB driver is optional in local mode
    psycopg2 = None

try:
    from ..db_utils import get_conn_str
    from ..enhanced_fetcher import EnhancedGarminDataFetcher
    from .summary_builder import build_concise_summary
except ImportError:
    from db_utils import get_conn_str
    from enhanced_fetcher import EnhancedGarminDataFetcher
    from pipeline.summary_builder import build_concise_summary

# DB / AI dependencies: optional so that `--fetch --local` works without them.
try:
    try:
        from ..correlation_engine import CorrelationEngine
        from ..email_notifier import send_weekly_email
        from .migrations import ensure_startup_schema
    except ImportError:
        from correlation_engine import CorrelationEngine
        from email_notifier import send_weekly_email
        from pipeline.migrations import ensure_startup_schema
except Exception as _e:  # noqa: BLE001 - ImportError or DLL/OS errors
    CorrelationEngine = send_weekly_email = ensure_startup_schema = None
    _OPTIONAL_IMPORT_ERROR = _e
else:
    _OPTIONAL_IMPORT_ERROR = None

# CrewAI agents: a separate optional import, so a slim image without crewai still runs the rest of the pipeline.
try:
    try:
        from ..enhanced_agents import AdvancedHealthAgents
    except ImportError:
        from enhanced_agents import AdvancedHealthAgents
    _AGENTS_IMPORT_ERROR = None
except Exception as _e:  # noqa: BLE001 - usually ModuleNotFoundError for crewai
    AdvancedHealthAgents = None
    _AGENTS_IMPORT_ERROR = _e

log = logging.getLogger("weekly_sync")


class WeeklySyncPipeline:
    """Automated weekly data sync and analysis."""

    def __init__(self, fetch_days: int = 7, start: Optional[date] = None,
                 end: Optional[date] = None, local: bool = False):
        self.conn_str = get_conn_str()
        self.fetch_days = fetch_days
        self.start = start
        self.end = end
        # Local mode: forced by flag, or implied when no DB connection string is configured.
        self.local = bool(local) or not self.conn_str

    def run(self, skip_fetch: bool = False, skip_ai: bool = False) -> bool:
        """Execute the full weekly pipeline and persist machine-readable status."""
        pipeline_status: Dict[str, Any] = {
            "run_date": date.today().isoformat(),
            "run_started_at": datetime.utcnow().isoformat() + "Z",
            "fetch_ok": bool(skip_fetch),
            "correlation_ok": False,
            "agents_ok": bool(skip_ai),
            "insights_ok": bool(skip_ai),
            "email_ok": False,
            "analysis_status": "unknown",
            "degraded_reasons": [],
        }

        log.info("=" * 60)
        log.info("  WEEKLY GARMIN SYNC STARTED")
        log.info("  Date: %s", date.today())
        log.info("=" * 60)

        counts: Dict[str, Any] = {}
        training: Dict[str, Any] = {}
        corr_result: Dict[str, Any] = {}
        insights: str = "(no insights generated)"

        try:
            if self.local:
                log.info("Local mode (no DB): skipping migrations, correlations and AI analysis; fetch only.")
                skip_ai = True
                pipeline_status["agents_ok"] = pipeline_status["insights_ok"] = True
            else:
                log.info("Step 0/5: Running startup migrations...")
                ensure_startup_schema(self.conn_str)
            if not skip_fetch:
                log.info("Step 1/5: Fetching from Garmin (%s)...",
                         f"{self.start or 'start'} to {self.end or 'today'}" if (self.start or self.end)
                         else f"last {self.fetch_days} days")
                counts, training = self._fetch_data()
                pipeline_status["fetch_ok"] = True
            else:
                log.info("Step 1/5: SKIPPED (--analyze mode)")

            if self.local:
                pipeline_status["analysis_status"] = "skipped_local"
                pipeline_status["correlation_ok"] = True
                return True

            log.info("Step 2/5: Computing correlation matrices...")
            corr_result = self._compute_correlations(training or None)
            pipeline_status["analysis_status"] = corr_result.get("analysis_status", "unknown")
            pipeline_status["degraded_reasons"] = corr_result.get("degraded_reasons", [])
            pipeline_status["correlation_ok"] = pipeline_status["analysis_status"] == "success"

            if pipeline_status["analysis_status"] == "failed":
                log.error("Correlation analysis failed. Continuing only to persist degraded status.")
            elif pipeline_status["analysis_status"] == "degraded":
                log.warning(
                    "Correlation analysis degraded: %s",
                    ", ".join(pipeline_status["degraded_reasons"]) or "no details",
                )

            ai_skip_reason = None
            if not os.getenv("GOOGLE_API_KEY"):
                ai_skip_reason = "GOOGLE_API_KEY not set"
            elif AdvancedHealthAgents is None:
                ai_skip_reason = "crewai not installed (slim image, WITH_CREWAI=0)"

            if not skip_ai and ai_skip_reason:
                log.warning("Step 3-5/5: SKIPPED - %s; AI agents (CrewAI/Gemini) will not run. "
                            "Fetch and correlation analysis completed.", ai_skip_reason)
                pipeline_status["agents_skipped"] = ai_skip_reason
                pipeline_status["agents_ok"] = pipeline_status["insights_ok"] = True
                pipeline_status["email_ok"] = True
                insights = "(AI analysis skipped: GOOGLE_API_KEY not set)"
            elif not skip_ai:
                log.info("Step 3/5: Running AI analysis...")
                insights = self._analyze_week(corr_result)
                pipeline_status["agents_ok"] = True

                log.info("Step 4/5: Saving insights...")
                self._save_insights(
                    insights=insights,
                    analysis_status=pipeline_status["analysis_status"],
                    pipeline_status=pipeline_status,
                )
                pipeline_status["insights_ok"] = True

                log.info("Step 5/5: Email notification SKIPPED (disabled)")
                pipeline_status["email_ok"] = True
            else:
                insights = "(AI analysis skipped)"
                log.info("Step 3-5/5: SKIPPED (--fetch mode)")

        except Exception as e:
            pipeline_status["analysis_status"] = "failed"
            pipeline_status["degraded_reasons"] = ["pipeline_exception"]
            log.error("Pipeline failed: %s", e, exc_info=True)
            raise
        finally:
            pipeline_status["run_finished_at"] = datetime.utcnow().isoformat() + "Z"
            pipeline_status["overall_status"] = self._overall_status(pipeline_status)
            self._write_pipeline_status_file(pipeline_status)
            self._print_summary(counts, insights, pipeline_status)
            log.info("=" * 60)
            log.info("  WEEKLY SYNC COMPLETE (status=%s)", pipeline_status["overall_status"])
            log.info("=" * 60)

        strict_health = os.getenv("STRICT_PIPELINE_HEALTH", "0").strip() == "1"
        if strict_health:
            return pipeline_status["overall_status"] == "success"
        return pipeline_status["overall_status"] != "failed"

    def _fetch_data(self):
        """Fetch Garmin data and write to PostgreSQL. Raises on any failure."""
        fetcher = EnhancedGarminDataFetcher(local=self.local)
        fetcher.authenticate()
        counts = fetcher.fetch_and_store(days=self.fetch_days, start=self.start, end=self.end)
        training = fetcher.classify_training_intensity()

        log.info(
            "Fetched: %d day-rows, %d activities, %d BB events",
            counts.get("daily_metrics", 0),
            counts.get("activities", 0),
            counts.get("bb_events", 0),
        )

        for d in sorted(training.keys()):
            info = training[d]
            log.info("%s: %s (%d min hard)", d, info["intensity"], info["hard_minutes"])

        return counts, training

    def _compute_correlations(self, training_days=None) -> Dict[str, Any]:
        """Run the correlation engine for all benchmark periods.

        ``training_days`` (the fetcher's 7-day intensity classification) is passed
        through for display only. The engine builds its training features
        (daily EPOC, active minutes by sport, Banister CTL/ATL/TSB, EWMA ACWR)
        from the full ``activities`` history itself, so the old zero-filled
        7-day columns no longer exist and --analyze (no fetch) gets the same
        features as a full run.
        """
        try:
            engine = CorrelationEngine(self.conn_str)
            result = engine.compute_benchmarks(training_days=training_days)
            if "analysis_status" not in result:
                result["analysis_status"] = "success"
            if "degraded_reasons" not in result:
                result["degraded_reasons"] = []
            return result
        except Exception as e:
            log.warning("Correlation engine error: %s", e)
            traceback.print_exc()
            return {
                "benchmarks": {},
                "available": [],
                "longest": None,
                "comparison": "",
                "data_days": 0,
                "analysis_status": "failed",
                "degraded_reasons": ["correlation_engine_exception"],
            }

    def _analyze_week(self, corr_result: Optional[Dict[str, Any]] = None) -> str:
        """Run CrewAI agents with pre-computed matrix context."""
        corr_result = corr_result or {}
        agents = AdvancedHealthAgents()

        benchmarks = corr_result.get("benchmarks", {})
        longest = corr_result.get("longest")
        matrix_ctx = benchmarks.get(longest, "") if longest else ""

        result = agents.run_weekly_summary(
            matrix_context=matrix_ctx,
            comparison_context=corr_result.get("comparison", ""),
        )
        return str(result)

    _WEEKLY_COLS = ("date", "resting_hr", "hrv_last_night", "sleep_score", "sleep_seconds",
                    "stress_level", "training_readiness", "bb_drained", "total_steps")

    @classmethod
    def _weekly_stats(cls, cur, week_start):
        """Weekly averages/sums with the SAME per-column non-wear masking as the
        correlation engine (analytics/data_hygiene.py): today's partial row is
        dropped and watch-off values (stored as real zeros) are excluded column
        by column, e.g. a day worn only in the daytime keeps its steps/stress
        but not its resting HR.

        Returns (avg_rhr, avg_hrv, avg_sleep, avg_stress, avg_readiness,
        total_bb_drained, total_steps), None where no valid day exists.
        """
        import pandas as pd
        try:
            from ..analytics.data_hygiene import apply_data_hygiene
        except ImportError:
            from analytics.data_hygiene import apply_data_hygiene

        cur.execute(
            "SELECT date, resting_hr, hrv_last_night, sleep_score, sleep_seconds, stress_level, "
            "training_readiness, bb_drained, total_steps "
            "FROM daily_metrics WHERE date >= %s ORDER BY date",  # same order as _WEEKLY_COLS
            (week_start,),
        )
        wk = pd.DataFrame(cur.fetchall(), columns=list(cls._WEEKLY_COLS))
        for c in cls._WEEKLY_COLS[1:]:
            wk[c] = pd.to_numeric(wk[c], errors="coerce")
        wk, _ = apply_data_hygiene(wk)

        def _agg(col: str, how: str):
            s = wk[col].dropna() if col in wk.columns else pd.Series(dtype=float)
            if s.empty:
                return None
            return float(s.mean() if how == "mean" else s.sum())

        return (
            _agg("resting_hr", "mean"), _agg("hrv_last_night", "mean"), _agg("sleep_score", "mean"),
            _agg("stress_level", "mean"), _agg("training_readiness", "mean"),
            _agg("bb_drained", "sum"), _agg("total_steps", "sum"),
        )

    def _save_insights(self, insights: str, analysis_status: str, pipeline_status: Dict[str, Any]):
        """Persist AI insights to weekly_summaries with status metadata."""
        week_start = date.today() - timedelta(days=date.today().weekday())
        concise = build_concise_summary(insights)

        conn = psycopg2.connect(self.conn_str)
        conn.autocommit = True
        cur = conn.cursor()

        stats = self._weekly_stats(cur, week_start)

        cur.execute("SELECT COUNT(*) FROM activities WHERE date >= %s", (week_start,))
        activity_count = cur.fetchone()[0]

        pipeline_status_json = json.dumps(pipeline_status, ensure_ascii=False)
        cur.execute(
            """
            INSERT INTO weekly_summaries
                (week_start_date, avg_resting_hr, avg_hrv, avg_sleep_score,
                 avg_stress, avg_readiness, total_training_load, total_steps,
                 total_activities, key_insights, recommendations, analysis_status,
                 pipeline_status_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (week_start_date) DO UPDATE SET
                avg_resting_hr      = EXCLUDED.avg_resting_hr,
                avg_hrv             = EXCLUDED.avg_hrv,
                avg_sleep_score     = EXCLUDED.avg_sleep_score,
                avg_stress          = EXCLUDED.avg_stress,
                avg_readiness       = EXCLUDED.avg_readiness,
                total_training_load = EXCLUDED.total_training_load,
                total_steps         = EXCLUDED.total_steps,
                total_activities    = EXCLUDED.total_activities,
                key_insights        = EXCLUDED.key_insights,
                recommendations     = EXCLUDED.recommendations,
                analysis_status     = EXCLUDED.analysis_status,
                pipeline_status_json = EXCLUDED.pipeline_status_json,
                created_at          = CURRENT_TIMESTAMP
            """,
            (
                week_start,
                stats[0], stats[1], stats[2], stats[3], stats[4],
                stats[5], stats[6],
                activity_count,
                insights,
                concise,
                analysis_status,
                pipeline_status_json,
            ),
        )

        cur.close()
        conn.close()
        log.info("Insights saved for week %s with analysis_status=%s", week_start, analysis_status)

    def _send_email(self, insights: str) -> bool:
        try:
            week_start = date.today() - timedelta(days=date.today().weekday())
            send_weekly_email(insights, week_date=week_start)
            return True
        except Exception as e:
            log.warning("Email notification failed (non-fatal): %s", e)
            return False

    @staticmethod
    def _overall_status(status: Dict[str, Any]) -> str:
        if not status.get("fetch_ok", False):
            return "failed"
        if status.get("analysis_status") == "failed":
            return "failed"
        if not status.get("agents_ok", False) or not status.get("insights_ok", False):
            return "failed"
        if status.get("analysis_status") == "degraded":
            return "degraded"
        return "success"

    @staticmethod
    def _write_pipeline_status_file(status: Dict[str, Any]) -> None:
        today = date.today().isoformat()
        default_path = f"pipeline_status_{today}.json"
        path = os.getenv("PIPELINE_STATUS_PATH", default_path)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(status, fh, indent=2, ensure_ascii=False)
            log.info("Pipeline status written to %s", path)
        except Exception as e:
            log.warning("Failed to write pipeline status file: %s", e)

    def _print_summary(self, counts: Dict[str, Any], insights: str, status: Dict[str, Any]):
        log.info("SYNC SUMMARY:")
        if counts:
            log.info("  Daily rows:  %d", counts.get("daily_metrics", 0))
            log.info("  Activities:  %d", counts.get("activities", 0))
            log.info("  BB events:   %d", counts.get("bb_events", 0))

        log.info("  Correlation status: %s", status.get("analysis_status"))
        reasons = status.get("degraded_reasons") or []
        if reasons:
            log.info("  Degraded reasons: %s", ", ".join(reasons))
        log.info("  Overall status: %s", status.get("overall_status"))

        if self.local:
            return
        if status.get("agents_skipped"):
            log.info("AI insights: skipped (%s); nothing saved to weekly_summaries", status["agents_skipped"])
            return
        preview = str(insights)[:500]
        log.info("AI INSIGHTS (preview): %s...", preview)
        log.info("Full insights saved to database")
