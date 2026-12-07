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
except ImportError:
    from db_utils import get_conn_str
    from enhanced_fetcher import EnhancedGarminDataFetcher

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
            "agents_ok": True,
            "insights_ok": True,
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

        try:
            if self.local:
                log.info("Local mode (no DB): skipping migrations and correlations; fetch only.")
                skip_ai = True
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

            if not skip_ai:
                pipeline_status["email_ok"] = True

        except Exception as e:
            pipeline_status["analysis_status"] = "failed"
            pipeline_status["degraded_reasons"] = ["pipeline_exception"]
            log.error("Pipeline failed: %s", e, exc_info=True)
            raise
        finally:
            pipeline_status["run_finished_at"] = datetime.utcnow().isoformat() + "Z"
            pipeline_status["overall_status"] = self._overall_status(pipeline_status)
            self._write_pipeline_status_file(pipeline_status)
            self._print_summary(counts, pipeline_status)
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

    def _print_summary(self, counts: Dict[str, Any], status: Dict[str, Any]):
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
