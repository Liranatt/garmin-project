"""Tests for sslmode handling, base schema SQL and the rich activity upsert."""
import os
from unittest.mock import MagicMock, patch

import pandas as pd

from base_schema import BASE_SCHEMA_SQL
from db_utils import get_conn_str, with_sslmode
from enhanced_fetcher import ACTIVITY_COLS, DAILY_COLS, EnhancedGarminDataFetcher


def test_sslmode_default_and_env(monkeypatch):
    monkeypatch.delenv("POSTGRES_SSLMODE", raising=False)
    assert with_sslmode("postgresql://u@h/db") == "postgresql://u@h/db?sslmode=prefer"
    monkeypatch.setenv("POSTGRES_SSLMODE", "disable")
    assert with_sslmode("postgresql://u@h/db?x=1") == "postgresql://u@h/db?x=1&sslmode=disable"


def test_sslmode_in_url_wins(monkeypatch):
    monkeypatch.setenv("POSTGRES_SSLMODE", "disable")
    assert with_sslmode("postgresql://u@h/db?sslmode=require").endswith("sslmode=require")


def test_heroku_url_normalised(monkeypatch):
    monkeypatch.delenv("POSTGRES_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("POSTGRES_SSLMODE", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h:5432/d")
    assert get_conn_str() == "postgresql://u:p@h:5432/d?sslmode=prefer"


def test_base_schema_has_all_daily_cols():
    for c in DAILY_COLS:
        assert f" {c} " in BASE_SCHEMA_SQL or f"\n    {c} " in BASE_SCHEMA_SQL, c
    assert "date DATE PRIMARY KEY" in BASE_SCHEMA_SQL
    assert "activity_id BIGINT PRIMARY KEY" in BASE_SCHEMA_SQL


def test_activity_upsert_writes_rich_fields():
    row = {c: None for c in ACTIVITY_COLS}
    row.update(activity_id=1, date="2026-01-02", name="Run", type_key="running", duration=60.0,
               distance=1000.0, average_hr=140.0, aerobic_te=2.5, training_load=30.0)
    cur = MagicMock()
    n = EnhancedGarminDataFetcher(local=False)._upsert_activities(cur, pd.DataFrame([row]))
    assert n == 1
    sql, params = cur.execute.call_args[0]
    for col in ("activity_name", "activity_type", "sport_type", "duration_sec", "distance_m",
                "aerobic_training_effect", "training_load"):
        assert col in sql
    assert "ON CONFLICT (activity_id) DO UPDATE" in sql
    assert "running" in params and 140.0 in params
