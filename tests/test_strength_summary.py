"""Edited strength summary persistence - synthetic data only."""
from unittest.mock import MagicMock

import pandas as pd

import strength_summary as ss
from base_schema import BASE_SCHEMA_SQL, upsert_strength_summary
from enhanced_fetcher import EnhancedGarminDataFetcher


def _api(cat, sub, sets, reps, max_kg, vol_kg, dur_s):
    d = {"category": cat, "sets": sets, "reps": reps, "volume": vol_kg * 1000, "duration": dur_s * 1000,
         "maxWeight": max_kg * 1000}
    if sub:
        d["subCategory"] = sub
    return d


def test_normalize_units_and_merge():
    rows = ss.normalize_summary([_api("ROW", None, 2, 16, 40, 640, 50.0), _api("ROW", None, 1, 8, 45, 360, 20.0),
                                 {"category": ""}], activity_id=5)
    assert len(rows) == 1
    r = rows[0]
    assert (r["activity_id"], r["sub_category"], r["sets"], r["reps"]) == (5, "", 3, 24)
    assert r["max_weight_kg"] == 45 and r["volume_kg"] == 1000 and r["duration_sec"] == 70.0


def test_rows_for_activities_skips_missing():
    acts = [{"activityId": 1, "summarizedExerciseSets": [_api("CURL", "X_CURL", 3, 24, 10, 240, 60)]},
            {"activityId": 2, "summarizedExerciseSets": None}, {"activityId": 3}]
    rows = ss.summary_rows_for_activities(acts)
    assert [(r["activity_id"], r["category"], r["sub_category"]) for r in rows] == [(1, "CURL", "X_CURL")]


def test_schema_and_upsert():
    assert "CREATE TABLE IF NOT EXISTS strength_exercise_summary" in BASE_SCHEMA_SQL
    assert "PRIMARY KEY (activity_id, category, sub_category)" in BASE_SCHEMA_SQL
    cur = MagicMock()
    n = upsert_strength_summary(cur, ss.normalize_summary([_api("PULL_UP", None, 3, 24, 0, 0, 60.0)], 9))
    sql, vals = cur.execute.call_args.args
    assert n == 1 and sql.count("%s") == len(vals) == 8
    assert "ON CONFLICT (activity_id, category, sub_category)" in sql and vals[:3] == [9, "PULL_UP", ""]


def test_store_summary_local_merges(tmp_path):
    f = EnhancedGarminDataFetcher(local=True, data_dir=tmp_path, api=MagicMock())
    rows = ss.normalize_summary([_api("PULL_UP", None, 3, 24, 0, 0, 60.0)], 9)
    assert f._store_summary_local(rows) == 1
    rows2 = (ss.normalize_summary([_api("PULL_UP", None, 4, 32, 0, 0, 80.0)], 9)
             + ss.normalize_summary([_api("CURL", "X", 2, 16, 10, 160, 40.0)], 10))
    assert f._store_summary_local(rows2) == 2
    df = pd.read_csv(tmp_path / "strength_exercise_summary.csv")
    assert len(df) == 2 and df[df.activity_id == 9].iloc[0]["sets"] == 4
