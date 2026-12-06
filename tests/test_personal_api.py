"""Unit tests for the Garmin Personal API client and fetcher row-building (no network)."""
from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest

from garmin_personal_api import (
    GarminAPIError, GarminAuthError, GarminNotAvailable, GarminPersonalAPI, date_chunks,
)
from enhanced_fetcher import EnhancedGarminDataFetcher, DAILY_COLS


def _resp(status=200, text="", json_data=None):
    r = MagicMock()
    r.status_code = status
    r.text = text
    r.content = (text or ("x" if json_data is not None else "")).encode()
    r.json.return_value = json_data
    return r


def _client(session):
    return GarminPersonalAPI(api_key="GCDC_test", throttle=0, session=session)


class TestClient:
    def test_missing_key(self, monkeypatch):
        monkeypatch.delenv("GARMIN_TOKEN", raising=False)
        with pytest.raises(GarminAuthError, match="GARMIN_TOKEN"):
            GarminPersonalAPI()

    def test_token_exchange_strips_quotes(self):
        s = MagicMock()
        s.post.return_value = _resp(200, text='"jwt.value"\n')
        s.get.return_value = _resp(200, json_data={"a": 1})
        c = _client(s)
        assert c.get("/x") == {"a": 1}
        assert s.get.call_args.kwargs["headers"]["Authorization"] == "Bearer jwt.value"
        assert s.post.call_args.kwargs["headers"]["Authorization"] == "ApiKey GCDC_test"

    def test_exchange_rejected(self):
        s = MagicMock()
        s.post.return_value = _resp(401, text="no")
        with pytest.raises(GarminAuthError, match="expired"):
            _client(s).authenticate()

    def test_token_exchange_retries_transient_errors(self, monkeypatch):
        import requests

        import garmin_personal_api as gpa

        monkeypatch.setattr(gpa, "AUTH_RETRY_WAITS", (0, 0, 0))
        s = MagicMock()
        s.post.side_effect = [_resp(504), requests.ConnectionError("down"), _resp(200, text="jwt")]
        c = _client(s)
        c.authenticate()
        assert c._jwt == "jwt" and s.post.call_count == 3
        s = MagicMock()
        s.post.return_value = _resp(503)
        with pytest.raises(GarminAPIError, match="HTTP 503"):
            _client(s).authenticate()
        assert s.post.call_count == 4  # first try + 3 retries
        s = MagicMock()
        s.post.return_value = _resp(401)
        with pytest.raises(GarminAuthError):
            _client(s).authenticate()
        assert s.post.call_count == 1  # a rejected key is not retried

    def test_reauth_once_on_401(self):
        s = MagicMock()
        s.post.side_effect = [_resp(200, text="jwt1"), _resp(200, text="jwt2")]
        s.get.side_effect = [_resp(401), _resp(200, json_data=[1])]
        c = _client(s)
        assert c.get("/x") == [1]
        assert s.post.call_count == 2
        assert s.get.call_args.kwargs["headers"]["Authorization"] == "Bearer jwt2"

    def test_204_none_and_404(self):
        s = MagicMock()
        s.post.return_value = _resp(200, text="jwt")
        s.get.side_effect = [_resp(204), _resp(404)]
        c = _client(s)
        assert c.get("/a") is None
        with pytest.raises(GarminNotAvailable):
            c.get("/b")

    def test_date_chunks(self):
        chunks = list(date_chunks(date(2026, 1, 1), date(2026, 3, 1), 28))
        assert chunks[0] == (date(2026, 1, 1), date(2026, 1, 28))
        assert chunks[1][0] == date(2026, 1, 29)
        assert chunks[-1][1] == date(2026, 3, 1)
        assert sum((e - s).days + 1 for s, e in chunks) == 60


RAW = {
    "daily_summaries": [{
        "calendarDate": "2026-11-28",
        "movement": {"steps": {"goal": 5000, "value": 6000, "distanceInMeters": 5000.0}},
        "heartRate": {"minValue": 48, "maxValue": 140, "restingValue": 50},
        "intensityMinutes": {"goal": 150, "moderate": 3, "vigorous": 6},
        "bodyBattery": {"minValue": 17, "maxValue": 74, "chargedValue": 47, "drainedValue": 61,
                        "activityEvents": [{"eventType": "SLEEP", "bodyBatteryImpact": 44}]},
        "hydration": {"goalInMl": 3550, "consumedInMl": 500},
        "calories": {"burnedResting": 1700, "burnedActive": 450, "burnedTotal": 2150},
    }],
    "steps": [{"calendarDate": "2026-11-28", "totalSteps": 6207, "totalDistance": 5239, "stepGoal": 5080}],
    "stress": [{"calendarDate": "2026-11-28", "values": {"overallStressLevel": 24, "restStressDuration": 100}}],
    "body_battery": [{"date": "2026-11-28", "charged": 47, "drained": 61,
                      "bodyBatteryValuesArray": [[1, 30], [2, 80], [3, None]]}],
    "hrv": [{"calendarDate": "2026-11-28", "weeklyAvg": 55, "lastNightAvg": 56,
             "lastNight5MinHigh": 82, "status": "UNBALANCED"}],
    "heart_rate": {"2026-11-28": {"restingHeartRate": 54, "maxHeartRate": 89, "minHeartRate": 53}},
    "sleep": {
        "2026-11-28": {"calendarDate": "2026-11-28", "sleepTimeSeconds": 17400, "deepSleepSeconds": 6720,
                       "lightSleepSeconds": 7380, "remSleepSeconds": 3300, "awakeSleepSeconds": 180,
                       "sleepStartTimestampLocal": 1795827840000, "sleepScores": {"overall": {"value": 71, "qualifierKey": "FAIR"}},
                       "sleepNeed": {"baseline": 420, "actual": 420}},
        "2026-11-29": {"calendarDate": None, "sleepTimeSeconds": None},
    },
    "weight": [{"summaryDate": "2026-11-28", "latestWeight": {"weight": 86200.0}}],
}


class TestBuildRows:
    def setup_method(self):
        self.f = EnhancedGarminDataFetcher.__new__(EnhancedGarminDataFetcher)

    def test_mapping(self):
        daily = self.f._build_daily_rows(RAW)
        assert list(daily) == ["2026-11-28"]  # empty sleep day does not create a row
        r = daily["2026-11-28"]
        assert r["total_steps"] == 6207 and r["step_goal"] == 5080
        assert r["resting_hr"] == 54 and r["max_hr"] == 89
        assert r["hrv_last_night"] == 56 and r["hrv_5min_high"] == 82
        assert r["stress_level"] == 24
        assert r["bb_charged"] == 47 and r["bb_peak"] == 80 and r["bb_low"] == 30
        assert r["body_battery_change"] == 44
        assert (r["kcal_total"], r["kcal_resting"], r["kcal_active"]) == (2150, 1700, 450)
        assert r["sleep_score"] == 71 and r["sleep_score_qualifier"] == "FAIR"
        assert r["deep_sleep_pct"] == 38.6
        assert r["sleep_start_local"].startswith("2026-")
        assert r["moderate_intensity_min"] == 3 and r["vigorous_intensity_min"] == 6
        assert r["weight_kg"] == 86.2
        assert r["hydration_goal_ml"] == 3550
        assert set(r) <= set(DAILY_COLS)

    def test_local_merge_upsert(self, tmp_path):
        self.f.data_dir = tmp_path
        daily = self.f._build_daily_rows(RAW)
        self.f._store_local(daily, None)
        # second run adds a new day and a null-only update to an existing one
        self.f._store_local({"2026-11-29": {"date": "2026-11-29", "resting_hr": 48},
                             "2026-11-28": {"date": "2026-11-28", "resting_hr": None}}, None)
        df = pd.read_csv(tmp_path / "daily_metrics.csv")
        assert list(df.columns) == DAILY_COLS
        assert list(df["date"]) == ["2026-11-28", "2026-11-29"]
        assert df.loc[0, "resting_hr"] == 54  # not clobbered by null

    def test_activities_frame(self):
        df = EnhancedGarminDataFetcher._activities_frame([
            {"activityId": 1, "startTimeLocal": "2026-12-04 15:17:23", "activityName": "Strength",
             "activityType": {"typeKey": "strength_training"}, "duration": 600.0, "averageHR": 118.0}])
        assert df.loc[0, "type_key"] == "strength_training" and df.loc[0, "date"] == "2026-12-04"


def test_calorie_columns_in_schema():
    from src import base_schema
    sql = base_schema.BASE_SCHEMA_SQL
    for c in ("kcal_total", "kcal_resting", "kcal_active"):
        assert f"{c} INTEGER" in sql
        assert c in base_schema.DAILY_ADDED_INT_COLS


def test_calorie_parse_missing_block():
    f = EnhancedGarminDataFetcher.__new__(EnhancedGarminDataFetcher)
    daily = f._build_daily_rows({"daily_summaries": [{"calendarDate": "2026-11-30", "calories": {}, "movement": {"steps": {"value": 10}}}]})
    assert "kcal_total" not in daily["2026-11-30"]
