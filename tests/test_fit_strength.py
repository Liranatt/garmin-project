"""Strength-set FIT pipeline tests - synthetic FIT-like data and mocks only (no network, no real files)."""
import io
import zipfile
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest

import fit_activity as fa
from base_schema import BASE_SCHEMA_SQL, STRENGTH_SET_COLS, upsert_strength_sets
from enhanced_fetcher import EnhancedGarminDataFetcher
from garmin_personal_api import GarminNotAvailable, GarminPersonalAPI
from src.routes import strength as strength_routes

T0 = datetime(2030, 1, 1, 10, 0, 0)
FAKE_FIT = b"\x0e\x10\x00\x00\x00\x00\x00\x00.FIT" + b"\x00" * 20


def _set(idx, start_s, dur, set_type="active", cat=(0, None, None), sub=(None, None, None), reps=8, weight=50.0):
    return {"message_index": idx, "set_type": set_type, "start_time": T0 + timedelta(seconds=start_s),
            "duration": dur, "category": cat, "category_subtype": sub, "repetitions": reps, "weight": weight}


def _records(n=400, base=100):
    # 1 Hz HR rising 1 bpm / 10 s
    return [{"timestamp": T0 + timedelta(seconds=i), "heart_rate": base + i // 10} for i in range(n)]


# ── names / 1RM ──────────────────────────────────────────────
def test_category_and_exercise_names():
    assert fa.category_name(0) == "bench_press"
    assert fa.category_name(fa.UNKNOWN_CATEGORY) == "unknown"
    assert fa.category_name(None) is None
    assert fa.exercise_name(21, 13) == "lat_pulldown"
    assert fa.exercise_name(21, None) is None
    assert fa.exercise_name(fa.UNKNOWN_CATEGORY, 3) is None
    assert fa.exercise_name(28, 9999) == "squat_9999"  # unknown subtype falls back


def test_epley_rules():
    assert fa.epley_1rm(100, 10) == pytest.approx(133.3, abs=0.05)
    assert fa.epley_1rm(100, 1) == 100
    assert fa.epley_1rm(100, 13) is None
    assert fa.epley_1rm(100, 0) is None
    assert fa.epley_1rm(None, 5) is None
    assert fa.epley_1rm(0, 5) is None


# ── build_sets / summary ─────────────────────────────────────
def test_build_sets_hr_and_recovery():
    msgs = [
        _set(0, 0, 30),
        _set(1, 30, 60, set_type="rest", cat=(None, None, None), reps=None, weight=None),
        _set(2, 90, 30, cat=(21, 0, 0), sub=(13, None, None), reps=10, weight=40.0),
    ]
    rows = fa.build_sets(msgs, _records())
    a, rest, b = rows
    assert a["set_type"] == "active" and a["category_name"] == "bench_press"
    assert a["hr_min"] == 100 and a["hr_max"] == 103 and a["hr_end"] == 103
    assert a["volume_kg"] == 400.0 and a["est_1rm_kg"] == pytest.approx(63.3, abs=0.05)
    assert rest["volume_kg"] is None and rest["est_1rm_kg"] is None
    assert rest["hr_recovery"] == 0  # synthetic HR only rises during rest
    assert b["exercise_name"] == "lat_pulldown"
    assert b["candidates"][0]["exercise_name"] == "lat_pulldown"


def test_build_sets_recovery_drop():
    recs = [{"timestamp": T0 + timedelta(seconds=i), "heart_rate": 150 - i} for i in range(60)]
    rest = fa.build_sets([_set(0, 0, 40, set_type="rest", cat=(None,), sub=(None,), reps=None, weight=None)], recs)[0]
    assert rest["hr_recovery"] == 40  # 150 -> 110


def test_build_sets_without_hr_or_weight():
    r = fa.build_sets([_set(0, 0, 20, reps=12, weight=None)], [])[0]
    assert r["hr_avg"] is None and r["volume_kg"] is None and r["est_1rm_kg"] is None


def test_summarize_session():
    msgs = [_set(0, 0, 20, reps=10, weight=50.0), _set(1, 40, 20, reps=5, weight=70.0),
            _set(2, 80, 20, reps=0, weight=0.0),
            _set(3, 120, 20, set_type="rest", cat=(None,), sub=(None,), reps=None, weight=None),
            _set(4, 160, 20, cat=(28, None, None), reps=15, weight=None)]
    summ = fa.summarize_session(fa.build_sets(msgs, _records()))
    assert summ["total_sets"] == 3  # reps=0 and rest excluded
    assert summ["total_volume_kg"] == 850.0
    bench = summ["exercises"]["bench_press"]
    assert bench["top_set"]["weight_kg"] == 70.0 and bench["sets"] == 2
    assert bench["best_est_1rm_kg"] == pytest.approx(81.7, abs=0.05)
    assert summ["exercises"]["squat"]["best_est_1rm_kg"] is None


# ── download / unzip ─────────────────────────────────────────
def _zip(name, data):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, data)
    return buf.getvalue()


def test_extract_fit_bytes():
    assert fa.extract_fit_bytes(_zip("123_ACTIVITY.fit", FAKE_FIT)) == FAKE_FIT
    assert fa.extract_fit_bytes(FAKE_FIT) == FAKE_FIT
    with pytest.raises(ValueError):
        fa.extract_fit_bytes(_zip("readme.txt", b"hi"))
    with pytest.raises(ValueError):
        fa.extract_fit_bytes(b"not a fit file at all")


def test_download_fit_caches(tmp_path):
    api = MagicMock()
    api.get_bytes.return_value = _zip("../../evil_ACTIVITY.fit", FAKE_FIT)
    p = fa.download_fit(api, 42, tmp_path)
    assert p == tmp_path / "42.fit" and p.read_bytes() == FAKE_FIT
    fa.download_fit(api, 42, tmp_path)
    assert api.get_bytes.call_count == 1  # second call skipped
    assert list(tmp_path.iterdir()) == [p]
    api.get_bytes.assert_called_with("/download-service/files/activity/42")


def test_download_fit_empty_body(tmp_path):
    api = MagicMock()
    api.get_bytes.return_value = None
    with pytest.raises(ValueError):
        fa.download_fit(api, 1, tmp_path)


def test_client_get_bytes():
    s = MagicMock()
    s.post.return_value = MagicMock(status_code=200, text="jwt")
    ok = MagicMock(status_code=200, content=b"PKbytes")
    s.get.side_effect = [MagicMock(status_code=401, content=b""), ok]
    c = GarminPersonalAPI(api_key="GCDC_test", throttle=0, session=s)
    assert c.get_bytes("/x") == b"PKbytes"
    assert s.post.call_count == 2  # re-auth once on 401
    s.get.side_effect = [MagicMock(status_code=404, content=b"")]
    with pytest.raises(GarminNotAvailable):
        c.get_bytes("/y")


# ── schema / upsert ──────────────────────────────────────────
def test_schema_has_strength_sets():
    assert "CREATE TABLE IF NOT EXISTS strength_sets" in BASE_SCHEMA_SQL
    assert "PRIMARY KEY (activity_id, set_index)" in BASE_SCHEMA_SQL


def test_upsert_strength_sets_placeholders():
    cur = MagicMock()
    rows = fa.build_sets([_set(0, 0, 20)], _records())
    assert upsert_strength_sets(cur, rows, activity_id=7) == 1
    sql, vals = cur.execute.call_args.args
    assert sql.count("%s") == len(STRENGTH_SET_COLS) == len(vals)
    assert "ON CONFLICT (activity_id, set_index)" in sql
    assert vals[0] == 7 and vals[STRENGTH_SET_COLS.index("candidate_categories")].startswith("[")


# ── API aggregation ──────────────────────────────────────────
def _row(aid, d, ex, idx, reps, w, hr=100.0):
    return {"activity_id": aid, "workout_date": d, "activity_name": "Strength", "duration_sec": 3600,
            "session_avg_hr": 110, "set_index": idx, "reps": reps, "weight_kg": w,
            "volume_kg": reps * w, "est_1rm_kg": fa.epley_1rm(w, reps), "hr_avg": hr, "exercise": ex}


def test_build_sessions_and_progress():
    rows = [_row(1, "2030-01-01", "bench_press", 0, 10, 50), _row(1, "2030-01-01", "bench_press", 2, 5, 70),
            _row(1, "2030-01-01", "squat", 4, 8, 100), _row(2, "2030-01-08", "bench_press", 0, 8, 75)]
    sessions = strength_routes.build_sessions(rows)
    assert [s["activity_id"] for s in sessions] == [2, 1]
    s1 = sessions[1]
    assert s1["total_sets"] == 3 and s1["total_volume_kg"] == 1650.0
    bench = next(e for e in s1["exercises"] if e["exercise"] == "bench_press")
    assert bench["sets"] == 2 and bench["top_weight_kg"] == 70 and bench["volume_kg"] == 850.0
    prog = strength_routes.build_progress([r for r in rows if r["exercise"] == "bench_press"])
    assert [p["date"] for p in prog] == ["2030-01-01", "2030-01-08"]
    assert prog[0]["top_weight_kg"] == 70 and prog[0]["top_set_reps"] == 5
    assert prog[1]["best_est_1rm_kg"] == pytest.approx(95.0)


def test_progress_of_a_bodyweight_exercise_keeps_the_best_set():
    rows = [{**_row(1, "2030-01-01", "pull_up", i, reps, 0), "weight_kg": None, "volume_kg": None, "est_1rm_kg": None}
            for i, reps in enumerate((10, 12, 9))]
    prog = strength_routes.build_progress(rows)
    assert prog[0]["top_weight_kg"] is None and prog[0]["top_set_reps"] == 12 and prog[0]["reps"] == 31


def test_strength_endpoints(monkeypatch):
    from src import api as api_mod
    rows = [_row(1, "2030-01-01", "bench_press", 0, 10, 50)]
    monkeypatch.setattr(strength_routes, "_fetch_all", lambda q, p=None: rows)
    out = api_mod.strength_sessions(days=30)
    assert out["summary"]["sessions"] == 1 and out["data"][0]["exercises"][0]["exercise"] == "bench_press"
    assert api_mod.strength_progress(exercise="bench_press", days=30)["data"][0]["top_weight_kg"] == 50
    monkeypatch.setattr(strength_routes, "_fetch_all", lambda q, p=None: [
        {"set_index": 0, "category": "SQUAT", "exercise_name": None, "exercise": "squat"}])
    sets = api_mod.strength_sets(activity_id=1)
    assert sets["count"] == 1 and sets["data"][0]["exercise"] == "squat" and sets["data"][0]["label"] == "Squat"


# ── fetcher hook ─────────────────────────────────────────────
def _acts():
    return pd.DataFrame([
        {"activity_id": 1, "type_key": "strength_training"},
        {"activity_id": 2, "type_key": "running"},
        {"activity_id": 3, "type_key": "strength_training"},
    ])


def test_fetch_fit_data_isolates_failures(tmp_path, monkeypatch):
    calls = []

    def fake_sets(api, aid, fit_dir):
        calls.append(("sets", aid))
        if aid == 1:
            raise RuntimeError("boom")
        return [{"activity_id": aid, "set_index": 0, "set_type": "active", "reps": 5, "weight_kg": 20.0}]

    monkeypatch.setattr(fa, "fetch_strength_sets", fake_sets)
    monkeypatch.setattr(fa, "download_fit", lambda api, aid, fit_dir: calls.append(("fit", aid)))
    f = EnhancedGarminDataFetcher(local=True, data_dir=tmp_path, api=MagicMock())
    rows = f._fetch_fit_data(_acts())
    assert [r["activity_id"] for r in rows] == [3]
    assert ("fit", 2) in calls and f.failures["fit"] == 1


def test_store_strength_local_upserts(tmp_path):
    f = EnhancedGarminDataFetcher(local=True, data_dir=tmp_path, api=MagicMock())
    r = {"activity_id": 3, "set_index": 0, "set_type": "active", "reps": 5, "weight_kg": 20.0}
    assert f._store_strength_local([r]) == 1
    assert f._store_strength_local([dict(r, reps=6), dict(r, set_index=1)]) == 2
    df = pd.read_csv(tmp_path / "strength_sets.csv")
    assert len(df) == 2 and df.sort_values("set_index")["reps"].tolist() == [6, 5]
