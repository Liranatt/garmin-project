"""Exact (post-edit) strength sets - synthetic data only (no real workouts)."""
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock

import exact_sets as xs
from base_schema import BASE_SCHEMA_SQL, STRENGTH_EXACT_COLS, STRENGTH_EXACT_SQL, upsert_strength_exact
from src.routes import strength as strength_routes

TEXT = """N 0:BENCH_PRESS/FAKE_PRESS 1:PULL_UP/ 2:WARM_UP/
N 3:LATERAL_RAISE/RING_DIP
A101 100000,2,5,x,120,100 100500,0,8,60,30,100 101000,0,6,62.5,28,100
A101 101500,1,10,B,40,55 ,3,8,B,20,100
A102 235900,1,5,0,30,100 000100,1,x,x,30,100
"""


def test_parse_dictionary_and_multiline():
    p = xs.parse_text(TEXT)
    assert p.dictionary[1] == ("PULL_UP", None) and p.dictionary[3] == ("LATERAL_RAISE", "RING_DIP")
    assert sorted(p.activities) == [101, 102]
    assert len(p.activities[101]) == 5  # two lines concatenated
    s = p.activities[101]
    assert s[0]["weight_kg"] is None and not s[0]["is_bodyweight"] and s[0]["reps"] == 5
    assert s[2]["weight_kg"] == 62.5
    assert s[3]["is_bodyweight"] and s[3]["weight_kg"] is None and s[3]["probability"] == 55
    assert s[4]["tod"] is None  # missing time
    assert p.activities[102][0]["weight_kg"] == 0 and p.activities[102][1]["reps"] is None


def test_rows_dates_rollover_and_missing_time():
    p = xs.parse_text(TEXT)
    rows = xs.build_rows(p, {101: date(2030, 1, 1), 102: date(2030, 1, 1)}, datetime(2030, 2, 1))
    r101 = [r for r in rows if r["activity_id"] == 101]
    assert r101[0]["start_time_utc"] == datetime(2030, 1, 1, 10, 0, 0)
    assert r101[4]["start_time_utc"] is None and r101[4]["set_order"] == 4
    assert (r101[0]["category"], r101[0]["exercise_name"]) == ("WARM_UP", None)
    assert r101[4]["exercise_name"] == "RING_DIP"
    r102 = [r for r in rows if r["activity_id"] == 102]
    assert r102[1]["start_time_utc"] == datetime(2030, 1, 2, 0, 1, 0)  # midnight passed
    assert all(r["source"] == "garmin_connect_web" for r in rows)


def test_first_set_picks_nearest_day_to_datetime_ref():
    p = xs.parse_text("N 0:ROW/\nA7 000500,0,8,20,30,100\n")
    rows = xs.build_rows(p, {7: datetime(2030, 1, 1, 23, 58, 0)})
    assert rows[0]["start_time_utc"] == datetime(2030, 1, 2, 0, 5, 0)


def test_small_backwards_glitch_does_not_roll_date():
    p = xs.parse_text("N 0:ROW/\nA7 182248,0,8,20,30,100 155333,0,8,20,30,100\n")
    rows = xs.build_rows(p, {7: date(2030, 1, 1)})
    assert rows[1]["start_time_utc"].date() == date(2030, 1, 1)


def test_pretty_names_and_keys():
    assert xs.pretty_name("barbell_bench_press") == "Barbell Bench Press"
    assert xs.pretty_name("BARBELL_BENCH_PRESS") == "Barbell Bench Press"
    assert xs.pretty_name("pull_up") == "Pull-up" and xs.pretty_name("warm_up") == "Warm-up"
    assert xs.pretty_name(None) == "Unknown"
    assert xs.exercise_key("PULL_UP", None) == "pull_up" and xs.exercise_key("ROW", "T_BAR_ROW") == "t_bar_row"
    assert xs.normalize_label("Bench-Press") == xs.normalize_label("bench_press")


def test_muscle_mapping():
    g = xs.muscle_groups
    assert g("LATERAL_RAISE", "RING_DIP") == ("chest", "triceps")  # name overrides category
    assert g("LATERAL_RAISE", "DUMBBELL_LATERAL_RAISE") == ("shoulders",)
    assert g("CORE", "GHD_BACK_EXTENSIONS") == ("back",) and g("CORE", "WEIGHTED_GHD_BACK_EXTENSIONS") == ("back",)
    assert g("CORE", "KNEELING_AB_WHEEL") == ("core",)
    assert g("BENCH_PRESS", "BARBELL_BENCH_PRESS") == ("chest",) and g("PULL_UP", None) == ("back",)
    assert g("CURL", "DUMBBELL_BICEPS_CURL") == ("biceps",) and g("SQUAT", None) == ("legs",)
    assert g("MOVE", "HAMSTRING_CURL") == ("legs",) and g("CRUNCH", "WEIGHTED_LEG_EXTENSIONS") == ("legs",)
    assert g("WARM_UP", None) == () and g("UNKNOWN", None) == ()
    assert set(sum((list(v) for v in xs._CATEGORY.values()), [])) <= set(xs.GROUPS)
    assert xs.is_warmup("WARM_UP") and not xs.is_warmup("ROW")


def _fit(i, t):
    return {"set_index": i, "start_time": t}


def test_align_by_time_then_order():
    t0 = datetime(2030, 1, 1, 10, 0, 0)
    fit = [_fit(0, t0), _fit(2, t0 + timedelta(seconds=100)), _fit(4, t0 + timedelta(seconds=200))]
    exact = [{"start_time_utc": t0 + timedelta(seconds=3)}, {"start_time_utc": None},
             {"start_time_utc": t0 + timedelta(seconds=200)}, {"start_time_utc": t0 + timedelta(seconds=900)}]
    pairs = xs.align_to_fit(exact, fit)
    assert [f["set_index"] if f else None for _, f in pairs] == [0, 2, 4, None]  # +-5 s, then order fallback


def test_schema_view_and_upsert():
    assert "CREATE TABLE IF NOT EXISTS strength_sets_exact" in BASE_SCHEMA_SQL
    assert "PRIMARY KEY (activity_id, set_order)" in BASE_SCHEMA_SQL
    assert "CREATE OR REPLACE VIEW strength_sets_effective" in BASE_SCHEMA_SQL
    assert "NOT EXISTS (SELECT 1 FROM strength_sets_exact" in STRENGTH_EXACT_SQL  # FIT-only fallback
    cur = MagicMock()
    rows = xs.build_rows(xs.parse_text(TEXT), {101: date(2030, 1, 1), 102: date(2030, 1, 1)})
    assert upsert_strength_exact(cur, rows) == len(rows)
    sql, vals = cur.execute.call_args_list[0].args
    assert sql.count("%s") == len(STRENGTH_EXACT_COLS) == len(vals)
    assert "ON CONFLICT (activity_id, set_order)" in sql
    deletes = [c.args for c in cur.execute.call_args_list if c.args[0].startswith("DELETE")]
    assert sorted(d[1] for d in deletes) == [(101, 5), (102, 2)]  # stale tail removed


def test_view_sql_statements_split_cleanly():
    stmts = [s.strip() for s in STRENGTH_EXACT_SQL.split(";") if s.strip()]
    assert len(stmts) == 2 and stmts[1].startswith("CREATE OR REPLACE VIEW")


def _eff(aid, d, ex, idx, reps, w, cat="BENCH_PRESS", name="X"):
    return {"activity_id": aid, "workout_date": d, "activity_name": "S", "duration_sec": 3600, "session_avg_hr": 100,
            "set_index": idx, "reps": reps, "weight_kg": w, "volume_kg": reps * w if w else None, "est_1rm_kg": None,
            "hr_avg": 120.0, "exercise": ex, "category": cat, "exercise_name": name}


def test_sessions_use_pretty_label_and_muscles():
    rows = [_eff(1, "2030-01-01", "ring_dip", 0, 8, None, "LATERAL_RAISE", "RING_DIP"),
            _eff(1, "2030-01-01", "pull_up", 1, 8, None, "PULL_UP", None)]
    ex = {e["exercise"]: e for e in strength_routes.build_sessions(rows)[0]["exercises"]}
    assert ex["ring_dip"]["label"] == "Ring Dip" and ex["ring_dip"]["muscles"] == ["chest", "triceps"]
    assert ex["pull_up"]["label"] == "Pull-up" and ex["pull_up"]["muscles"] == ["back"]


def test_working_rows_query_uses_effective_view_and_excludes_warmup(monkeypatch):
    seen = {}
    monkeypatch.setattr(strength_routes, "_fetch_all", lambda q, p=None: seen.update(q=q, p=p) or [])
    strength_routes.working_set_rows(30, "pull_up")
    assert "FROM strength_sets_effective" in seen["q"] and "NOT s.is_warmup" in seen["q"]
    assert seen["p"] == (30, "pull_up")


def test_effective_view_join_and_fallback_in_scratch_schema():
    """Runs the real view SQL in a throw-away schema on the local DB (skipped when unavailable)."""
    import uuid

    import pytest
    psycopg2 = pytest.importorskip("psycopg2")
    from base_schema import STRENGTH_SETS_SQL
    from db_utils import get_conn_str
    try:
        conn = psycopg2.connect(get_conn_str(), connect_timeout=3)
    except Exception:
        pytest.skip("no local database")
    conn.autocommit = True
    cur = conn.cursor()
    schema = "t_" + uuid.uuid4().hex[:10]
    try:
        cur.execute(f"CREATE SCHEMA {schema}")
        cur.execute(f"SET search_path TO {schema}")
        for sql in (STRENGTH_SETS_SQL, STRENGTH_EXACT_SQL):
            for stmt in sql.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
        t0 = datetime(2030, 1, 1, 10, 0, 0)
        # activity 1: FIT says bench_press 5x20 (pre-edit), exact says barbell press 8x60; HR/rest from FIT
        cur.execute("INSERT INTO strength_sets (activity_id,set_index,set_type,start_time,duration_sec,reps,weight_kg,"
                    "category_name,exercise_name,hr_avg,hr_max) VALUES (1,0,'active',%s,30,5,20,'bench_press',NULL,111,120)",
                    (t0 + timedelta(seconds=2),))
        cur.execute("INSERT INTO strength_sets (activity_id,set_index,set_type,start_time,duration_sec,hr_recovery) "
                    "VALUES (1,1,'rest',%s,90,17)", (t0 + timedelta(seconds=40),))
        # activity 2: FIT only
        cur.execute("INSERT INTO strength_sets (activity_id,set_index,set_type,start_time,duration_sec,reps,weight_kg,"
                    "category_name,exercise_name,hr_avg) VALUES (2,0,'active',%s,30,6,30,'row','t_bar_row',99)", (t0,))
        cur.execute("INSERT INTO strength_sets_exact (activity_id,set_order,start_time_utc,category,exercise_name,reps,"
                    "weight_kg,duration_sec) VALUES (1,0,%s,'BENCH_PRESS','BARBELL_BENCH_PRESS',8,60,31)", (t0,))
        cur.execute("INSERT INTO strength_sets_exact (activity_id,set_order,start_time_utc,category,reps,is_bodyweight) "
                    "VALUES (1,1,NULL,'WARM_UP',5,FALSE)")
        cur.execute("SELECT activity_id,set_index,exercise,reps,weight_kg,hr_avg,rest_sec,hr_recovery,duration_sec,"
                    "is_warmup,source,volume_kg,est_1rm_kg FROM strength_sets_effective ORDER BY activity_id,set_index")
        rows = cur.fetchall()
        assert rows[0][:9] == (1, 0, "barbell_bench_press", 8, 60, 111, 90, 17, 30)  # exact label/reps/weight, FIT HR/rest
        assert rows[0][10:] == ("exact", 480, 76.0)
        assert rows[1][2] == "warm_up" and rows[1][9] is True and rows[1][5] is None  # no time -> no FIT HR
        assert rows[2][:5] == (2, 0, "t_bar_row", 6, 30) and rows[2][10] == "fit"  # fallback to FIT-only
        assert len(rows) == 3
    finally:
        cur.execute("SET search_path TO public")
        cur.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.close()
