"""Performance view: pure functions (no DB) and the route on an isolated temporary schema (skipped without a
DB). Synthetic numbers only."""
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest

from src.routes import performance as perf

D0 = date(2030, 3, 3)            # a Sunday
TODAY = D0 + timedelta(days=23)  # Tuesday of the 4th week (week start D0 + 21)


def d(n):
    return D0 + timedelta(days=n)


# ---- muscle groups -----------------------------------------------------------------------------

@pytest.mark.parametrize("name,group", [
    ("overhead_barbell_squat", "legs"), ("barbell_back_squat", "legs"),
    ("reverse_flye", "shoulders"), ("face_pull", "shoulders"), ("lateral_raise", "shoulders"),
    ("overhead_press", "shoulders"), ("barbell_shoulder_press", "shoulders"), ("military_press", "shoulders"),
    ("leg_extension", "legs"), ("leg_curl", "legs"), ("leg_press", "legs"), ("romanian_deadlift", "legs"),
    ("triceps_extension", "arms"), ("cable_pressdown", "arms"), ("hammer_curl", "arms"),
    ("barbell_bench_press", "chest"), ("push_up", "chest"), ("dip", "chest"), ("cable_crossover", "chest"),
    ("incline_dumbbell_flye", "chest"),
    ("pull_up", "back"), ("chin_up", "back"), ("seated_cable_row", "back"), ("lat_pulldown", "back"),
    ("back_extension", "back"), ("shrug", "back"),
    ("walking_lunge", "legs"), ("bulgarian_split_squat", "legs"), ("standing_calf_raise", "legs"),
    ("hip_thrust", "legs"), ("step_up", "legs"),
    ("plank", "core"), ("crunch", "core"), ("hanging_leg_raise", "core"), ("ab_wheel", "core"), ("l_sit", "core"),
    ("kettlebell_swing", "other"), ("", "other"), (None, "other"),
])
def test_muscle_group_rules(name, group):
    assert perf.muscle_group(name) == group


def test_weekly_sets_counts_hard_sets_only_and_buckets_weeks():
    rows = [
        {"exercise": "barbell_back_squat", "date": d(22), "reps": 5, "is_warmup": False},
        {"exercise": "barbell_back_squat", "date": d(23), "reps": 5, "is_warmup": False},
        {"exercise": "barbell_back_squat", "date": d(23), "reps": 10, "is_warmup": True},    # warm-up: ignored
        {"exercise": "lateral_raise", "date": d(23), "reps": 0, "is_warmup": False},          # no reps: ignored
        {"exercise": "lateral_raise", "date": d(22), "reps": 12, "is_warmup": False},
        {"exercise": "pull_up", "date": d(6), "reps": 8, "is_warmup": False},                 # Saturday of week 1
        {"exercise": "pull_up", "date": d(7), "reps": 8, "is_warmup": False},                 # Sunday of week 2
        {"exercise": "pull_up", "date": d(-200), "reps": 8, "is_warmup": False},              # outside the 8 weeks
    ]
    b = perf.weekly_sets_block(rows, TODAY)
    assert b["target_range"] == [10, 20] and len(b["weeks"]) == 8
    assert b["weeks"][-1]["week_start"] == d(21).isoformat()
    cur = b["weeks"][-1]
    assert cur["sets"]["legs"] == 2 and cur["sets"]["shoulders"] == 1 and cur["total"] == 3
    by = {w["week_start"]: w for w in b["weeks"]}
    assert by[d(0).isoformat()]["sets"]["back"] == 1 and by[d(7).isoformat()]["sets"]["back"] == 1
    assert sum(w["total"] for w in b["weeks"]) == 5


def test_weekly_sets_empty():
    b = perf.weekly_sets_block([], TODAY)
    assert all(w["total"] == 0 for w in b["weeks"]) and len(b["weeks"]) == 8


# ---- adherence ---------------------------------------------------------------------------------

def test_adherence_done_by_date_and_streak():
    committed = [d(0), d(2), d(7), d(9), d(14), d(16), d(21), d(23), d(25)]  # 2 per week, 3 in the current one
    done = [d(0), d(2), d(7), d(9), d(14)]                                   # w0, w1 complete, w2 half
    sessions = [d(0), d(2), d(3), d(7), d(9), d(14)]
    b = perf.adherence_block(committed, done, sessions, TODAY)
    by = {w["week_start"]: w for w in b["weeks"]}
    assert by[d(0).isoformat()] == {"week_start": d(0).isoformat(), "committed": 2, "done": 2, "sessions": 3,
                                    "current": False}
    assert by[d(14).isoformat()]["done"] == 1 and by[d(21).isoformat()]["committed"] == 3
    assert by[d(21).isoformat()]["current"] is True
    assert b["streak_weeks"] == 0           # the last completed week (w2) is half done
    done.append(d(16))
    assert perf.adherence_block(committed, done, sessions, TODAY)["streak_weeks"] == 3


def test_adherence_streak_needs_commitments_and_ignores_extra_sessions():
    b = perf.adherence_block([], [d(0)], [d(0), d(1), d(2)], TODAY)
    assert b["streak_weeks"] == 0 and b["weeks"][4]["sessions"] == 3 and b["weeks"][4]["committed"] == 0
    # a session on another day does not complete a committed occurrence
    b = perf.adherence_block([d(14)], [d(15)], [d(15)], TODAY)
    assert b["weeks"][6]["done"] == 0 and b["weeks"][6]["committed"] == 1 and b["streak_weeks"] == 0


# ---- load --------------------------------------------------------------------------------------

def test_debrief_minutes_prefers_breakdown():
    assert perf.debrief_minutes({"duration_min": 45}, 3600) == 45.0
    assert perf.debrief_minutes('{"duration_min": 30}', None) == 30.0
    assert perf.debrief_minutes({}, 3600) == 60.0
    assert perf.debrief_minutes(None, None) is None
    assert perf.debrief_minutes("not json", 600) == 10.0


def test_load_srpe_change_and_jump():
    acts = [{"date": d(0), "activity_type": "running", "duration_sec": 1800},
            {"date": d(1), "activity_type": "walking", "duration_sec": 3600},          # walking excluded
            {"date": d(7), "activity_type": "strength_training", "duration_sec": 3600},
            {"date": d(14), "activity_type": "strength_training", "duration_sec": 3600}]
    deb = [{"date": d(0), "rpe": 5, "minutes": 30.0},      # 150
           {"date": d(7), "rpe": 8, "minutes": 60.0},      # 480 -> +220% jump
           {"date": d(14), "rpe": 8, "minutes": 70.0},     # 560 -> +16.7%
           {"date": d(21), "rpe": None, "minutes": 60.0}]  # unanswered: ignored
    b = perf.load_block(acts, deb, TODAY)
    by = {w["week_start"]: w for w in b["weeks"]}
    assert by[d(0).isoformat()]["minutes"] == 30.0 and by[d(0).isoformat()]["srpe"] == 150.0
    assert by[d(0).isoformat()]["change_pct"] is None and by[d(0).isoformat()]["jump"] is False
    assert by[d(7).isoformat()]["change_pct"] == 220.0 and by[d(7).isoformat()]["jump"] is True
    assert by[d(14).isoformat()]["change_pct"] == pytest.approx(16.7) and by[d(14).isoformat()]["jump"] is False
    assert by[d(21).isoformat()]["srpe"] == 0.0 and by[d(21).isoformat()]["change_pct"] == -100.0
    assert by[d(21).isoformat()]["jump"] is False
    assert len(b["weeks"]) == 8


def test_load_exactly_30_pct_is_not_a_jump():
    deb = [{"date": d(0), "rpe": 5, "minutes": 100.0}, {"date": d(7), "rpe": 5, "minutes": 130.0}]
    by = {w["week_start"]: w for w in perf.load_block([], deb, TODAY)["weeks"]}
    assert by[d(7).isoformat()]["change_pct"] == 30.0 and by[d(7).isoformat()]["jump"] is False


# ---- running / swimming ------------------------------------------------------------------------

def test_run_rows_pace_and_efficiency():
    acts = [{"date": d(20), "activity_type": "running", "distance_m": 5000, "duration_sec": 1500, "average_hr": 150},
            {"date": d(10), "activity_type": "treadmill_running", "distance_m": 3000, "duration_sec": 1080,
             "average_hr": None},
            {"date": d(10), "activity_type": "cycling", "distance_m": 9000, "duration_sec": 1800, "average_hr": 120},
            {"date": d(-300), "activity_type": "running", "distance_m": 5000, "duration_sec": 1500, "average_hr": 150},
            {"date": d(12), "activity_type": "running", "distance_m": 0, "duration_sec": 1500, "average_hr": 150}]
    rows = perf.run_rows(acts, TODAY)
    assert [r["date"] for r in rows] == [d(10).isoformat(), d(20).isoformat()]
    r = rows[1]
    assert r["distance_km"] == 5.0 and r["pace_s_per_km"] == 300.0 and r["avg_hr"] == 150
    assert r["efficiency"] == pytest.approx(200 / 150, abs=1e-3)       # 200 m/min over 150 bpm
    assert rows[0]["efficiency"] is None and rows[0]["pace_s_per_km"] == 360.0


def test_trend_per_30d():
    pts = [(d(k), 1.0 + k * 0.01) for k in (0, 5, 12, 20)]
    assert perf.trend_per_30d(pts) == pytest.approx(0.3)
    assert perf.trend_per_30d(pts[:3]) is None                          # fewer than 4 runs
    assert perf.trend_per_30d([(d(0), 1.0)] * 4) is None                # no time spread


def test_running_block_trend_only_with_four_runs():
    def run(k, hr):
        return {"date": d(k), "activity_type": "running", "distance_m": 5000, "duration_sec": 1500,
                "average_hr": hr}
    few = perf.running_block([run(0, 150), run(5, 148), run(10, 146)], TODAY)
    assert few["efficiency_trend_per_30d"] is None and len(few["runs"]) == 3
    many = perf.running_block([run(0, 150), run(5, 148), run(10, 146), run(15, 144)], TODAY)
    assert many["efficiency_trend_per_30d"] > 0                          # same pace, lower HR: improving
    assert perf.running_block([], TODAY) == {"runs": [], "efficiency_trend_per_30d": None}


def test_swim_rows():
    acts = [{"date": d(3), "activity_type": "lap_swimming", "distance_m": 1000, "duration_sec": 1800},
            {"date": d(1), "activity_type": "open_water_swimming", "distance_m": 400, "duration_sec": 0},
            {"date": d(2), "activity_type": "running", "distance_m": 400, "duration_sec": 100}]
    rows = perf.swim_rows(acts, TODAY)
    assert rows == [{"date": d(3).isoformat(), "distance_m": 1000.0, "pace_s_per_100m": 180.0}]


# ---- recovery ----------------------------------------------------------------------------------

def test_rhr_flag_when_week_is_5_above_baseline():
    pts = [(TODAY - timedelta(days=k), 64.0 if k < 7 else 55.0) for k in range(28)]
    b = perf.rhr_block(pts, TODAY)
    assert b["avg7"] == 64.0
    assert b["baseline28"] == pytest.approx((7 * 64 + 21 * 55) / 28, abs=0.05)
    assert b["delta"] == pytest.approx(6.8, abs=0.1) and b["flag"] is True
    assert len(b["series"]) == 28 and b["series"][-1]["avg7"] == 64.0
    assert b["series"][0]["baseline28"] == 55.0


def test_rhr_no_flag_below_threshold_and_empty():
    pts = [(TODAY - timedelta(days=k), 60.0 if k < 7 else 57.0) for k in range(28)]
    assert perf.rhr_block(pts, TODAY)["flag"] is False
    e = perf.rhr_block([], TODAY)
    assert e["series"] == [] and e["flag"] is False and e["avg7"] is None and e["delta"] is None


def test_rhr_series_limited_to_60_days_but_baseline_uses_older_data():
    pts = [(TODAY - timedelta(days=k), 50.0) for k in range(0, 80)]
    b = perf.rhr_block(pts, TODAY)
    assert len(b["series"]) == 60 and b["flag"] is False


# ---- body --------------------------------------------------------------------------------------

def test_waist_tape_wins_and_change():
    b = perf.waist_block({d(0): 95.0, d(10): 93.0}, {d(10): 92.5, d(5): 94.0})
    assert [p["waist_cm"] for p in b["series"]] == [95.0, 94.0, 92.5]
    assert b["latest_cm"] == 92.5 and b["change_cm"] == -2.5
    assert perf.waist_block({}, {}) == {"series": [], "latest_cm": None, "change_cm": None}


def test_protein_days_at_target():
    by = {TODAY: 160.0, TODAY - timedelta(days=1): 140.0, TODAY - timedelta(days=2): 150.0,
          TODAY - timedelta(days=3): 0.0, TODAY - timedelta(days=20): 200.0}
    b = perf.protein_block(by, 150.0, TODAY)
    assert b == {"window_days": 14, "target_g": 150.0, "days_logged": 3, "days_at_target": 2}
    nt = perf.protein_block(by, None, TODAY)
    assert nt["days_logged"] == 3 and nt["days_at_target"] is None
    assert perf.protein_block({}, 150.0, TODAY)["days_logged"] == 0


# ---- fitness tests -----------------------------------------------------------------------------

def test_tests_first_latest_change_and_direction():
    rows = [
        {"id": 3, "date": d(30), "test_key": "run_5k_time", "value": 1700.0, "unit": "s", "reps": None},
        {"id": 1, "date": d(0), "test_key": "run_5k_time", "value": 1800.0, "unit": "s", "reps": None},
        {"id": 2, "date": d(0), "test_key": "pullups_max", "value": 8.0, "unit": "reps", "reps": None},
        {"id": 4, "date": d(30), "test_key": "pullups_max", "value": 6.0, "unit": "reps", "reps": None},
        {"id": 5, "date": d(0), "test_key": "squat_5rm", "value": 100.0, "unit": "kg", "reps": 5},
        {"id": 6, "date": d(0), "test_key": "swim_400_free", "value": 500.0, "unit": "s", "reps": None},
        {"id": 7, "date": d(9), "test_key": "swim_400_free", "value": 520.0, "unit": "s", "reps": None},
        {"id": 8, "date": d(9), "test_key": "dead_hang_max", "value": 40.0, "unit": None, "reps": None},
    ]
    out = {t["key"]: t for t in perf.tests_block(rows)}
    run = out["run_5k_time"]
    assert run["better"] == "lower" and run["change"] == -100.0 and run["improved"] is True
    assert run["first"]["value"] == 1800.0 and run["latest"]["date"] == d(30).isoformat()
    pu = out["pullups_max"]
    assert pu["better"] == "higher" and pu["change"] == -2.0 and pu["improved"] is False
    sq = out["squat_5rm"]
    assert sq["change"] is None and sq["improved"] is None and sq["count"] == 1
    assert sq["latest"]["est_1rm_kg"] == pytest.approx(116.7) and sq["latest"]["reps"] == 5
    assert out["swim_400_free"]["improved"] is False                     # slower
    assert out["dead_hang_max"]["unit"] == "s"                           # unit falls back to the catalogue
    assert perf.tests_block([]) == []


# ---- route -------------------------------------------------------------------------------------

def _make_client(monkeypatch, seed):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    schema = f"perf_test_{uuid.uuid4().hex[:8]}"
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.setenv("SCHEDULE_TZ", "UTC")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    if seed:
        _seed()
    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(perf.router)
    return TestClient(app), conn, schema


def _seed():
    from src.base_schema import bootstrap_base_schema, ensure_onboarding_schema
    from src.coach.debrief_schema import ensure_debrief_schema
    from src.nutrition import db
    from src.routes.onboarding import today_local
    from src.schedule.schema import ensure_schedule_schema

    today = today_local()
    w0 = perf.week_start(today)
    w1, w2 = w0 - timedelta(days=7), w0 - timedelta(days=14)
    with db.cursor() as cur:
        bootstrap_base_schema(cur)
        ensure_onboarding_schema(cur)
        ensure_debrief_schema(cur)
        ensure_schedule_schema(cur)
        cur.execute("INSERT INTO user_profile (id, start_date, start_weight_kg, goal_date, goal_weight_kg, "
                    "protein_target_g) VALUES (1, %s, 100, %s, 90, 150)",
                    (today - timedelta(days=30), today + timedelta(days=70)))
        # training entry every Sunday, from two weeks ago to the end of this week
        start = datetime(w2.year, w2.month, w2.day, 7, 0, tzinfo=timezone.utc)
        cur.execute("INSERT INTO schedule_events (title, start_at, end_at, kind, repeat_weekly_until) "
                    "VALUES ('Gym', %s, %s, 'training', %s), ('Work', %s, %s, 'work', %s)",
                    (start, start + timedelta(hours=1), w0 + timedelta(days=6),
                     start, start + timedelta(hours=8), w0 + timedelta(days=6)))
        # activities: run w2 (Sunday), strength w1 (Sunday), walking, 4 runs for the trend, a swim
        cur.execute("INSERT INTO activities (activity_id, date, activity_type, duration_sec, distance_m, average_hr) "
                    "VALUES (1, %s, 'running', 1800, 5000, 150), (2, %s, 'strength_training', 3600, NULL, 110), "
                    "(3, %s, 'walking', 3600, 4000, 90), (4, %s, 'lap_swimming', 1800, 1000, 120), "
                    "(5, %s, 'running', 1500, 5000, 148), (6, %s, 'running', 1500, 5000, 146), "
                    "(7, %s, 'running', 1500, 5000, 144)",
                    (w2, w1, w1, w1 + timedelta(days=2), w0 - timedelta(days=36),
                     w0 - timedelta(days=29), w0 - timedelta(days=22)))
        cur.execute("INSERT INTO strength_sets_exact (activity_id, set_order, exercise_name, category, reps, "
                    "weight_kg) VALUES (2, 0, 'barbell_back_squat', 'WARM_UP', 10, 40), "
                    "(2, 1, 'barbell_back_squat', 'SQUAT', 5, 80), (2, 2, 'barbell_back_squat', 'SQUAT', 3, 85), "
                    "(2, 3, 'lateral_raise', 'LATERAL_RAISE', 12, 8)")
        cur.execute("INSERT INTO workout_debriefs (activity_id, activity_date, activity_type, status, feeling, rpe, "
                    "enjoyment, breakdown) VALUES (1, %s, 'running', 'answered', 4, 5, 4, NULL), "
                    "(2, %s, 'strength_training', 'answered', 3, 7, 5, '{\"duration_min\": 60}'), "
                    "(4, %s, 'lap_swimming', 'pending', NULL, NULL, NULL, NULL)",
                    (w2, w1, w1 + timedelta(days=2)))
        for k in range(28):
            cur.execute("INSERT INTO daily_metrics (date, resting_hr, weight_kg) VALUES (%s, %s, %s)",
                        (today - timedelta(days=k), 64 if k < 7 else 55, 97.0 + k * 0.05))
        cur.execute("INSERT INTO body_measurements (date, waist_navel_cm) VALUES (%s, 95.0)",
                    (today - timedelta(days=20),))
        cur.execute("INSERT INTO daily_checkin (date, sleep_hours, sleep_quality, waist_cm) VALUES "
                    "(%s, 7.5, 4, 93.5), (%s, 6.0, 2, NULL)", (today - timedelta(days=1), today - timedelta(days=2)))
        for k, prot in ((1, 160), (2, 140), (3, 155)):
            cur.execute("INSERT INTO meals (id, eaten_at, status) VALUES (%s, %s, 'confirmed')",
                        (k, datetime.combine(today - timedelta(days=k), datetime.min.time().replace(hour=12),
                                             tzinfo=timezone.utc)))
            cur.execute("INSERT INTO meal_items (meal_id, name, protein_g) VALUES (%s, 'x', %s)", (k, prot))
        cur.execute("INSERT INTO fitness_tests (date, test_key, value, unit, reps) VALUES "
                    "(%s, 'run_5k_time', 1800, 's', NULL), (%s, 'run_5k_time', 1700, 's', NULL), "
                    "(%s, 'squat_5rm', 100, 'kg', 5)",
                    (today - timedelta(days=60), today - timedelta(days=1), today - timedelta(days=1)))


@pytest.fixture()
def client(monkeypatch):
    c, conn, schema = _make_client(monkeypatch, seed=True)
    yield c
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


@pytest.fixture()
def empty_client(monkeypatch):
    c, conn, schema = _make_client(monkeypatch, seed=False)
    yield c
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


def test_performance_route_all_blocks(client):
    r = client.get("/api/v1/performance")
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) == {"today", "lifts", "weekly_sets", "adherence", "load", "running", "swimming", "recovery",
                      "body", "tests"}
    lifts = {l["key"]: l for l in j["lifts"]}
    assert lifts["squat"]["latest"] == pytest.approx(round(85 * (1 + 3 / 30), 1))
    ws = j["weekly_sets"]
    assert ws["target_range"] == [10, 20]
    assert ws["weeks"][-2]["sets"]["legs"] == 2 and ws["weeks"][-2]["sets"]["shoulders"] == 1  # warm-up excluded
    ad = j["adherence"]
    assert [w["committed"] for w in ad["weeks"][-3:]] == [1, 1, 1]
    assert [w["done"] for w in ad["weeks"][-3:]] == [1, 1, 0]
    assert ad["weeks"][-3]["sessions"] == 1 and ad["weeks"][-2]["sessions"] == 2  # walking is not a session
    assert ad["streak_weeks"] == 2
    load = {w["week_start"]: w for w in j["load"]["weeks"]}
    wk = [w for w in j["load"]["weeks"]]
    assert wk[-3]["srpe"] == 150.0 and wk[-2]["srpe"] == 420.0
    assert wk[-2]["jump"] is True and wk[-2]["change_pct"] == 180.0 and len(load) == 8
    run = j["running"]
    assert len(run["runs"]) == 4 and run["efficiency_trend_per_30d"] is not None
    assert j["swimming"]["swims"][0]["pace_s_per_100m"] == 180.0
    rec = j["recovery"]
    assert rec["resting_hr"]["flag"] is True and rec["resting_hr"]["avg7"] == 64.0
    assert [c["sleep_hours"] for c in rec["checkin"]] == [6.0, 7.5]
    assert [(x["feeling"], x["rpe"], x["enjoyment"]) for x in rec["debriefs"]] == [(4, 5, 4), (3, 7, 5)]
    body = j["body"]
    assert body["weight"]["latest"]["weight_kg"] == 97.0 and body["weight"]["goal"]["goal_kg"] == 90.0
    assert body["waist"]["latest_cm"] == 93.5 and body["waist"]["change_cm"] == -1.5
    assert body["protein"] == {"window_days": 14, "target_g": 150.0, "days_logged": 3, "days_at_target": 2}
    t = {x["key"]: x for x in j["tests"]}
    assert t["run_5k_time"]["improved"] is True and t["run_5k_time"]["change"] == -100.0
    assert t["squat_5rm"]["latest"]["est_1rm_kg"] == pytest.approx(116.7)


def test_performance_route_prefers_truth_view(client):
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("CREATE VIEW strength_sets_truth AS SELECT * FROM strength_sets_effective "
                    "WHERE exercise <> 'lateral_raise'")
    j = client.get("/api/v1/performance").json()
    sets = j["weekly_sets"]["weeks"][-2]["sets"]
    assert sets["shoulders"] == 0 and sets["legs"] == 2


def test_performance_route_empty_database(empty_client, monkeypatch):
    import contextlib
    import os

    from src.nutrition import db

    real = db.cursor
    schema = os.environ["NUTRITION_DB_SCHEMA"]

    @contextlib.contextmanager
    def only_schema():  # the connection falls back to public: pin it to the empty schema
        with real() as cur:
            cur.execute(f"SET LOCAL search_path = {schema}")
            yield cur

    monkeypatch.setattr(db, "cursor", only_schema)
    r = empty_client.get("/api/v1/performance")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["lifts"] == [] and j["tests"] == [] and j["running"]["runs"] == []
    assert j["swimming"]["swims"] == [] and all(w["total"] == 0 for w in j["weekly_sets"]["weeks"])
    assert j["adherence"]["streak_weeks"] == 0 and j["recovery"]["resting_hr"]["flag"] is False
    assert j["body"]["protein"]["days_logged"] == 0 and j["body"]["weight"]["latest"] is None
