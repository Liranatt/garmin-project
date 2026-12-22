"""Coach home progress: trend/goal math, weekly sessions streak, key-lift bests, and the route on an
isolated temporary schema (skipped without a DB). Synthetic numbers only."""
import uuid
from datetime import date, timedelta

import pytest

from src.routes import home

D0 = date(2030, 3, 3)  # a Sunday


def test_trend_first_point_and_gap_weighting():
    pts = [(D0, 90.0), (D0 + timedelta(days=1), 89.0)]
    tr = home.trend_series(pts)
    assert tr[0][1] == 90.0
    assert tr[1][1] == pytest.approx(90.0 + 0.1 * (89.0 - 90.0))
    # same drop after a 7-day gap moves the trend as much as 7 daily weigh-ins would
    gap = home.trend_series([(D0, 90.0), (D0 + timedelta(days=7), 89.0)])
    assert gap[1][1] == pytest.approx(90.0 - (1 - 0.9 ** 7))


def test_trend_sorts_input():
    a = home.trend_series([(D0 + timedelta(days=2), 88.0), (D0, 90.0)])
    assert [d for d, _ in a] == [D0, D0 + timedelta(days=2)]


def test_weekly_rate_slope_and_min_points():
    today = D0 + timedelta(days=20)
    pts = [(today - timedelta(days=k), 80.0 + k * (0.5 / 7)) for k in range(0, 20, 2)]  # losing 0.5 kg/week
    assert home.weekly_rate(pts, today) == pytest.approx(-0.5, abs=1e-6)
    assert home.weekly_rate(pts[:3], today) is None
    old = [(today - timedelta(days=40 + k), 80.0) for k in range(10)]
    assert home.weekly_rate(old, today) is None  # outside the window


def test_goal_line_clamped():
    s, g = (D0, 90.0), (D0 + timedelta(days=100), 80.0)
    assert home.goal_line_value(s, g, D0 + timedelta(days=50)) == pytest.approx(85.0)
    assert home.goal_line_value(s, g, D0 - timedelta(days=5)) == 90.0
    assert home.goal_line_value(s, g, D0 + timedelta(days=500)) == 80.0
    assert home.goal_line_value(s, (D0, 80.0), D0) is None


def test_weight_block_against_goal_and_needed_rate():
    today = D0 + timedelta(days=28)
    pts = [(D0 + timedelta(days=k), 90.0 - k * 0.05) for k in range(0, 29)]
    prof = {"start_date": D0, "start_weight_kg": 90.0, "goal_date": D0 + timedelta(days=84), "goal_weight_kg": 84.0}
    b = home.weight_block(pts, prof, today)
    assert b["expected_today_kg"] == pytest.approx(88.0)
    assert b["trend_kg"] > pts[-1][1]  # the trend lags a steady loss
    assert b["vs_goal_line_kg"] == pytest.approx(b["trend_kg"] - 88.0, abs=0.01)
    assert b["needed_kg_per_week"] == pytest.approx((84.0 - b["trend_kg"]) / 8, abs=0.01)
    assert b["needed_rate_above_safe"] is False
    assert b["days_left"] == 56 and len(b["series"]) == 29
    steep = home.weight_block(pts, dict(prof, goal_weight_kg=70.0), today)
    assert steep["needed_rate_above_safe"] is True


def test_weight_block_without_profile_or_data():
    b = home.weight_block([], {}, D0)
    assert b["trend_kg"] is None and b["goal"] is None and b["series"] == [] and b["latest"] is None


def test_week_start_is_sunday():
    assert home.week_start(D0) == D0
    assert home.week_start(D0 + timedelta(days=6)) == D0          # Saturday
    assert home.week_start(D0 + timedelta(days=7)) == D0 + timedelta(days=7)


def test_sessions_streak_counts_completed_weeks_only():
    today = D0 + timedelta(days=21 + 2)  # Tuesday of the 4th week
    dates = []
    for w in range(3):                    # three full weeks with 3 sessions
        dates += [D0 + timedelta(days=7 * w + k) for k in (0, 2, 4)]
    dates += [D0 - timedelta(days=5)]     # the week before: only 1 session
    dates += [today]                      # current week: 1 so far
    b = home.sessions_block(dates, today, target=3, weeks=6)
    assert b["streak_weeks"] == 3 and b["this_week"] == 1
    assert b["weeks"][-1]["current"] is True and b["weeks"][-1]["met"] is False
    assert len(b["weeks"]) == 6


def test_lift_block_best_per_session_and_bodyweight_reps():
    rows = [
        {"exercise": "barbell_bench_press", "date": D0, "weight_kg": 60.0, "reps": 8, "est_1rm_kg": 76.0},
        {"exercise": "barbell_bench_press", "date": D0, "weight_kg": 65.0, "reps": 5, "est_1rm_kg": 75.8},
        {"exercise": "bench_press", "date": D0 + timedelta(days=4), "weight_kg": 67.5, "reps": 5, "est_1rm_kg": 78.8},
        {"exercise": "pull_up", "date": D0, "weight_kg": None, "reps": 9, "est_1rm_kg": None},
        {"exercise": "wide_grip_pull_up", "date": D0, "weight_kg": None, "reps": 11, "est_1rm_kg": None},
        {"exercise": "lateral_raise", "date": D0, "weight_kg": 10.0, "reps": 12, "est_1rm_kg": None},
    ]
    out = {l["key"]: l for l in home.lift_block(rows)}
    assert set(out) == {"bench", "pullup"}
    b = out["bench"]
    assert b["metric"] == "e1rm_kg" and [s["e1rm_kg"] for s in b["sessions"]] == [76.0, 78.8]
    assert b["sessions"][0]["top_kg"] == 60.0 and b["latest"] == 78.8 and b["first"] == 76.0
    p = out["pullup"]
    assert p["metric"] == "max_reps" and p["latest"] == 11


@pytest.fixture()
def client(monkeypatch):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    schema = f"home_test_{uuid.uuid4().hex[:8]}"
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.setenv("WEEKLY_SESSION_TARGET", "2")
    from src.base_schema import bootstrap_base_schema, ensure_onboarding_schema
    from src.nutrition import db

    today = date.today()
    with db.cursor() as cur:
        bootstrap_base_schema(cur)
        ensure_onboarding_schema(cur)
        cur.execute("INSERT INTO user_profile (id, start_date, start_weight_kg, goal_date, goal_weight_kg) "
                    "VALUES (1, %s, 100, %s, 90)", (today - timedelta(days=30), today + timedelta(days=70)))
        for k in range(0, 30, 3):
            cur.execute("INSERT INTO daily_metrics (date, weight_kg) VALUES (%s, %s)",
                        (today - timedelta(days=k), 97.0 + k * 0.1))
        cur.execute("INSERT INTO body_measurements (date, waist_navel_cm) VALUES (%s, 95.0)", (today - timedelta(days=20),))
        cur.execute("INSERT INTO daily_checkin (date, waist_cm) VALUES (%s, 93.5)", (today - timedelta(days=2),))
        cur.execute("INSERT INTO activities (activity_id, date, activity_type) VALUES "
                    "(1, %s, 'strength_training'), (2, %s, 'walking'), (3, %s, 'running')",
                    (today - timedelta(days=8), today - timedelta(days=8), today))
        cur.execute("INSERT INTO strength_sets_exact (activity_id, set_order, exercise_name, category, reps, weight_kg) "
                    "VALUES (1, 0, 'barbell_back_squat', 'SQUAT', 5, 80), (1, 1, 'barbell_back_squat', 'SQUAT', 3, 85)")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(home.router)
    yield TestClient(app)
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


def test_progress_route(client):
    r = client.get("/api/v1/home/progress")
    assert r.status_code == 200, r.text
    j = r.json()
    w = j["weight"]
    assert w["latest"]["weight_kg"] == 97.0 and len(w["series"]) == 10
    assert w["goal"]["goal_kg"] == 90.0 and w["rate_kg_per_week"] < 0
    assert j["waist"]["latest_cm"] == 93.5 and j["waist"]["change_cm"] == -1.5
    lifts = {l["key"]: l for l in j["lifts"]}
    assert lifts["squat"]["latest"] == pytest.approx(round(85 * (1 + 3 / 30), 1))  # 85x3 beats 80x5
    assert lifts["squat"]["sessions"][-1]["top_kg"] == 85.0
    s = j["sessions"]
    assert s["target_per_week"] == 2 and s["this_week"] >= 1
    assert sum(wk["sessions"] for wk in s["weeks"]) == 2  # walking is not a session


def test_progress_route_uses_the_owners_logged_sets(client):
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("CREATE VIEW strength_sets_truth AS SELECT * FROM strength_sets_effective WHERE weight_kg < 85")
    lifts = {l["key"]: l for l in client.get("/api/v1/home/progress").json()["lifts"]}
    assert lifts["squat"]["sessions"][-1]["top_kg"] == 80.0  # the 85 kg set exists only in the watch's view


def test_day_route_sleep_and_targets(client, monkeypatch):
    from src.nutrition import db

    day = date(2030, 3, 4)
    with db.cursor() as cur:
        cur.execute("SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
                    "AND table_name = 'daily_metrics' AND column_name = 'sleep_start_local'")
        assert cur.fetchone()
        cur.execute("INSERT INTO daily_metrics (date, sleep_seconds, sleep_score, sleep_score_qualifier, "
                    "sleep_start_local, sleep_end_local, deep_sleep_sec, rem_sleep_sec, light_sleep_sec) "
                    "VALUES (%s, 25920, 78, 'FAIR', '2030-03-03 23:10:00', '2030-03-04 06:20:00', 5400, 4500, 14400)",
                    (day,))
        cur.execute("INSERT INTO daily_metrics (date, sleep_seconds) VALUES (%s, NULL)", (day + timedelta(days=1),))
        cur.execute("INSERT INTO daily_checkin (date, sleep_hours, sleep_quality) VALUES (%s, 7.0, 4)", (day,))
        cur.execute("INSERT INTO daily_checkin (date, waist_cm) VALUES (%s, 90)", (day + timedelta(days=1),))
        cur.execute("UPDATE user_profile SET kcal_target = 2200, protein_target_g = 170 WHERE id = 1")
    j = client.get(f"/api/v1/home/day?date={day}").json()
    assert j["date"] == "2030-03-04"
    w = j["sleep"]["watch"]
    assert w["measured"] is True
    assert w["hours"] == 7.2 and w["score"] == 78 and w["qualifier"] == "FAIR"
    assert w["start"] == "2030-03-03T23:10" and w["end"] == "2030-03-04T06:20"
    assert w["deep_pct"] == 20.8 and w["rem_pct"] == 17.4 and w["light_pct"] == 55.6
    assert j["sleep"]["checkin"] == {"hours": 7.0, "quality": 4}
    assert j["targets"] == {"kcal_target": 2200.0, "protein_target_g": 170.0}
    # absent: no sleep seconds, check-in without sleep fields, and a day without rows
    nxt = client.get(f"/api/v1/home/day?date={day + timedelta(days=1)}").json()
    assert nxt["sleep"] == {"watch": None, "checkin": None}
    assert client.get("/api/v1/home/day?date=2030-04-01").json()["sleep"] == {"watch": None, "checkin": None}
    # default date is today_local()
    monkeypatch.setattr(home, "today_local", lambda: day)
    assert client.get("/api/v1/home/day").json()["sleep"]["watch"]["hours"] == 7.2


def test_watch_sleep_without_stages_or_score_is_not_measured():
    # Garmin's fill-in night from the sleep settings: hours and a round window, nothing recorded
    w = home.watch_sleep({"sleep_seconds": 28860, "sleep_score": None, "deep_sleep_sec": None,
                          "light_sleep_sec": None, "rem_sleep_sec": None,
                          "sleep_start_local": "2030-03-03 23:59:00", "sleep_end_local": "2030-03-04 08:00:00"})
    assert w["measured"] is False and w["hours"] == 8.02
    assert home.watch_sleep({"sleep_seconds": 25000, "sleep_score": None, "deep_sleep_sec": 3000})["measured"] is True
    assert home.watch_sleep({"sleep_seconds": 0}) is None


def test_day_route_targets_null_without_profile(client):
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("DELETE FROM user_profile")
    j = client.get("/api/v1/home/day?date=2030-03-04").json()
    assert j["targets"] == {"kcal_target": None, "protein_target_g": None}


def test_burn_block_rules():
    today, yday = date(2030, 5, 10), date(2030, 5, 9)
    worn = {"kcal_total": 2300, "kcal_resting": 1750, "kcal_active": 550, "total_steps": 8000, "sleep_seconds": 25000}
    b = home.burn_block(worn, yday, today)
    assert b["complete"] is True and b["total"] == 2300 and b["resting"] == 1750 and b["active"] == 550
    assert home.balance_kcal(2000, b) == -300 and home.balance_kcal(2600, b) == 300
    assert home.balance_kcal(None, b) is None
    # today is still running
    t = home.burn_block(worn, today, today)
    assert t["complete"] is False and t["reason"] == "today" and home.balance_kcal(2000, t) is None
    # watch not worn: very low steps (daytime) or no night and no steps
    off = dict(worn, total_steps=300)
    assert home.burn_block(off, yday, today)["reason"] == "not_worn"
    assert home.burn_block({"kcal_total": 1700, "total_steps": None}, yday, today)["complete"] is False
    assert home.burn_block(None, yday, today)["complete"] is False


def test_day_route_burn_and_balance(client, monkeypatch):
    from src.nutrition import db

    day = date(2030, 6, 4)
    with db.cursor() as cur:
        cur.execute("INSERT INTO daily_metrics (date, total_steps, sleep_seconds, kcal_total, kcal_resting, kcal_active) "
                    "VALUES (%s, 9000, 25000, 2400, 1800, 600)", (day,))
        cur.execute("INSERT INTO meals (eaten_at, status) VALUES (%s, 'estimated') RETURNING id", (f"{day} 12:00:00",))
        mid = cur.fetchone()["id"]
        cur.execute("INSERT INTO meal_items (meal_id, name, kcal, protein_g) VALUES (%s, 'x', 2000, 120)", (mid,))
    monkeypatch.setattr(home, "today_local", lambda: day + timedelta(days=1))
    j = client.get(f"/api/v1/home/day?date={day}").json()
    assert j["burn"]["total"] == 2400 and j["burn"]["complete"] is True
    assert j["intake"] == {"kcal": 2000.0, "protein_g": 120.0}
    assert j["balance_kcal"] == -400
    monkeypatch.setattr(home, "today_local", lambda: day)
    j = client.get(f"/api/v1/home/day?date={day}").json()
    assert j["burn"]["complete"] is False and j["balance_kcal"] is None
