"""Workouts run from the site: templates from the test sessions, per-unit set normalisation, the best attempt
going to fitness_tests, matching to the Garmin activity, the owner's sets winning in strength_sets_truth (and in the
debrief), and the calendar showing the workout planned in a training entry. Temp schema, synthetic data only."""
import uuid
from datetime import date, datetime

import pytest

from src.coach import workouts as wk

D = date(2030, 5, 6)  # a Monday


def test_templates_follow_the_session_order_and_put_extras_after_their_test():
    t = wk.templates()
    assert list(t)[:4] == ["back", "legs", "chest", "arms"]
    keys = [i["key"] for i in t["chest"]["items"]]
    assert keys.index("dips_max_reps") == keys.index("weighted_dips_5rm") + 1
    assert all(i["label"] for s in t.values() for i in s["items"])
    assert next(i for i in t["back"]["items"] if i["key"] == "pullups_max")["exercise"] == "pull_up"


def test_templates_carry_a_demo_video_per_test():
    t = wk.templates()
    items = [i for s in t.values() if s["kind"] == "test" for i in s["items"] if i["parent"] is None]
    assert items and all(i["video"] and i["video"]["url"].startswith("https://www.youtube.com/watch?v=") for i in items)
    dips = next(i for i in t["chest"]["items"] if i["key"] == "dips_max_reps")
    assert dips["video"]["url"] == next(i for i in t["chest"]["items"] if i["key"] == "weighted_dips_5rm")["video"]["url"]


def test_ski_routines_are_templates_not_tests():
    t = wk.templates()
    keys = ("ski_a", "ski_b", "ski_c", "ski_d", "ski_e")
    ski = [t[k] for k in keys]
    assert tuple(list(t)[-5:]) == keys
    for s in ski:
        tm = s["timer"]
        assert s["kind"] == "ski" and tm["moves"] == len(s["items"])
        assert 7 * 60 <= tm["total_s"] + 60 <= 10 * 60  # with the one-minute warm-up: 7-10 minutes
        assert all(i["test_key"] is None and not i["optional"] and i["video"]["url"] for i in s["items"])
        assert "HIIT" in s["watch"] and f"{tm['rounds']} סבבים" in s["watch"]
    assert t["pilates"]["kind"] == "class" and [i["key"] for i in t["pilates"]["items"]] == ["pilates_class"]
    assert all(s["kind"] == "test" for k, s in t.items() if not k.startswith("ski_") and k not in ("pilates", "swim_easy"))


@pytest.mark.parametrize("title, want", [
    ("ריצה", ["running"]), ("ריצה קלה", ["running"]), ("לריצה", ["running"]), ("Run", ["running"]),
    ("אימון גב", ["back"]), ("שחייה", ["swim_easy", "swimming"]), ("לשחות בבריכה", ["swim_easy", "swimming"]),
    ("אימון חזה וידיים", ["chest", "arms"]), ("Leg day", ["legs"]), ("גמישות", ["mobility"]),
    ("מכון", ["back", "legs", "chest", "arms"]), ("Gym", ["back", "legs", "chest", "arms"]),
    ("סקי בוקר", ["ski_a", "ski_b", "ski_c", "ski_d", "ski_e"]), ("אימון סקי", ["ski_a", "ski_b", "ski_c", "ski_d", "ski_e"]),
    ("OFFPISTE -  רעננה חנות סקי", []), ("פילאטיס", ["pilates"]), ("פילאטיס מכשירים", ["pilates"]),
    ("ארוחת ערב", []), ("מחזה בתיאטרון", []), ("back home", []), ("הגבה למייל", []), ("", []), (None, []),
])
def test_sessions_for_title(title, want):
    assert wk.sessions_for_title(title) == want


def test_normalize_set_per_unit():
    kg = {"unit": "kg"}
    assert wk.normalize_set(kg, 60.0, 5, None) == {"weight_kg": 60.0, "reps": 5, "value": 60.0}
    assert wk.normalize_set(kg, None, 5, 62.5)["weight_kg"] == 62.5
    reps = {"unit": "reps"}
    assert wk.normalize_set(reps, None, None, 11) == {"weight_kg": None, "reps": 11, "value": 11.0}
    sec = {"unit": "s"}
    assert wk.normalize_set(sec, 5.0, 3, 75) == {"weight_kg": None, "reps": None, "value": 75}


def test_best_attempt_rules():
    kg = {"unit": "kg"}
    sets = [{"done": True, "weight_kg": 80, "reps": 5}, {"done": True, "weight_kg": 85, "reps": 3},
            {"done": False, "weight_kg": 100, "reps": 5}]
    assert wk.best_attempt(kg, sets)["weight_kg"] == 85  # 85x3 (93.5) beats 80x5 (93.3); undone ignored
    assert wk.best_attempt({"unit": "s", "better": "lower"},
                           [{"done": True, "value": 1500}, {"done": True, "value": 1450}])["value"] == 1450
    assert wk.best_attempt({"unit": "reps"}, [{"done": True, "value": 9}, {"done": True, "value": 12}])["value"] == 12
    assert wk.best_attempt(kg, [{"done": False, "weight_kg": 50, "reps": 5}]) is None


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
    schema = f"wk_test_{uuid.uuid4().hex[:8]}"
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.setenv("SCHEDULE_TZ", "Asia/Jerusalem")
    monkeypatch.setenv("CALENDAR_JSON", "/nonexistent/upcoming.json")
    monkeypatch.setenv("STUDY_FEED_DIR", "/nonexistent-feed")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.base_schema import bootstrap_base_schema, ensure_onboarding_schema
    from src.coach.debrief_schema import ensure_debrief_schema
    from src.coach.workout_schema import ensure_truth_view, ensure_workout_schema
    from src.nutrition import db
    from src.routes import schedule as sched
    from src.routes import workouts as wroutes
    from src.schedule.schema import ensure_schedule_schema

    with db.cursor() as cur:
        bootstrap_base_schema(cur)
        ensure_onboarding_schema(cur)
        ensure_debrief_schema(cur)
        ensure_schedule_schema(cur)
        ensure_workout_schema(cur)
        ensure_workout_schema(cur)  # idempotent
        assert ensure_truth_view(cur)
    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(wroutes.router)
    app.include_router(sched.router)
    app.include_router(sched.feed_router)
    yield TestClient(app)
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


def _put(client, wid, item, idx, **body):
    r = client.put(f"/api/v1/workouts/{wid}/items/{item}/sets/{idx}", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _tests(client_db_cursor_sql, *params):
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute(client_db_cursor_sql, params)
        return list(cur.fetchall())


def test_plan_tick_and_best_result(client):
    ev = client.post("/api/v1/schedule/events", json={"title": "אימון", "kind": "training",
                                                      "start": "2030-05-06T18:00", "end": "2030-05-06T19:00"}).json()
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "back",
                                              "schedule_event_id": ev["id"]}).json()
    assert w["label"] and w["status"] == "planned" and w["progress"]["done"] == 0
    again = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "back"}).json()
    assert again["id"] == w["id"] and again["schedule_event_id"] == ev["id"]

    j = _put(client, w["id"], "pullups_max", 1, value=10, done=True)
    assert j["progress"]["done"] == 1
    _put(client, w["id"], "weighted_pullup_5rm", 1, weight_kg=10, reps=5, done=True)
    _put(client, w["id"], "weighted_pullup_5rm", 2, weight_kg=15, reps=5, done=True)
    rows = _tests("SELECT test_key, value, reps, unit, date FROM fitness_tests WHERE workout_id = %s ORDER BY test_key",
                  w["id"])
    assert [(r["test_key"], r["value"], r["reps"]) for r in rows] == [("pullups_max", 10.0, None),
                                                                    ("weighted_pullup_5rm", 15.0, 5)]
    _put(client, w["id"], "weighted_pullup_5rm", 2, done=False)  # untick: best falls back to 10 kg
    rows = _tests("SELECT value FROM fitness_tests WHERE workout_id = %s AND test_key = 'weighted_pullup_5rm'", w["id"])
    assert [r["value"] for r in rows] == [10.0]
    _put(client, w["id"], "weighted_pullup_5rm", 2, reps=6)  # a partial change keeps the weight
    s2 = next(s for s in client.get(f"/api/v1/workouts/{w['id']}").json()["sets"]
              if s["item_key"] == "weighted_pullup_5rm" and s["set_index"] == 2)
    assert s2["weight_kg"] == 15 and s2["reps"] == 6 and s2["done"] is False

    # the calendar shows the workout in the training entry
    day = client.get("/api/v1/schedule/day?date=2030-05-06").json()
    entry = next(e for e in day["events"] if e["source"] == "mine")
    assert entry["workout"]["id"] == w["id"] and day["workouts"][0]["session_key"] == "back"

    # moving the workout moves its results; finishing stamps it
    j = client.patch(f"/api/v1/workouts/{w['id']}", json={"date": "2030-05-07", "status": "done"}).json()
    assert j["status"] == "done" and j["completed_at"]
    assert {r["date"] for r in _tests("SELECT date FROM fitness_tests WHERE workout_id = %s", w["id"])} == \
        {date(2030, 5, 7)}
    assert client.delete(f"/api/v1/workouts/{w['id']}").status_code == 200
    assert _tests("SELECT 1 FROM fitness_tests WHERE workout_id = %s", w["id"]) == []


def test_validation(client):
    assert client.post("/api/v1/workouts", json={"date": "2030-05-06", "session_key": "nope"}).status_code == 422
    assert client.post("/api/v1/workouts", json={"date": "2030-05-06", "session_key": "back",
                                                 "schedule_event_id": 999}).status_code == 422
    w = client.post("/api/v1/workouts", json={"date": "2030-05-06", "session_key": "legs"}).json()
    assert client.put(f"/api/v1/workouts/{w['id']}/items/pullups_max/sets/1", json={"value": 3}).status_code == 404
    assert client.put(f"/api/v1/workouts/{w['id']}/items/squat_5rm/sets/0", json={"value": 3}).status_code == 422
    assert client.patch(f"/api/v1/workouts/{w['id']}", json={"status": "maybe"}).status_code == 422
    assert client.get("/api/v1/workouts/9999").status_code == 404
    t = client.get("/api/v1/workouts/templates").json()["sessions"]
    assert [s["key"] for s in t][:4] == ["back", "legs", "chest", "arms"]


def test_owner_sets_win_over_garmin_and_feed_the_debrief(client):
    from src.coach import debriefs
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec, "
                    "average_hr) VALUES (11, %s, %s, 'strength_training', 3000, 120), "
                    "(12, %s, %s, 'strength_training', 2400, 110)",
                    (D, datetime(2030, 5, 6, 18, 5), date(2030, 4, 29), datetime(2030, 4, 29, 18, 0)))
        # the watch's (wrong) recording of both sessions
        for aid in (11, 12):
            cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, reps, weight_kg, "
                        "category_name, exercise_name, hr_avg) VALUES (%s, 0, 'active', %s, 6, NULL, 'PULL_UP', "
                        "'pull_up', 130)", (aid, datetime(2030, 5, 6, 15, 10)))
    ev = client.post("/api/v1/schedule/events", json={"title": "גב", "kind": "training",
                                                      "start": "2030-05-06T18:00", "end": "2030-05-06T19:00"}).json()
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "back",
                                              "schedule_event_id": ev["id"]}).json()
    _put(client, w["id"], "pullups_max", 1, value=10, done=True)
    _put(client, w["id"], "row_8rm", 1, weight_kg=50, reps=8, done=True)
    _put(client, w["id"], "dead_hang_max", 1, value=60, done=True)  # seconds: not a strength set

    with db.cursor() as cur:
        res = debriefs.scan(cur, days=100000)
        assert res["linked"] == 1
        cur.execute("SELECT activity_id, status FROM workouts WHERE id = %s", (w["id"],))
        r = cur.fetchone()
        assert r["activity_id"] == 11 and r["status"] == "done"
        cur.execute("SELECT exercise, reps, weight_kg, source FROM strength_sets_truth WHERE activity_id = 11 "
                    "ORDER BY set_index")
        rows = cur.fetchall()
        assert [(x["exercise"], x["reps"], x["weight_kg"], x["source"]) for x in rows] == \
            [("pull_up", 10, None, "manual"), ("t_bar_row", 8, 50.0, "manual")]
        cur.execute("SELECT source, reps FROM strength_sets_truth WHERE activity_id = 12")
        assert [(x["source"], x["reps"]) for x in cur.fetchall()] == [("fit", 6)]  # untouched session
        cur.execute("SELECT breakdown, exact_sets_pending FROM workout_debriefs WHERE activity_id = 11")
        d = cur.fetchone()
        assert d["breakdown"]["source"] == "manual" and d["exact_sets_pending"] is False
        ex = {e["exercise"]: e for e in d["breakdown"]["exercises"]}
        assert ex["pull_up"]["total_reps"] == 10 and ex["pull_up"]["vs_previous"]["reps_delta"] == 4

    # a later correction rebuilds the breakdown right away
    _put(client, w["id"], "pullups_max", 1, value=12)
    with db.cursor() as cur:
        cur.execute("SELECT breakdown FROM workout_debriefs WHERE activity_id = 11")
        ex = {e["exercise"]: e for e in cur.fetchone()["breakdown"]["exercises"]}
        assert ex["pull_up"]["total_reps"] == 12


def test_extra_exercise_counts_as_logged_and_is_not_a_test(client):
    from src.coach import debriefs
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec) "
                    "VALUES (21, %s, %s, 'strength_training', 3000)", (D, datetime(2030, 5, 6, 9, 0)))
        # the watch thinks it was push-ups
        cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, reps, category_name, "
                    "exercise_name) VALUES (21, 0, 'active', %s, 9, 'PUSH_UP', 'push_up')", (datetime(2030, 5, 6, 9, 5),))
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "arms"}).json()
    _put(client, w["id"], "x:pull_up", 1, reps=9, done=True)                 # it was pull-ups
    _put(client, w["id"], "x:dumbbell_hammer_curl", 1, weight_kg=24, reps=10, done=True)
    assert client.put(f"/api/v1/workouts/{w['id']}/items/x:Bad Key/sets/1", json={"reps": 1}).status_code == 404
    with db.cursor() as cur:
        debriefs.scan(cur, days=100000)
        cur.execute("SELECT exercise, reps, weight_kg FROM strength_sets_truth WHERE activity_id = 21 ORDER BY set_index")
        assert [(r["exercise"], r["reps"], r["weight_kg"]) for r in cur.fetchall()] == \
            [("pull_up", 9, None), ("dumbbell_hammer_curl", 10, 24.0)]
        cur.execute("SELECT COUNT(*) AS n FROM fitness_tests WHERE workout_id = %s", (w["id"],))
        assert cur.fetchone()["n"] == 0


def test_workout_routes_do_not_shadow_the_workouts_progress_endpoint():
    """/api/v1/workouts/{id} must only match numbers: /api/v1/workouts/progress belongs to the Training page."""
    from starlette.routing import Match

    from src.api import app

    scope = {"type": "http", "path": "/api/v1/workouts/progress", "method": "GET", "root_path": "",
             "query_string": b"", "headers": []}
    full = [r for r in app.routes if getattr(r, "matches", None) and r.matches(scope)[0] == Match.FULL]
    assert full and full[0].endpoint.__name__ == "workouts_progress"


def test_ski_routine_links_to_the_watch_hiit_and_counts_no_test(client):
    from src.coach import workouts as wkm
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec, "
                    "average_hr) VALUES (31, %s, %s, 'hiit', 540, 128), (32, %s, %s, 'strength_training', 3000, 110)",
                    (D, datetime(2030, 5, 6, 7, 5), D, datetime(2030, 5, 6, 18, 0)))
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "ski_b"}).json()
    assert w["progress"] == {"done": 0, "required": 4}
    _put(client, w["id"], "ski_b_skater", 1, value=24, done=True)
    with db.cursor() as cur:
        assert wkm.link_activities(cur) == 1
        cur.execute("SELECT activity_id, status FROM workouts WHERE id = %s", (w["id"],))
        r = cur.fetchone()
        assert r["activity_id"] == 31 and r["status"] == "done"
        cur.execute("SELECT COUNT(*) AS n FROM fitness_tests WHERE workout_id = %s", (w["id"],))
        assert cur.fetchone()["n"] == 0  # routine items are training, not tests
    got = client.get(f"/api/v1/workouts/{w['id']}").json()
    assert next(s for s in got["sets"] if s["item_key"] == "ski_b_skater")["reps"] == 24


def test_a_recorded_run_counts_as_done_but_strength_waits_for_logged_sets(client):
    from src.coach import workouts as wkm
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec, "
                    "average_hr) VALUES (41, %s, %s, 'running', 1800, 140), (42, %s, %s, 'strength_training', 3000, 110)",
                    (D, datetime(2030, 5, 6, 20, 40), D, datetime(2030, 5, 6, 12, 0)))
    run = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "running"}).json()
    back = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "back"}).json()
    with db.cursor() as cur:
        assert wkm.link_activities(cur) == 2
        cur.execute("SELECT id, activity_id, status, completed_at FROM workouts WHERE id = ANY(%s)", ([run["id"], back["id"]],))
        rows = {r["id"]: r for r in cur.fetchall()}
    assert rows[run["id"]]["activity_id"] == 41 and rows[run["id"]]["status"] == "done"
    assert rows[run["id"]]["completed_at"] is not None
    assert rows[back["id"]]["activity_id"] == 42 and rows[back["id"]]["status"] == "planned"  # no sets logged yet
    got = client.get(f"/api/v1/workouts/{run['id']}").json()
    assert got["status"] == "done" and got["progress"] == {"done": 0, "required": 1}  # the 5 km test itself was not run
    # an already linked run that is still planned (linked before this rule) is completed on the next pass too
    with db.cursor() as cur:
        cur.execute("UPDATE workouts SET status = 'planned', completed_at = NULL WHERE id = %s", (run["id"],))
        assert wkm.link_activities(cur) == 0
        cur.execute("SELECT status FROM workouts WHERE id = %s", (run["id"],))
        assert cur.fetchone()["status"] == "done"


def test_start_time_is_stored_and_gives_an_end(client):
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "back", "start_time": "18:00"}).json()
    assert w["start_time"] == "18:00" and w["end_time"] == "18:50"
    w = client.patch(f"/api/v1/workouts/{w['id']}", json={"start_time": "07:30:45", "calendar_uid": "g1"}).json()
    assert w["start_time"] == "07:30" and w["calendar_uid"] == "g1"
    w = client.patch(f"/api/v1/workouts/{w['id']}", json={"start_time": None, "calendar_uid": None}).json()
    assert w["start_time"] is None and w["end_time"] is None and w["calendar_uid"] is None
    assert client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "legs",
                                                 "start_time": "25:00"}).status_code == 422


def test_test_plans_use_recent_sets_and_body_weight(client):
    from datetime import timedelta

    from src.nutrition import db

    day = date.today() - timedelta(days=10)
    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec) "
                    "VALUES (31, %s, %s, 'strength_training', 3000)", (day, datetime.combine(day, datetime.min.time())))
        for i, (ex, reps, w) in enumerate([("overhead_barbell_press", 8, 35), ("pull_up", 10, None)]):
            cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, reps, weight_kg, "
                        "category_name, exercise_name) VALUES (31, %s, 'active', %s, %s, %s, 'X', %s)",
                        (i, datetime.combine(day, datetime.min.time()), reps, w, ex))
        cur.execute("INSERT INTO daily_metrics (date, weight_kg) VALUES (%s, 90)", (day,))
    r = client.get("/api/v1/workouts/test-plans")
    assert r.status_code == 200, r.text
    arms = r.json()["sessions"]["arms"]
    ohp = arms["items"]["ohp_5rm"]
    assert ohp["summary"].startswith("37.5 → 40 → 42.5")  # 35 x 8 with a rep in reserve -> 5RM about 40
    assert any(s["kind"] == "attempt" and "5 + 2.5 + 1.25" in s["text"] for s in ohp["steps"])
    assert "35 × 8" in ohp["basis"]
    assert arms["intro"] and arms["logging"]
    back = r.json()["sessions"]["back"]["items"]
    assert "10 חזרות" in back["pullups_max"]["expect"]
    # no weighted pull-ups yet: estimated from 10 body-weight reps at 90 kg
    assert back["weighted_pullup_5rm"]["summary"].startswith("+10 → +12.5 → +15")


def test_weight_of_a_max_reps_test_is_kept_with_the_result(client):
    from src.nutrition import db

    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "arms"}).json()
    _put(client, w["id"], "lateral_raise_max", 1, weight_kg=15, reps=18, note="2x7.5", done=True)
    with db.cursor() as cur:
        cur.execute("SELECT value, notes FROM fitness_tests WHERE workout_id = %s AND test_key = 'lateral_raise_max'",
                    (w["id"],))
        r = cur.fetchone()
    assert r["value"] == 18 and r["notes"] == '15 ק"ג; 2x7.5'


def test_watch_sets_fill_an_unlogged_strength_workout_under_the_plan_exercises(client):
    """Nothing logged on the site: the watch's sets go under the plan's exercises in the plan's order (the watch's
    names are ignored); an edit makes a set the owner's; a workout is filled once."""
    from src.coach import debriefs
    from src.nutrition import db

    watch = [(10, 20, "PULL_UP"), (5, 30, "SHOULDER_PRESS"), (5, 35, "SHOULDER_PRESS"), (5, 40, None),
             (4, 42.5, "SHOULDER_PRESS"), (5, 0, "CARDIO"), (8, 10, "LATERAL_RAISE"), (20, 12, "LATERAL_RAISE"),
             (8, 20, "CURL"), (8, 30, "CURL"), (10, 20, "TRICEPS_EXTENSION"), (10, 25, "TRICEPS_EXTENSION")]
    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec, "
                    "average_hr) VALUES (51, %s, %s, 'strength_training', 3000, 105)", (D, datetime(2030, 5, 6, 15, 0)))
        for i, (reps, w, cat) in enumerate(watch):
            cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, reps, weight_kg, "
                        "category_name) VALUES (51, %s, 'active', %s, %s, %s, %s)",
                        (i * 2, datetime(2030, 5, 6, 12, i), reps, w, cat))
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "arms"}).json()
    with db.cursor() as cur:
        res = debriefs.scan(cur, days=100000)
    assert res["linked"] == 1 and res["filled"] == 1
    got = client.get(f"/api/v1/workouts/{w['id']}").json()
    assert got["status"] == "done" and got["progress"] == {"done": 4, "required": 4}
    sets = {(s["item_key"], s["set_index"]): (s["weight_kg"], s["reps"], s["source"]) for s in got["sets"]}
    assert sets == {
        ("ohp_5rm", 1): (35.0, 5, "watch"), ("ohp_5rm", 2): (40.0, 5, "watch"), ("ohp_5rm", 3): (42.5, 4, "watch"),
        ("lateral_raise_max", 1): (12.0, 20, "watch"),
        ("hammer_curl_8rm", 1): (30.0, 8, "watch"),
        ("pressdown_10rm", 1): (20.0, 10, "watch"), ("pressdown_10rm", 2): (25.0, 10, "watch"),
    }
    with db.cursor() as cur:
        cur.execute("SELECT test_key, value, reps, notes FROM fitness_tests WHERE workout_id = %s ORDER BY test_key",
                    (w["id"],))
        assert {r["test_key"]: (r["value"], r["reps"]) for r in cur.fetchall()}["ohp_5rm"] == (42.5, 4)
        cur.execute("SELECT DISTINCT source FROM strength_sets_truth WHERE activity_id = 51")
        assert [r["source"] for r in cur.fetchall()] == ["manual"]
        cur.execute("SELECT breakdown FROM workout_debriefs WHERE activity_id = 51")
        assert cur.fetchone()["breakdown"]["source"] == "manual"

    # the owner corrects a set: it is theirs now, and the workout is not filled again
    got = _put(client, w["id"], "hammer_curl_8rm", 1, weight_kg=32.5)
    assert [s["source"] for s in got["sets"] if s["item_key"] == "hammer_curl_8rm"] == [None]
    client.delete(f"/api/v1/workouts/{w['id']}/items/pressdown_10rm/sets/2")
    with db.cursor() as cur:
        assert debriefs.scan(cur, days=100000)["filled"] == 0
    assert len(client.get(f"/api/v1/workouts/{w['id']}").json()["sets"]) == 6


def test_a_ski_routine_recorded_only_on_the_watch_counts_as_the_next_one_in_line(client):
    from datetime import timedelta

    from src.coach import workouts as wkm
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec) VALUES "
                    "(61, %s, %s, 'hiit', 540), (62, %s, %s, 'hiit', 600), (63, %s, %s, 'hiit', 300), "
                    "(64, %s, %s, 'hiit', 500)",
                    (D - timedelta(days=5), datetime(2030, 5, 1, 7, 0),   # before the routines existed: left alone
                     D - timedelta(days=1), datetime(2030, 5, 5, 7, 0),   # the day ski A was ticked on the site
                     D, datetime(2030, 5, 6, 7, 0), D, datetime(2030, 5, 6, 19, 0)))
    a = client.post("/api/v1/workouts", json={"date": (D - timedelta(days=1)).isoformat(), "session_key": "ski_a"}).json()
    _put(client, a["id"], "ski_a_wall_sit", 1, value=40, done=True)
    with db.cursor() as cur:
        assert wkm.link_activities(cur) == 2  # ski A gets its HIIT, and today's watch-only HIIT makes ski B
        cur.execute("SELECT date, session_key, status, activity_id FROM workouts ORDER BY date")
        rows = [(r["date"], r["session_key"], r["status"], r["activity_id"]) for r in cur.fetchall()]
    assert rows == [(D - timedelta(days=1), "ski_a", "done", 62), (D, "ski_b", "done", 63)]
    with db.cursor() as cur:
        assert wkm.link_activities(cur) == 0  # one routine a day: the evening HIIT is something else


# ---- weekly gym sessions (a private plan file, see coach.training) ----------------------------------------------

PLAN = {"week_start": "2030-05-05", "note": "synthetic", "sessions": [
    {"key": "train_a", "label": "אימון A", "minutes": 30, "equipment": "מוט", "warmup": "5 דק' כללי",
     "intro": ["סופרסט 1: סקוואט + מתח, 4 סבבים"],
     "items": [{"key": "squat_heavy", "label": "סקוואט", "unit": "kg", "how": "4×5, 90 שנ' מנוחה",
                "exercise": "barbell_back_squat"},
               {"key": "pullup_bw", "label": "מתח", "unit": "reps", "how": "4×8", "exercise": "pull_up"},
               {"key": "hang", "label": "תלייה", "unit": "s", "optional": True}]},
    {"key": "train_b", "label": "אימון B", "minutes": 30,
     "items": [{"key": "ohp", "label": "לחיצת כתפיים", "unit": "kg", "exercise": "overhead_barbell_press"}]},
]}


def test_no_plan_file_means_no_training_sessions():
    assert not [k for k, s in wk.templates().items() if s["kind"] == "training"]


def test_training_plan_sessions_sit_between_the_tests_and_the_routines(tmp_path, monkeypatch):
    from src.coach import training

    training.save_plan(PLAN)
    t = wk.templates()
    keys = list(t)
    assert keys[:4] == ["back", "legs", "chest", "arms"]
    assert keys.index("train_a") > keys.index("mobility") and keys.index("train_b") < keys.index("swim_easy")
    a = t["train_a"]
    assert a["kind"] == "training" and a["minutes"] == 30 and a["week_start"] == "2030-05-05"
    assert [i["key"] for i in a["items"]] == ["squat_heavy", "pullup_bw", "hang"]
    assert all(i["test_key"] is None and i["parent"] is None for i in a["items"])
    assert wk.session_minutes("train_a") == 30
    assert wk.sessions_for_title("מכון")[:2] == ["train_a", "train_b"]
    # a changed file is read again
    training.save_plan({**PLAN, "sessions": PLAN["sessions"][:1]})
    assert "train_b" not in wk.templates()


@pytest.mark.parametrize("bad", [
    {"sessions": [{"key": "back", "label": "x", "items": [{"key": "a1", "label": "x", "unit": "kg"}]}]},
    {"sessions": [{"key": "train_a", "label": "x", "items": [{"key": "a1", "label": "x", "unit": "lbs"}]}]},
    {"sessions": [{"key": "train_a", "label": "x", "items": []}]},
    {"sessions": [{"key": "train_a", "label": "", "items": [{"key": "a1", "label": "x", "unit": "kg"}]}]},
    {"sessions": [{"key": "train_a", "label": "x", "items": [{"key": "A 1", "label": "x", "unit": "kg"}]}]},
    {"sessions": [{"key": "train_a", "label": "x", "items": [{"key": "a1", "label": "x", "unit": "kg"},
                                                            {"key": "a1", "label": "y", "unit": "kg"}]}]},
    {"week_start": "13.12", "sessions": []},
    {"sessions": "train_a"},
])
def test_training_plan_validation(bad):
    from src.coach import training

    with pytest.raises(ValueError):
        training.validate(bad)


def test_broken_plan_file_is_ignored(tmp_path, monkeypatch):
    from src.coach import training

    training.plan_path().write_text("{not json", encoding="utf-8")
    assert training.training_templates() == {}


def test_training_session_from_the_api_logs_sets_but_no_tests(client):
    assert client.get("/api/v1/workouts/training-plan").json()["sessions"] == []
    assert client.put("/api/v1/workouts/training-plan", json={"sessions": [{"key": "x"}]}).status_code == 422
    r = client.put("/api/v1/workouts/training-plan", json=PLAN)
    assert r.status_code == 200 and [s["key"] for s in r.json()["sessions"]] == ["train_a", "train_b"]
    assert client.get("/api/v1/workouts/training-plan").json()["week_start"] == "2030-05-05"

    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "train_a",
                                              "start_time": "18:30"}).json()
    assert w["label"] == "אימון A" and w["end_time"] == "19:00" and w["progress"] == {"done": 0, "required": 2}
    _put(client, w["id"], "squat_heavy", 1, weight_kg=60, reps=5, done=True, note="נשארו 2")
    j = _put(client, w["id"], "pullup_bw", 1, reps=8, done=True)
    assert j["progress"]["done"] == 2
    assert _tests("SELECT 1 FROM fitness_tests WHERE workout_id = %s", w["id"]) == []
    plans = client.get("/api/v1/workouts/test-plans").json()["sessions"]
    assert plans["train_a"]["intro"] == ["סופרסט 1: סקוואט + מתח, 4 סבבים"] and plans["train_a"]["logging"]


def test_training_session_links_to_the_strength_activity_and_waits_for_logged_sets(client):
    from src.coach import training
    from src.nutrition import db

    training.save_plan(PLAN)
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "train_a"}).json()
    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, activity_type, start_time_local, duration_sec) "
                    "VALUES (%s, %s, 'strength_training', %s, 1700)", (777001, D, datetime(2030, 5, 6, 18, 30)))
        assert wk.link_activities(cur) >= 1
        cur.execute("SELECT activity_id, status FROM workouts WHERE id = %s", (w["id"],))
        row = cur.fetchone()
    assert row["activity_id"] == 777001 and row["status"] == "planned"


def test_training_session_in_the_calendar_feed_lists_its_exercises(client, monkeypatch):
    from src.coach import training

    training.save_plan(PLAN)
    today = wk.today()
    client.post("/api/v1/workouts", json={"date": today.isoformat(), "session_key": "train_a", "start_time": "18:30"})
    client.post("/api/v1/workouts", json={"date": today.isoformat(), "session_key": "train_b"})
    tok = "Tok_" + "z" * 30
    monkeypatch.setenv("WORKOUT_FEED_TOKEN", tok)
    monkeypatch.setenv("SITE_URL", "https://health.example.org")
    body = client.get(f"/cal/{tok}.ics").text
    flat = body.replace("\r\n ", "")
    assert "SUMMARY:אימון A" in flat
    # the steps (supersets, weights, rest) after the warm-up; a session without steps lists its exercises
    assert "DESCRIPTION:חימום: 5 דק' כללי\\n• סופרסט 1: סקוואט + מתח\\, 4 סבבים\\n\\n" \
           "https://health.example.org/#plan?w=train_a" in flat
    assert "DESCRIPTION:• לחיצת כתפיים\\n\\nhttps://health.example.org/#plan?w=train_b" in flat
    assert all(len(line.encode()) <= 75 for line in body.split("\r\n"))


def test_list_with_latest_keeps_sessions_done_before_the_window(client):
    for day, key, status in (("2030-03-01", "arms", "done"), ("2030-03-08", "arms", "done"),
                             ("2030-03-09", "legs", "skipped"), ("2030-05-06", "back", "planned")):
        w = client.post("/api/v1/workouts", json={"date": day, "session_key": key}).json()
        client.patch(f"/api/v1/workouts/{w['id']}", json={"status": status})
    url = "/api/v1/workouts?start=2030-05-01&end=2030-05-31"
    assert [x["session_key"] for x in client.get(url).json()["items"]] == ["back"]
    items = client.get(url + "&with_latest=1").json()["items"]
    assert [(x["date"], x["session_key"]) for x in items] == [("2030-03-08", "arms"), ("2030-05-06", "back")]
