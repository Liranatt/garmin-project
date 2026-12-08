"""'Start here' onboarding: schema, body-photo uploads by pose, measurement upsert, intake partial saves,
fitness-test log and status logic.  Isolated temporary Postgres schema (skipped without a DB); synthetic
Pillow images and synthetic numbers/text only."""
import io
import random
import uuid
from datetime import date, timedelta

import pytest
from PIL import Image


def make_img(seed: int, size=(64, 48)) -> bytes:
    rnd = random.Random(seed)
    img = Image.new("RGB", size)
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(size[0] * size[1])])
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    schema = f"onb_test_{uuid.uuid4().hex[:8]}"
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("PHOTOS_DIR", str(tmp_path / "photos"))
    monkeypatch.setenv("MEAL_TZ", "UTC")
    from src.base_schema import ensure_onboarding_schema
    from src.nutrition import db

    with db.cursor() as cur:
        ensure_onboarding_schema(cur)
        ensure_onboarding_schema(cur)  # idempotent
        cur.execute(f"CREATE TABLE {schema}.daily_metrics (date DATE PRIMARY KEY, weight_kg DOUBLE PRECISION)")
    yield schema
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


@pytest.fixture()
def client(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routes.onboarding import router

    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(router)
    return TestClient(app)


DAY = "2030-05-17"


def up(client, pose, seed, day=DAY):
    return client.post("/api/v1/body/photos", data={"pose": pose, "date": day},
                       files={"file": (f"{pose}.jpg", make_img(seed), "image/jpeg")})


def test_schema_tables_exist(env):
    from src.nutrition import db

    with db.cursor() as cur:
        for t in ("body_photo_sessions", "body_photos", "body_measurements", "coach_intake", "fitness_tests"):
            cur.execute("SELECT to_regclass(%s) AS r", (f"{env}.{t}",))
            assert cur.fetchone()["r"] is not None


def test_upload_by_pose_replace_duplicate_delete(client, tmp_path):
    r = up(client, "front", 1)
    assert r.status_code == 200, r.text
    first = r.json()["photos"][0]
    sid = r.json()["session_id"]
    assert up(client, "back", 2).json()["session_id"] == sid  # same-day session reused
    root = tmp_path / "photos" / "body" / DAY
    assert len(list(root.glob("front-*"))) >= 2  # original + analysis rendition

    # same bytes into same slot: no-op marked duplicate; into another slot: skipped
    assert up(client, "front", 1).json()["photos"][0]["duplicate"] is True
    r = client.post("/api/v1/body/photos", data={"pose": "left", "date": DAY},
                    files={"file": ("x.jpg", make_img(1), "image/jpeg")})
    assert r.status_code == 422

    # replacing the slot swaps the row and removes the old files
    new = up(client, "front", 3).json()["photos"][0]
    assert new["replaced"] is True and new["id"] != first["id"]
    assert client.get(f"/api/v1/body/photo/{first['id']}").status_code == 404
    assert client.get(f"/api/v1/body/photo/{new['id']}?size=thumb").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/v1/body/photo/{new['id']}?size=full").status_code == 200

    s = client.get("/api/v1/body/sessions").json()["sessions"]
    assert len(s) == 1 and [p["pose"] for p in s[0]["photos"]] == ["front", "back"]
    assert s[0]["required_count"] == 2

    assert client.delete(f"/api/v1/body/photo/{new['id']}").status_code == 200
    assert client.delete(f"/api/v1/body/photo/{new['id']}").status_code == 404
    assert not list(root.glob("front-*"))


def test_upload_multi_pairs_and_validation(client):
    files = [("file", (f"{p}.jpg", make_img(10 + i), "image/jpeg")) for i, p in enumerate(["front", "back"])]
    r = client.post("/api/v1/body/photos", data={"pose": ["front", "back"], "date": DAY}, files=files)
    assert r.status_code == 200 and len(r.json()["photos"]) == 2
    assert up(client, "sideways", 5).status_code == 400
    assert client.post("/api/v1/body/photos", data={"pose": "front"}).status_code == 400
    bad = client.post("/api/v1/body/photos", data={"pose": "left", "date": DAY},
                      files={"file": ("n.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 422
    assert up(client, "left", 6, day="nope").status_code == 400
    # deleting the last photo removes the now-empty session
    for p in client.get("/api/v1/body/sessions").json()["sessions"][0]["photos"]:
        client.delete(f"/api/v1/body/photo/{p['id']}")
    assert client.get("/api/v1/body/sessions").json()["sessions"] == []


def test_measurement_upsert_partial(client):
    r = client.post("/api/v1/body/measurements", json={"date": DAY, "waist_navel_cm": 90.5, "neck_cm": 38})
    assert r.status_code == 200 and r.json()["waist_navel_cm"] == 90.5
    r = client.post("/api/v1/body/measurements", json={"date": DAY, "chest_cm": 101.2, "neck_cm": None})
    j = r.json()
    assert j["waist_navel_cm"] == 90.5 and j["chest_cm"] == 101.2 and j["neck_cm"] is None
    client.post("/api/v1/body/measurements", json={"date": "2030-05-24", "waist_navel_cm": 89})
    g = client.get("/api/v1/body/measurements").json()
    assert [m["date"] for m in g["items"]] == ["2030-05-24", DAY] and g["latest"]["date"] == "2030-05-24"
    assert client.post("/api/v1/body/measurements", json={"waist_navel_cm": -3}).status_code == 422


def test_intake_partial_save_and_percent(client):
    g = client.get("/api/v1/coach/intake").json()
    assert g["answers"] == {} and g["percent"] == 0 and g["total"] == len(g["keys"]) == 32
    r = client.put("/api/v1/coach/intake", json={"answers": {"goal_look": "  synthetic answer  ", "best_time": "x"}})
    j = r.json()
    assert j["answers"]["goal_look"] == "synthetic answer" and j["answered"] == 2
    j = client.put("/api/v1/coach/intake", json={"answers": {"swim_goal": "y"}}).json()
    assert j["answered"] == 3 and "best_time" in j["answers"]  # merged, not replaced
    j = client.put("/api/v1/coach/intake", json={"answers": {"best_time": "  ", "goal_look": None}}).json()
    assert j["answered"] == 1  # blank clears
    assert client.put("/api/v1/coach/intake", json={"answers": {"nope": "x"}}).status_code == 400
    assert client.put("/api/v1/coach/intake", json={"answers": {"goal_look": "x" * 5001}}).status_code == 413
    assert client.get("/api/v1/coach/intake").json()["answered"] == 1


def test_fitness_tests_log_epley_and_summary(client):
    r = client.post("/api/v1/fitness-tests", json={"date": DAY, "test_key": "squat_5rm", "value": 100, "reps": 5})
    j = r.json()
    assert j["unit"] == "kg" and j["est_1rm"] == 116.7  # 100 * (1 + 5/30)
    client.post("/api/v1/fitness-tests", json={"date": DAY, "test_key": "run_5k_avg_hr", "value": 150})  # extra
    client.post("/api/v1/fitness-tests", json={"date": DAY, "test_key": "pullups_max", "value": 8})
    assert client.post("/api/v1/fitness-tests", json={"test_key": "bogus", "value": 1}).status_code == 400
    from src.routes.onboarding import PLANNED_KEYS, TEST_CATALOGUE, TEST_SESSIONS

    g = client.get("/api/v1/fitness-tests").json()
    assert g["recorded"] == 2 and g["planned"] == len(PLANNED_KEYS) and "squat_5rm" not in g["remaining"]
    assert len(g["items"]) == 3 and len(g["catalogue"]) == len(TEST_CATALOGUE)
    assert [s["key"] for s in g["sessions"]][:4] == ["back", "legs", "chest", "arms"] and g["protocol"]
    # every test belongs to a session, and each of the four first sessions has tests
    keys = {s["key"] for s in TEST_SESSIONS}
    assert all(c["group"] in keys for c in TEST_CATALOGUE)
    assert all(any(c["group"] == k for c in TEST_CATALOGUE) for k in ("back", "legs", "chest", "arms"))
    assert len(client.get("/api/v1/fitness-tests?test_key=pullups_max").json()["items"]) == 1
    assert client.delete(f"/api/v1/fitness-tests/{j['id']}").status_code == 200
    assert client.delete(f"/api/v1/fitness-tests/{j['id']}").status_code == 404
    assert client.get("/api/v1/fitness-tests").json()["recorded"] == 1


def test_epley_helper():
    from src.routes.onboarding import epley_1rm

    assert epley_1rm(100, 1, "kg") == 100.0
    assert epley_1rm(60, 10, "kg") == 80.0
    assert epley_1rm(60, None, "kg") is None and epley_1rm(60, 20, "kg") is None
    assert epley_1rm(60, 5, "s") is None


def test_onboarding_status_logic(client, env):
    from src.nutrition import db
    from src.routes.onboarding import today_local

    s = client.get("/api/v1/onboarding/status").json()
    assert s["photos"] == {"done": False, "count": 0, "required": 6, "session_date": None, "today_count": 0,
                           "next_date": None, "every_days": 7}
    assert s["measurements"]["done"] is False and s["weight"]["done"] is False
    from src.routes.onboarding import PLANNED_KEYS

    assert s["intake"]["percent"] == 0 and s["tests"]["planned"] == len(PLANNED_KEYS) and s["all_done"] is False
    assert s["banner_pending"] == ["photos", "measurements", "weight", "intake"]

    today = today_local()
    for i, pose in enumerate(["front", "back", "left", "right", "front_left_45"]):
        up(client, pose, 100 + i, day=today.isoformat())
    up(client, "flex_front", 200, day=today.isoformat())  # optional poses do not count
    s = client.get("/api/v1/onboarding/status").json()
    assert s["photos"]["count"] == 5 and s["photos"]["today_count"] == 5 and not s["photos"]["done"]
    up(client, "front_right_45", 105, day=today.isoformat())
    assert client.get("/api/v1/onboarding/status").json()["photos"]["done"] is True

    # most recent session wins; an older complete one does not hide a fresh incomplete one
    up(client, "front", 300, day=(today + timedelta(days=1)).isoformat())
    p = client.get("/api/v1/onboarding/status").json()["photos"]
    assert p["count"] == 1 and p["today_count"] == 0

    client.post("/api/v1/body/measurements", json={"date": today.isoformat(), "waist_navel_cm": 90})
    with db.cursor() as cur:
        cur.execute("INSERT INTO daily_metrics (date, weight_kg) VALUES (%s, 80.0), (%s, 81.0)",
                    (today - timedelta(days=9), today - timedelta(days=7)))
    s = client.get("/api/v1/onboarding/status").json()
    assert s["measurements"] == {"done": True, "latest_date": today.isoformat(),
                                "next_date": (today + timedelta(days=14)).isoformat(), "every_days": 14}
    # weighing is weekly: a week after the last one it is due again (and from the evening before)
    assert s["weight"]["done"] is False and s["weight"]["latest_date"] == (today - timedelta(days=7)).isoformat()
    with db.cursor() as cur:
        cur.execute("INSERT INTO daily_metrics (date, weight_kg) VALUES (%s, 79.9)", (today - timedelta(days=5),))
    w = client.get("/api/v1/onboarding/status").json()["weight"]
    assert w["done"] is True and w["next_date"] == (today + timedelta(days=2)).isoformat() and w["every_days"] == 7
    with db.cursor() as cur:
        cur.execute("UPDATE daily_metrics SET date = %s WHERE weight_kg = 79.9", (today - timedelta(days=6),))
    assert client.get("/api/v1/onboarding/status").json()["weight"]["done"] is False  # due tomorrow morning

    from src.routes.onboarding import INTAKE_KEYS

    client.put("/api/v1/coach/intake", json={"answers": {k: "a" for k in INTAKE_KEYS[:26]}})
    i = client.get("/api/v1/onboarding/status").json()["intake"]
    assert i["answered"] == 26 and i["percent"] == 81 and i["done"] is True

    s = client.get("/api/v1/onboarding/status").json()
    assert "tests" in s["pending"] and "tests" not in s["banner_pending"]


def test_body_check_ins_repeat_weekly_and_every_two_weeks():
    """The owner's rule: body photos once a week, tape measurements once every two weeks; the banner asks the
    evening before ("tomorrow morning"), never every day."""
    from src.routes.onboarding import MEASURE_EVERY_DAYS, PHOTOS_EVERY_DAYS, due_by_tomorrow, next_due

    assert (PHOTOS_EVERY_DAYS, MEASURE_EVERY_DAYS) == (7, 14)
    today = date(2026, 12, 7)
    assert next_due(None, 7) is None and due_by_tomorrow(None, today)
    photos = next_due(date(2026, 12, 6), PHOTOS_EVERY_DAYS)
    assert photos == date(2026, 12, 13)
    assert not due_by_tomorrow(photos, today) and not due_by_tomorrow(photos, date(2026, 12, 11))
    assert due_by_tomorrow(photos, date(2026, 12, 12)) and due_by_tomorrow(photos, date(2026, 12, 15))
    meas = next_due(date(2026, 12, 6), MEASURE_EVERY_DAYS)
    assert meas == date(2026, 12, 20) and not due_by_tomorrow(meas, date(2026, 12, 13))
    assert due_by_tomorrow(meas, date(2026, 12, 19))
