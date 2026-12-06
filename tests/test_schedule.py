"""Schedule feature: pure availability maths, calendar-file refresh, and routes.

DB tests use an isolated temporary Postgres schema (skipped without a DB).  Synthetic data only.
"""
import json
import os
import uuid
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.schedule import availability as av

TZ = ZoneInfo("Asia/Jerusalem")
DAY = date(2026, 12, 7)


def dt(h, m=0, day=DAY):
    return datetime(day.year, day.month, day.day, h, m, tzinfo=TZ)


def ev(sh, sm, eh, em, title="Meeting", location=None, day=DAY):
    return {"start": dt(sh, sm, day), "end": dt(eh, em, day), "all_day": False, "title": title,
            "location": location}


def allday(title, d=DAY, end=None):
    return {"start": d, "end": end, "all_day": True, "title": title, "location": None}


def place(name, terms=(), locs=(), travel=0, home=False):
    return {"name": name, "match_terms": list(terms), "locations": list(locs), "travel_min": travel,
            "is_home": home}


HOME = place("Home", ["home office"], ["home_bodyweight"], 0, True)
OFFICE = place("Office", ["office"], ["building_gym"], 10)
CAMPUS = place("Campus", ["campus", "קמפוס"], ["big_gym", "pool"], 30)
PLACES = [HOME, OFFICE, CAMPUS]


def day(events, places=PLACES, **kw):
    return av.compute_day(DAY, events, places, tz=TZ, window=(time(7), time(20)), min_slot=25, **kw)


# ---- pure: gaps ------------------------------------------------------------------------------

def test_empty_day_is_one_full_window_slot():
    r = day([], places=[])
    assert len(r["slots"]) == 1
    s = r["slots"][0]
    assert s["minutes"] == 13 * 60 and s["start"].startswith("2026-12-07T07:00")
    assert s["from_place"] is None and s["options"] == []
    assert r["totals"] == {"busy_min": 0, "free_min": 780, "longest_slot_min": 780}


def test_gap_math_and_short_gaps_dropped():
    r = day([ev(9, 0, 10, 0), ev(10, 20, 12, 0), ev(12, 30, 19, 40)], places=[])
    mins = [s["minutes"] for s in r["slots"]]
    # 07-09 (120), 10:00-10:20 dropped (20), 12:00-12:30 (30), 19:40-20:00 dropped (20)
    assert mins == [120, 30]
    assert r["totals"]["busy_min"] == 60 + 100 + 430
    assert r["totals"]["longest_slot_min"] == 120


def test_gap_exactly_min_slot_kept():
    r = day([ev(7, 0, 8, 0), ev(8, 25, 20, 0)], places=[])
    assert [s["minutes"] for s in r["slots"]] == [25]


def test_window_clipping():
    r = day([ev(5, 0, 8, 0), ev(19, 0, 23, 0)], places=[])
    assert [(s["start"][11:16], s["end"][11:16]) for s in r["slots"]] == [("08:00", "19:00")]
    assert r["totals"]["busy_min"] == 60 + 60


def test_event_outside_window_ignored():
    r = day([ev(5, 0, 6, 30), ev(21, 0, 22, 0)], places=[])
    assert r["totals"]["busy_min"] == 0 and r["totals"]["free_min"] == 780


def test_overlapping_events_merged():
    r = day([ev(9, 0, 11, 0), ev(10, 0, 12, 0), ev(12, 0, 13, 0)], places=[])
    assert r["totals"]["busy_min"] == 240
    assert [(s["start"][11:16], s["end"][11:16]) for s in r["slots"]] == [("07:00", "09:00"), ("13:00", "20:00")]


def test_fully_booked_day():
    r = day([ev(6, 0, 21, 0)])
    assert r["slots"] == []
    assert r["totals"] == {"busy_min": 780, "free_min": 0, "longest_slot_min": 0}


def test_event_without_end_blocks_nothing():
    e = {"start": dt(10), "end": None, "all_day": False, "title": "Reminder", "location": None}
    r = day([e], places=[])
    assert r["totals"]["busy_min"] == 0 and len(r["events"]) == 1


def test_custom_window_and_min_slot():
    r = av.compute_day(DAY, [ev(10, 0, 11, 0)], [], tz=TZ, window=av.parse_window("09:00-12:00"), min_slot=60)
    assert [s["minutes"] for s in r["slots"]] == [60, 60]
    assert av.parse_window("garbage") == (time(7), time(20))
    assert av.parse_window("20:00-07:00") == (time(7), time(20))


def test_env_config(monkeypatch):
    monkeypatch.setenv("TRAINING_WINDOW", "06:30-21:15")
    monkeypatch.setenv("MIN_SLOT_MIN", "40")
    assert av.training_window() == (time(6, 30), time(21, 15))
    assert av.min_slot_min() == 40
    monkeypatch.setenv("MIN_SLOT_MIN", "abc")
    assert av.min_slot_min() == 25


# ---- pure: places, base place, travel --------------------------------------------------------

def test_match_is_case_insensitive_on_title_or_location():
    assert av.match_place("Team at the OFFICE", None, PLACES)["name"] == "Office"
    assert av.match_place("Sync", "Main Campus, room 4", PLACES)["name"] == "Campus"
    assert av.match_place("Dentist", "Elsewhere", PLACES) is None
    assert av.match_place(None, None, PLACES) is None
    assert av.match_place("x", None, [place("Blank", [""])]) is None  # empty term never matches


def test_hebrew_matching():
    assert av.match_place("הרצאה בקמפוס", None, PLACES)["name"] == "Campus"
    assert av.match_place("הרצאה", "קמפוס צפון", PLACES)["name"] == "Campus"
    assert av.match_place("הרצאה", "משרד", PLACES) is None


def test_first_place_wins():
    both = [place("A", ["alpha"]), place("B", ["alpha", "beta"])]
    assert av.match_place("alpha beta", None, both)["name"] == "A"


def test_base_place_from_all_day_event_else_home_else_none():
    r = day([allday("Working from office")])
    assert r["base_place"] == "Office"
    assert day([allday("Holiday")])["base_place"] == "Home"
    assert day([], places=[OFFICE])["base_place"] is None
    # first matching all-day event wins
    assert day([allday("a campus day"), allday("office")])["base_place"] == "Campus"


def test_all_day_events_returned_and_do_not_block():
    r = day([allday("Working from office")])
    assert r["totals"]["busy_min"] == 0
    assert r["events"][0]["all_day"] is True and r["events"][0]["place"] == "Office"
    assert r["events"][0]["start"] == "2026-12-07"


def test_all_day_range_covers_days_exclusive_end():
    e = allday("office", d=DAY - timedelta(days=1), end=DAY + timedelta(days=1))
    assert day([e])["base_place"] == "Office"
    e2 = allday("office", d=DAY - timedelta(days=2), end=DAY)  # ends exclusive on DAY
    assert day([e2])["base_place"] == "Home"


def test_all_day_as_aware_midnight_datetimes():
    e = {"start": dt(0), "end": dt(0, day=DAY + timedelta(days=1)), "all_day": True, "title": "office",
         "location": None}
    assert day([e])["base_place"] == "Office"
    assert day([e]) ["events"][0]["end"] == "2026-12-08"


def test_travel_function():
    assert av.travel(HOME, OFFICE) == 10
    assert av.travel(OFFICE, CAMPUS) == 30
    assert av.travel(CAMPUS, CAMPUS) == 0
    assert av.travel(None, CAMPUS) == 0 and av.travel(OFFICE, None) == 0


def test_travel_subtracted_and_options_per_candidate():
    # base Home (all-day), meeting at campus 10:00-12:00, next at office 14:00-15:00
    events = [allday("Home office"), ev(10, 0, 12, 0, "Class", "Campus"), ev(14, 0, 15, 0, "Call", "Office")]
    r = day(events)
    s = next(x for x in r["slots"] if x["start"][11:16] == "12:00")
    assert s["minutes"] == 120 and s["from_place"] == "Campus" and s["to_place"] == "Office"
    by = {o["place"]: o for o in s["options"]}
    # at Campus: 0 + travel(Campus->Office)=30 -> 90 ; at Office: 30 + 0 -> 90
    assert by["Campus"]["usable_min"] == 90 and by["Office"]["usable_min"] == 90
    assert by["Campus"]["max_session_min"] == 60 and by["Campus"]["kind"] == "full"
    assert by["Campus"]["locations"] == ["big_gym", "pool"]


def test_morning_gap_uses_base_place_and_end_gap_too():
    r = day([allday("office"), ev(9, 0, 10, 0, "Standup", "Campus")])
    first, last = r["slots"][0], r["slots"][-1]
    assert first["from_place"] == "Office" and first["to_place"] == "Campus"
    assert last["from_place"] == "Campus" and last["to_place"] == "Office"
    # first gap 120 min: at Office 0+30 -> 90, at Campus 30+0 -> 90
    assert sorted(o["usable_min"] for o in first["options"]) == [90, 90]


def test_same_place_deduplicated_and_unmatched_event_falls_back_to_base():
    r = day([ev(10, 0, 11, 0, "Dentist", "Somewhere")])
    s = r["slots"][0]
    assert s["from_place"] == "Home" and s["to_place"] == "Home"
    assert [o["place"] for o in s["options"]] == ["Home"]
    assert s["options"][0]["usable_min"] == 180


def test_option_dropped_when_travel_eats_the_gap():
    # 40 min gap between campus meetings and office meeting: Campus option 40-30=10 (dropped), Office 10
    events = [ev(9, 0, 10, 0, "x", "Campus"), ev(10, 40, 12, 0, "y", "Office")]
    s = next(x for x in day(events)["slots"] if x["start"][11:16] == "10:00")
    assert s["minutes"] == 40 and s["options"] == []


def test_focused_vs_full_kind():
    events = [ev(9, 0, 10, 0, "x", "Office"), ev(10, 40, 12, 0, "y", "Office")]
    s = next(x for x in day(events)["slots"] if x["start"][11:16] == "10:00")
    o = s["options"][0]
    assert o["usable_min"] == 40 and o["kind"] == "focused" and o["max_session_min"] == 40
    assert av.option_kind(45) == "full" and av.option_kind(44) == "focused"


def test_max_session_capped_at_60():
    s = day([], places=[HOME])["slots"][0]
    assert s["options"][0]["max_session_min"] == 60 and s["options"][0]["usable_min"] == 780


def test_no_places_means_no_options_but_slots_exist():
    r = day([ev(10, 0, 11, 0)], places=[])
    assert len(r["slots"]) == 2 and all(s["options"] == [] for s in r["slots"])


def test_events_listing_only_this_day_and_sorted():
    other = ev(10, 0, 11, 0, day=DAY + timedelta(days=1))
    r = day([ev(15, 0, 16, 0, "B"), ev(9, 0, 10, 0, "A"), other])
    assert [e["title"] for e in r["events"]] == ["A", "B"]
    assert r["events"][0]["start"] == "2026-12-07T09:00+02:00"


# ---- pure: DST ------------------------------------------------------------------------------

def test_dst_fall_back_day_is_longer():
    d = date(2026, 10, 25)  # clocks go 02:00 -> 01:00 (25 h day)
    r = av.compute_day(d, [], [], tz=TZ, window=(time(0), time(8)), min_slot=25)
    assert r["slots"][0]["minutes"] == 9 * 60
    assert r["slots"][0]["start"] == "2026-10-25T00:00+03:00" and r["slots"][0]["end"] == "2026-10-25T08:00+02:00"


def test_dst_spring_forward_day_is_shorter():
    d = date(2027, 3, 26)  # clocks go 02:00 -> 03:00
    r = av.compute_day(d, [], [], tz=TZ, window=(time(0), time(8)), min_slot=25)
    assert r["slots"][0]["minutes"] == 7 * 60


def test_dst_event_duration_uses_real_time():
    d = date(2026, 10, 25)
    e = {"start": datetime(2026, 10, 25, 0, 30, tzinfo=TZ), "end": datetime(2026, 10, 25, 3, 30, tzinfo=TZ),
         "all_day": False, "title": "Night", "location": None}
    r = av.compute_day(d, [e], [], tz=TZ, window=(time(0), time(8)), min_slot=25)
    assert r["totals"]["busy_min"] == 4 * 60  # 00:30+03:00 .. 03:30+02:00
    assert r["totals"]["free_min"] == 9 * 60 - 240


def test_normal_day_unaffected_on_dst_day_default_window():
    r = av.compute_day(date(2026, 10, 25), [], [], tz=TZ)
    assert r["slots"][0]["minutes"] == 780


# ---- DB fixtures -----------------------------------------------------------------------------

@pytest.fixture()
def env(tmp_path, monkeypatch):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    schema = f"sch_test_{uuid.uuid4().hex[:8]}"
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.setenv("SCHEDULE_TZ", "Asia/Jerusalem")
    monkeypatch.setenv("STUDY_CALENDAR_JSON", str(tmp_path / "cal.json"))
    monkeypatch.setenv("TRAINING_WINDOW", "07:00-20:00")
    monkeypatch.setenv("MIN_SLOT_MIN", "25")
    from src.nutrition import db
    from src.schedule.schema import ensure_schedule_schema

    with db.cursor() as cur:
        ensure_schedule_schema(cur)
        ensure_schedule_schema(cur)  # idempotent
    yield tmp_path / "cal.json"
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


def write_cal(path, events, pulled="2026-12-05T03:31+02:00"):
    path.write_text(json.dumps({"pulled": pulled, "days": 60, "events": events}, ensure_ascii=False),
                    encoding="utf-8")


def jev(uid, start, end, title="Event", all_day=False, location=None):
    return {"title": title, "start": start, "end": end, "all_day": all_day, "location": location,
            "description": "", "uid": uid, "calendar": "Synthetic"}


def all_rows():
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("SELECT * FROM calendar_events ORDER BY start_at, uid")
        return cur.fetchall()


# ---- refresh ---------------------------------------------------------------------------------

def test_refresh_upserts_and_is_idempotent(env):
    from src.nutrition import db
    from src.schedule.calendar_source import get_state, refresh_calendar

    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T12:00+02:00", "Class"),
                    jev("b", "2026-12-08", "2026-12-09", "Office day", all_day=True),
                    {"title": "bad", "start": "nope"}])
    with db.cursor() as cur:
        r = refresh_calendar(cur)
        assert r["ok"] and r["n_events"] == 2 and r["skipped"] == 1 and r["deleted"] == 0
        refresh_calendar(cur)
        st = get_state(cur)
    rows = all_rows()
    assert len(rows) == 2
    timed = next(x for x in rows if x["uid"] == "a")
    assert timed["start_at"].isoformat().startswith("2026-12-07T08:00") and not timed["all_day"]
    ad = next(x for x in rows if x["uid"] == "b")
    assert ad["all_day"] and ad["start_at"].astimezone(TZ).isoformat() == "2026-12-08T00:00:00+02:00"
    assert ad["end_at"].astimezone(TZ).date() == date(2026, 12, 9)
    assert st["n_events"] == 2 and st["error"] is None and st["pulled_at"] is not None


def test_refresh_updates_changed_event_and_recurring_same_uid(env):
    from src.nutrition import db
    from src.schedule.calendar_source import refresh_calendar

    write_cal(env, [jev("r", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00", "Old"),
                    jev("r", "2026-12-14T10:00+02:00", "2026-12-14T11:00+02:00", "Old")])
    with db.cursor() as cur:
        refresh_calendar(cur)
    write_cal(env, [jev("r", "2026-12-07T10:00+02:00", "2026-12-07T11:30+02:00", "New"),
                    jev("r", "2026-12-14T10:00+02:00", "2026-12-14T11:00+02:00", "New")])
    with db.cursor() as cur:
        refresh_calendar(cur)
    rows = all_rows()
    assert len(rows) == 2 and {r["title"] for r in rows} == {"New"}


def test_cancelled_and_moved_events_removed_in_coverage_history_kept(env):
    from src.nutrition import db
    from src.schedule.calendar_source import refresh_calendar

    write_cal(env, [jev("old", "2026-11-20T10:00+02:00", "2026-11-20T11:00+02:00"),
                    jev("gone", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00"),
                    jev("moved", "2026-12-08T10:00+02:00", "2026-12-08T11:00+02:00"),
                    jev("keep", "2026-12-09T10:00+02:00", "2026-12-09T11:00+02:00")])
    with db.cursor() as cur:
        refresh_calendar(cur)
    assert len(all_rows()) == 4
    # next night: coverage starts 2026-12-05 03:31 (minus a day = 12-05 03:31 of the pull on 12-06)
    write_cal(env, [jev("moved", "2026-12-08T15:00+02:00", "2026-12-08T16:00+02:00"),
                    jev("keep", "2026-12-09T10:00+02:00", "2026-12-09T11:00+02:00")],
              pulled="2026-12-06T03:31+02:00")
    with db.cursor() as cur:
        r = refresh_calendar(cur)
    assert r["deleted"] == 2  # "gone" and the old "moved" slot
    got = {(x["uid"], x["start_at"].astimezone(TZ).strftime("%m-%d %H:%M")) for x in all_rows()}
    assert got == {("old", "11-20 10:00"), ("moved", "12-08 15:00"), ("keep", "12-09 10:00")}


def test_missing_file_gives_status_not_crash_and_keeps_cache(env):
    from src.nutrition import db
    from src.schedule.calendar_source import get_state, refresh_calendar

    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00")])
    with db.cursor() as cur:
        refresh_calendar(cur)
    env.unlink()
    with db.cursor() as cur:
        r = refresh_calendar(cur)
        st = get_state(cur)
    assert not r["ok"] and r["status"] == "missing" and "not found" in r["error"]
    assert len(all_rows()) == 1 and st["error"] and st["pulled_at"] is not None


def test_invalid_json_and_wrong_shape(env):
    from src.nutrition import db
    from src.schedule.calendar_source import refresh_calendar

    env.write_text("{not json", encoding="utf-8")
    with db.cursor() as cur:
        assert refresh_calendar(cur)["status"] == "invalid"
    env.write_text('{"events": 5}', encoding="utf-8")
    with db.cursor() as cur:
        assert refresh_calendar(cur)["status"] == "invalid"


def test_refresh_if_stale_only_when_file_changed(env):
    from src.nutrition import db
    from src.schedule.calendar_source import refresh_if_stale

    with db.cursor() as cur:
        r = refresh_if_stale(cur)  # missing file -> recorded once
        assert r and r["status"] == "missing"
        assert refresh_if_stale(cur) is None
    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00")])
    with db.cursor() as cur:  # age the recorded attempt so coarse file times cannot race it
        cur.execute("UPDATE calendar_sync_state SET refreshed_at = NOW() - INTERVAL '1 minute'")
    with db.cursor() as cur:
        assert refresh_if_stale(cur)["ok"]
        assert refresh_if_stale(cur) is None
    future = datetime.now().timestamp() + 120
    os.utime(env, (future, future))
    with db.cursor() as cur:
        assert refresh_if_stale(cur)["ok"]


def test_refresh_if_stale_reads_a_file_that_appears_after_missing(env):
    """A file older than the recorded "missing" attempt (restored DB from another machine) is still read."""
    from src.nutrition import db
    from src.schedule.calendar_source import refresh_if_stale

    with db.cursor() as cur:
        assert refresh_if_stale(cur)["status"] == "missing"
    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00")])
    past = datetime.now().timestamp() - 3600
    os.utime(env, (past, past))
    with db.cursor() as cur:
        r = refresh_if_stale(cur)
        assert r and r["ok"]
        assert refresh_if_stale(cur) is None


def test_cli_main(env, capsys):
    from src.schedule import calendar_source

    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00")])
    assert calendar_source.main(["--path", str(env)]) == 0
    assert "1 events" in capsys.readouterr().out
    assert calendar_source.main(["--path", str(env) + ".nope"]) == 1


# ---- routes ----------------------------------------------------------------------------------

@pytest.fixture()
def client(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routes.schedule import feed_router, router

    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(router)
    app.include_router(feed_router)
    return TestClient(app)


def mk_place(client, **kw):
    body = {"name": "Office", "match_terms": ["office"], "locations": ["building_gym"], "travel_min": 10}
    body.update(kw)
    return client.post("/api/v1/places", json=body)


def test_places_crud_and_validation(client):
    r = mk_place(client)
    assert r.status_code == 200
    pid = r.json()["id"]
    assert r.json()["match_terms"] == ["office"] and r.json()["is_home"] is False
    assert mk_place(client).status_code == 409
    assert mk_place(client, name="  ").status_code == 422
    assert mk_place(client, name="X", locations=["moon_base"]).status_code == 422
    assert mk_place(client, name="X", travel_min=181).status_code == 422
    assert mk_place(client, name="X", travel_min=-1).status_code == 422
    assert mk_place(client, name="X", travel_min=180).status_code == 200
    u = client.put(f"/api/v1/places/{pid}", json={"travel_min": 20, "locations": ["pool", "pool", "big_gym"]})
    assert u.status_code == 200 and u.json()["travel_min"] == 20 and u.json()["locations"] == ["pool", "big_gym"]
    assert u.json()["match_terms"] == ["office"]  # untouched
    assert client.put(f"/api/v1/places/{pid}", json={"name": "X"}).status_code == 409
    assert client.put(f"/api/v1/places/{pid}", json={"locations": ["nope"]}).status_code == 422
    assert client.put("/api/v1/places/99999", json={"travel_min": 1}).status_code == 404
    items = client.get("/api/v1/places").json()
    assert len(items["items"]) == 2 and items["locations"] == av.LOCATIONS
    assert client.delete(f"/api/v1/places/{pid}").status_code == 200
    assert client.delete(f"/api/v1/places/{pid}").status_code == 404


def test_single_home_place(client):
    a = mk_place(client, name="A", is_home=True).json()
    b = mk_place(client, name="B", is_home=True).json()
    homes = [p["name"] for p in client.get("/api/v1/places").json()["items"] if p["is_home"]]
    assert homes == ["B"]
    assert client.put(f"/api/v1/places/{a['id']}", json={"is_home": True}).json()["is_home"] is True
    homes = [p["name"] for p in client.get("/api/v1/places").json()["items"] if p["is_home"]]
    assert homes == ["A"] and b["id"]


def test_day_endpoint_with_calendar(client, env):
    mk_place(client, name="Home", match_terms=["home office"], locations=["home_bodyweight"], is_home=True)
    mk_place(client, name="Office", match_terms=["office", "משרד"], locations=["building_gym"], travel_min=10)
    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T12:00+02:00", "Sync", location="Office"),
                    jev("b", "2026-12-07", "2026-12-08", "Working from משרד", all_day=True)],
              pulled="2026-11-01T03:31+02:00")
    r = client.get("/api/v1/schedule/day", params={"date": "2026-12-07"})
    assert r.status_code == 200
    j = r.json()
    assert j["base_place"] == "Office" and j["date"] == "2026-12-07"
    assert {e["title"] for e in j["events"]} == {"Sync", "Working from משרד"}
    assert len(j["slots"]) == 2 and j["totals"]["busy_min"] == 120
    assert j["slots"][0]["from_place"] == "Office"
    assert j["calendar"]["error"] is None and j["calendar"]["pulled_at"].startswith("2026-11-01T01:31")
    assert j["calendar"]["stale"] is True  # pulled long ago relative to the real clock


def test_calendar_block_fresh_when_pulled_now(client, env):
    now = datetime.now(TZ).isoformat(timespec="minutes")
    write_cal(env, [], pulled=now)
    j = client.get("/api/v1/schedule/day", params={"date": "2026-12-07"}).json()
    assert j["calendar"]["stale"] is False


def test_missing_calendar_file_reports_error_but_works(client, env):
    j = client.get("/api/v1/schedule/day", params={"date": "2026-12-07"})
    assert j.status_code == 200
    body = j.json()
    assert body["calendar"]["error"] and body["calendar"]["stale"] is True
    assert body["slots"][0]["minutes"] == 780
    r = client.post("/api/v1/schedule/refresh").json()
    assert r["ok"] is False and r["status"] == "missing"


def test_refresh_endpoint_and_week_and_today(client, env):
    write_cal(env, [jev("a", "2026-12-08T09:00+02:00", "2026-12-08T10:00+02:00", "Early")])
    r = client.post("/api/v1/schedule/refresh").json()
    assert r["ok"] and r["n_events"] == 1 and r["calendar"]["error"] is None
    w = client.get("/api/v1/schedule/week", params={"start": "2026-12-07"}).json()
    assert w["start"] == "2026-12-07" and [d["date"] for d in w["days"]] == [
        (date(2026, 12, 7) + timedelta(days=i)).isoformat() for i in range(7)]
    assert w["days"][1]["totals"]["busy_min"] == 60 and w["days"][0]["totals"]["busy_min"] == 0
    assert "calendar" in w
    t = client.get("/api/v1/schedule/today").json()
    assert t["date"] == datetime.now(TZ).date().isoformat() and "slots" in t
    assert client.get("/api/v1/schedule/day", params={"date": "garbage"}).status_code == 400


def test_google_event_named_after_a_session_is_a_training_commitment(client, env):
    write_cal(env, [jev("r1", "2026-12-08T20:15+02:00", "2026-12-08T21:00+02:00", "ריצה"),
                    jev("x1", "2026-12-08T12:00+02:00", "2026-12-08T13:00+02:00", "Lunch")])
    client.post("/api/v1/schedule/refresh")
    day = client.get("/api/v1/schedule/week", params={"start": "2026-12-07"}).json()["days"][1]
    ev = {e["title"]: e for e in day["events"]}
    assert ev["ריצה"]["training_for"] == ["running"] and ev["ריצה"]["workout"] is None
    assert "training_for" not in ev["Lunch"]
    from src.coach.workout_schema import ensure_workout_schema
    from src.nutrition import db

    with db.cursor() as cur:
        ensure_workout_schema(cur)
        cur.execute("INSERT INTO workouts (date, session_key) VALUES ('2026-12-08', 'running')")
    day = client.get("/api/v1/schedule/week", params={"start": "2026-12-07"}).json()["days"][1]
    run = next(e for e in day["events"] if e["title"] == "ריצה")
    assert run["workout"]["session_key"] == "running"


def _plan(day, session, start_time=None, calendar_uid=None):
    from src.coach.workout_schema import ensure_workout_schema
    from src.nutrition import db

    with db.cursor() as cur:
        ensure_workout_schema(cur)
        cur.execute("INSERT INTO workouts (date, session_key, start_time, calendar_uid) VALUES (%s,%s,%s,%s) "
                    "RETURNING id", (day, session, start_time, calendar_uid))
        return cur.fetchone()["id"]


def test_planned_workouts_show_in_the_calendar_unless_an_event_already_does(client, env):
    write_cal(env, [jev("g1", "2026-12-09T07:00+02:00", "2026-12-09T08:00+02:00", "שחייה")])
    client.post("/api/v1/schedule/refresh")
    chest = _plan("2026-12-09", "chest", "18:00")        # timed: blocks 18:00-18:55 (template minutes)
    legs = _plan("2026-12-10", "legs")                   # no time: an all-day chip
    _plan("2026-12-09", "swimming")                      # the Google "שחייה" that day shows it
    _plan("2026-12-11", "back", "12:00", calendar_uid="g-elsewhere")  # planned from a Google event
    days = {d["date"]: d for d in client.get("/api/v1/schedule/week", params={"start": "2026-12-06"}).json()["days"]}
    w9 = [e for e in days["2026-12-09"]["events"] if e.get("source") == "workout"]
    assert [(e["title"], e["start"][11:16], e["end"][11:16]) for e in w9] == [("אימון חזה ראשון", "18:00", "18:50")]
    assert w9[0]["id"] == f"w{chest}" and w9[0]["workout"]["session_key"] == "chest"
    assert days["2026-12-09"]["totals"]["busy_min"] == 60 + 50
    w10 = [e for e in days["2026-12-10"]["events"] if e.get("source") == "workout"]
    assert len(w10) == 1 and w10[0]["all_day"] and w10[0]["id"] == f"w{legs}"
    assert not [e for e in days["2026-12-11"]["events"] if e.get("source") == "workout"]
    swim = next(e for e in days["2026-12-09"]["events"] if e.get("title") == "שחייה")
    assert swim["workout"]["session_key"] == "swimming"


def test_workout_feed_for_google_calendar(client, env, monkeypatch):
    from datetime import date as _date

    t = _date.today()
    _plan(t.isoformat(), "chest", "18:00")
    _plan((t + timedelta(days=1)).isoformat(), "legs")
    assert client.get("/cal/abcdefghijklmnopqrstuvwxyz.ics").status_code == 404  # no token configured
    assert client.get("/api/v1/schedule/feed-url").json() == {"url": None}
    tok = "Tok_" + "x" * 30
    monkeypatch.setenv("WORKOUT_FEED_TOKEN", tok)
    monkeypatch.setenv("SITE_URL", "https://health.example.org")
    assert client.get("/cal/" + "y" * 34 + ".ics").status_code == 404
    r = client.get(f"/cal/{tok}.ics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/calendar")
    body = r.text
    assert body.startswith("BEGIN:VCALENDAR\r\n") and body.count("BEGIN:VEVENT") == 2
    assert "SUMMARY:אימון חזה ראשון" in body and "DTSTART;VALUE=DATE:" in body
    assert "https://health.example.org/#plan?w=chest" in body.replace("\r\n ", "")
    assert all(len(line.encode()) <= 75 for line in body.split("\r\n"))
    u = client.get("/api/v1/schedule/feed-url", headers={"host": "health.example.org"}).json()["url"]
    assert u == f"https://health.example.org/cal/{tok}.ics"


def test_auto_refresh_picks_up_changed_file(client, env):
    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T11:00+02:00")])
    assert client.get("/api/v1/schedule/day", params={"date": "2026-12-07"}).json()["totals"]["busy_min"] == 60
    write_cal(env, [jev("a", "2026-12-07T10:00+02:00", "2026-12-07T12:00+02:00")])
    future = datetime.now().timestamp() + 120
    os.utime(env, (future, future))
    assert client.get("/api/v1/schedule/day", params={"date": "2026-12-07"}).json()["totals"]["busy_min"] == 120


def test_mark_now_flags_past_and_remaining():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.routes.schedule import mark_now

    tz = ZoneInfo("Asia/Jerusalem")
    day = {"slots": [{"start": "2030-05-17T07:00+03:00", "end": "2030-05-17T09:00+03:00"},
                     {"start": "2030-05-17T10:00+03:00", "end": "2030-05-17T11:30+03:00"},
                     {"start": "2030-05-17T15:00+03:00", "end": "2030-05-17T16:00+03:00"}]}
    mark_now(day, datetime(2030, 5, 17, 10, 45, tzinfo=tz))
    assert [s["past"] for s in day["slots"]] == [True, False, False]
    assert [s["remaining_min"] for s in day["slots"]] == [0, 45, 60]
