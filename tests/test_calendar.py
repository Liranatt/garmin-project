"""The site calendar: the owner's own entries (weekly repeats, DST), the study pipeline's iCal feed
(classes, exams, deadlines that do not block), merging the three sources, and the entry routes on an
isolated temporary schema. Synthetic data only."""
import uuid
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.schedule import availability as av
from src.schedule import own_events as own
from src.schedule import study_feed as sf

TZ = ZoneInfo("Asia/Jerusalem")


def row(id_, start, end, until=None, kind="work", title="Shift"):
    return {"id": id_, "title": title, "kind": kind, "place": None, "notes": None, "all_day": False,
            "start_at": start, "end_at": end, "repeat_weekly_until": until}


# ---- own entries -------------------------------------------------------------------------------

def test_single_entry_inside_and_outside_range():
    r = row(1, datetime(2030, 5, 6, 9, 0, tzinfo=TZ), datetime(2030, 5, 6, 17, 0, tzinfo=TZ))
    assert len(own.expand([r], date(2030, 5, 5), date(2030, 5, 11), TZ)) == 1
    assert own.expand([r], date(2030, 5, 12), date(2030, 5, 18), TZ) == []


def test_weekly_repeat_keeps_wall_clock_across_dst():
    # Israel leaves summer time on the last Sunday of October (2030-10-27)
    r = row(1, datetime(2030, 10, 20, 18, 0, tzinfo=TZ), datetime(2030, 10, 20, 19, 30, tzinfo=TZ),
            until=date(2030, 11, 10))
    occ = own.expand([r], date(2030, 10, 1), date(2030, 12, 31), TZ)
    assert [o["start"].date() for o in occ] == [date(2030, 10, 20), date(2030, 10, 27), date(2030, 11, 3),
                                                date(2030, 11, 10)]
    assert all(o["start"].astimezone(TZ).time() == time(18, 0) for o in occ)
    assert all(o["end"] - o["start"] == timedelta(minutes=90) for o in occ)
    assert occ[0]["source"] == "mine" and occ[0]["id"] == 1 and occ[0]["kind"] == "work"
    assert occ[0]["repeat_weekly_until"] == "2030-11-10"


def test_weekly_repeat_only_occurrences_in_range():
    r = row(1, datetime(2030, 1, 6, 8, 0, tzinfo=TZ), datetime(2030, 1, 6, 9, 0, tzinfo=TZ), until=date(2030, 6, 1))
    occ = own.expand([r], date(2030, 3, 3), date(2030, 3, 9), TZ)
    assert [o["start"].date() for o in occ] == [date(2030, 3, 3)]


# ---- study feed --------------------------------------------------------------------------------

ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//synthetic//EN
X-WR-CALNAME:Study
BEGIN:VEVENT
UID:class-1
SUMMARY:Algorithms lecture
LOCATION:Building 90 room 1
DTSTART;TZID=Asia/Jerusalem:20301104T100000
DTEND;TZID=Asia/Jerusalem:20301104T120000
RRULE:FREQ=WEEKLY;UNTIL=20301230T235959Z
END:VEVENT
BEGIN:VEVENT
UID:exam-1
SUMMARY:מבחן מועד א
DTSTART;TZID=Asia/Jerusalem:20301106T090000
DTEND;TZID=Asia/Jerusalem:20301106T120000
END:VEVENT
BEGIN:VEVENT
UID:due-1
SUMMARY:Homework 3 due
DTSTART;TZID=Asia/Jerusalem:20301105T140000
DTEND;TZID=Asia/Jerusalem:20301105T141500
END:VEVENT
BEGIN:VEVENT
UID:hol-1
SUMMARY:Holiday
DTSTART;VALUE=DATE:20301107
DTEND;VALUE=DATE:20301108
END:VEVENT
END:VCALENDAR
"""


@pytest.fixture()
def feed(tmp_path, monkeypatch):
    d = tmp_path / "feed"
    d.mkdir()
    (d / "secret-name.ics").write_bytes(ICS.replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setenv("STUDY_FEED_DIR", str(d))
    return d


def test_feed_categories_and_blocking(feed):
    ev = sf.events_between(date(2030, 11, 3), date(2030, 11, 9), TZ)
    by = {e["uid"]: e for e in ev}
    assert set(by) == {"class-1", "exam-1", "due-1", "hol-1"}
    assert by["class-1"]["category"] == "class" and by["class-1"]["blocks"] is True
    assert by["class-1"]["location"] == "Building 90 room 1"
    assert by["exam-1"]["category"] == "exam" and by["exam-1"]["blocks"] is True
    assert by["due-1"]["category"] == "deadline" and by["due-1"]["blocks"] is False
    assert by["hol-1"]["category"] == "calendar" and by["hol-1"]["all_day"] is True
    assert all(e["source"] == "study" for e in ev)


def test_feed_weekly_classes_expand(feed):
    ev = sf.events_between(date(2030, 11, 1), date(2030, 11, 30), TZ)
    starts = [e["start"].date() for e in ev if e["uid"] == "class-1"]
    assert starts == [date(2030, 11, 4), date(2030, 11, 11), date(2030, 11, 18), date(2030, 11, 25)]


def test_feed_status_and_missing_folder(feed, tmp_path):
    st = sf.status()
    assert st["found"] and st["files"] == 1 and st["error"] is None
    missing = tmp_path / "nope"
    assert sf.events_between(date(2030, 11, 3), date(2030, 11, 9), TZ, d=missing) == []
    st = sf.status(missing)
    assert not st["found"] and "no study calendar feed" in st["error"]


def test_feed_unreadable_file_reports_error(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "x.ics").write_text("this is not a calendar", encoding="utf-8")
    assert sf.events_between(date(2030, 11, 3), date(2030, 11, 9), TZ, d=d) == []
    assert "unreadable" in sf.status(d)["error"]


def test_day_with_all_sources(feed):
    from src.routes.schedule import merge_sources

    day = date(2030, 11, 5)
    study = sf.events_between(day, day, TZ)
    mine = own.expand([row(7, datetime(2030, 11, 5, 15, 0, tzinfo=TZ), datetime(2030, 11, 5, 18, 0, tzinfo=TZ))],
                      day, day, TZ)
    google = [{"source": "google", "uid": "g1", "title": "Dentist", "location": "", "all_day": False,
               "start": datetime(2030, 11, 5, 8, 0, tzinfo=TZ), "end": datetime(2030, 11, 5, 9, 0, tzinfo=TZ)}]
    r = av.compute_day(day, merge_sources(google, study, mine, TZ), [], tz=TZ, window=(time(7), time(20)),
                       min_slot=25)
    src = sorted((e["source"], e["title"]) for e in r["events"])
    assert src == [("google", "Dentist"), ("mine", "Shift"), ("study", "Homework 3 due")]
    # the deadline (14:00-14:15) does not block: busy = dentist 60 + shift 180
    assert r["totals"]["busy_min"] == 240
    shift = next(e for e in r["events"] if e["source"] == "mine")
    assert shift["id"] == 7 and shift["kind"] == "work"
    due = next(e for e in r["events"] if e["source"] == "study")
    assert due["category"] == "deadline" and due["blocks"] is False


def test_merge_drops_google_copy_of_study_event(feed):
    from src.routes.schedule import merge_sources

    day = date(2030, 11, 4)
    study = sf.events_between(day, day, TZ)
    google = [{"source": "google", "uid": "class-1", "title": "Algorithms lecture", "location": "",
               "all_day": False, "start": datetime(2030, 11, 4, 10, 0, tzinfo=TZ),
               "end": datetime(2030, 11, 4, 12, 0, tzinfo=TZ)}]
    merged = merge_sources(google, study, [], TZ)
    assert [e["source"] for e in merged if e.get("uid") == "class-1"] == ["study"]


# ---- routes ------------------------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path, monkeypatch, feed):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    schema = f"cal_test_{uuid.uuid4().hex[:8]}"
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.setenv("SCHEDULE_TZ", "Asia/Jerusalem")
    monkeypatch.setenv("STUDY_CALENDAR_JSON", str(tmp_path / "missing.json"))
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.nutrition import db
    from src.routes.schedule import router
    from src.schedule.schema import ensure_schedule_schema

    with db.cursor() as cur:
        ensure_schedule_schema(cur)
    try:
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(router)
    yield TestClient(app)
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


def test_entry_crud_and_week(client):
    body = {"title": "Work from office", "start": "2030-11-04T09:00", "end": "2030-11-04T13:00",
            "kind": "work", "place": "Office", "repeat_weekly_until": "2030-11-18"}
    r = client.post("/api/v1/schedule/events", json=body)
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["start"].startswith("2030-11-04T09:00") and e["start"].endswith("+02:00")
    assert e["kind"] == "work" and e["repeat_weekly_until"] == "2030-11-18"

    wk = client.get("/api/v1/schedule/week?start=2030-11-03").json()
    mon = next(d for d in wk["days"] if d["date"] == "2030-11-04")
    titles = {(x["source"], x["title"]) for x in mon["events"]}
    assert ("mine", "Work from office") in titles and ("study", "Algorithms lecture") in titles
    assert mon["totals"]["busy_min"] == 4 * 60  # the 10-12 class sits inside work 09-13
    assert wk["calendar"]["study_feed"]["found"] is True

    r = client.put(f"/api/v1/schedule/events/{e['id']}", json={"end": "2030-11-04T12:00", "notes": "hybrid"})
    assert r.status_code == 200 and r.json()["end"].startswith("2030-11-04T12:00") and r.json()["notes"] == "hybrid"
    assert r.json()["title"] == "Work from office"

    items = client.get("/api/v1/schedule/events?start=2030-11-17&end=2030-11-23").json()["items"]
    assert [i["id"] for i in items] == [e["id"]]  # the weekly repeat reaches into that week

    assert client.delete(f"/api/v1/schedule/events/{e['id']}").status_code == 200
    assert client.delete(f"/api/v1/schedule/events/{e['id']}").status_code == 404


def test_entry_validation(client):
    base = {"title": "x", "start": "2030-11-04T09:00", "end": "2030-11-04T10:00"}
    assert client.post("/api/v1/schedule/events", json={**base, "end": "2030-11-04T08:00"}).status_code == 422
    assert client.post("/api/v1/schedule/events", json={**base, "kind": "nap"}).status_code == 422
    assert client.post("/api/v1/schedule/events", json={**base, "title": "  "}).status_code == 422
    assert client.post("/api/v1/schedule/events",
                       json={**base, "repeat_weekly_until": "2030-11-01"}).status_code == 422
    assert client.post("/api/v1/schedule/events",
                       json={**base, "repeat_weekly_until": "2032-11-01"}).status_code == 422
    assert client.put("/api/v1/schedule/events/999", json={"title": "y"}).status_code == 404
    ok = client.post("/api/v1/schedule/events", json=base).json()
    assert client.put(f"/api/v1/schedule/events/{ok['id']}", json={"title": None}).status_code == 422


def test_calendar_include_keeps_other_calendars_out(client, monkeypatch):
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("INSERT INTO calendar_events (uid, start_at, end_at, all_day, title, calendar) VALUES "
                    "('a', '2030-11-05 08:00+02', '2030-11-05 09:00+02', FALSE, 'Mine', 'owner@example.com'), "
                    "('b', '2030-11-05 10:00+02', '2030-11-05 11:00+02', FALSE, 'Shared', 'someone@example.com')")

    def google_titles():
        day = client.get("/api/v1/schedule/day?date=2030-11-05").json()
        return sorted(e["title"] for e in day["events"] if e["source"] == "google")

    assert google_titles() == ["Mine", "Shared"]  # no filter: everything
    monkeypatch.setenv("CALENDAR_INCLUDE", "owner@example.com")
    assert google_titles() == ["Mine"]
