"""Post-workout debriefs: breakdown math, creation rules, answer validation, routes, coach notes.
Isolated temporary Postgres schema (skipped without a DB); synthetic activities and sets only."""
import uuid
from datetime import datetime, timedelta

import pytest


@pytest.fixture()
def env(monkeypatch):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    schema = f"deb_test_{uuid.uuid4().hex[:8]}"
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("MEAL_TZ", "UTC")
    monkeypatch.delenv("DEBRIEF_START_DATE", raising=False)
    monkeypatch.delenv("DEBRIEF_SKIP_TYPES", raising=False)
    from src.base_schema import bootstrap_base_schema
    from src.coach.debrief_schema import ensure_debrief_schema
    from src.nutrition import db

    with db.cursor() as cur:
        bootstrap_base_schema(cur)
        ensure_debrief_schema(cur)
        ensure_debrief_schema(cur)  # idempotent
    yield schema
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


@pytest.fixture()
def client(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routes.debriefs import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def today(cur):
    cur.execute("SELECT CURRENT_DATE AS d")
    return cur.fetchone()["d"]


def add_activity(cur, aid, days_ago, typ, name="Synthetic", dur=3600.0, dist=None, hr=120.0, **kw):
    d = today(cur) - timedelta(days=days_ago)
    cols = {"activity_id": aid, "date": d, "start_time_local": datetime.combine(d, datetime.min.time()) + timedelta(hours=7),
            "activity_name": name, "activity_type": typ, "duration_sec": dur, "distance_m": dist, "average_hr": hr}
    cols.update(kw)
    cur.execute(f"INSERT INTO activities ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))})", list(cols.values()))


def add_exact(cur, aid, rows, t0=datetime(2030, 1, 1, 10, 0, 0)):
    """rows: (exercise_name, category, reps, weight)."""
    for i, (ex, cat, reps, w) in enumerate(rows):
        cur.execute("INSERT INTO strength_sets_exact (activity_id,set_order,start_time_utc,category,exercise_name,reps,weight_kg) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s)", (aid, i, t0 + timedelta(seconds=200 * i), cat, ex, reps, w))


def add_fit(cur, aid, rows, t0=datetime(2030, 1, 1, 10, 0, 0)):
    """rows: (exercise_name, category, reps, weight, hr, rest_sec) -> active row at 2i, rest row at 2i+1."""
    for i, (ex, cat, reps, w, hr, rest) in enumerate(rows):
        t = t0 + timedelta(seconds=200 * i)
        cur.execute("INSERT INTO strength_sets (activity_id,set_index,set_type,start_time,duration_sec,reps,weight_kg,"
                    "category_name,exercise_name,hr_avg) VALUES (%s,%s,'active',%s,30,%s,%s,%s,%s,%s)",
                    (aid, 2 * i, t, reps, w, cat, ex, hr))
        cur.execute("INSERT INTO strength_sets (activity_id,set_index,set_type,start_time,duration_sec) "
                    "VALUES (%s,%s,'rest',%s,%s)", (aid, 2 * i + 1, t + timedelta(seconds=40), rest))


BENCH = "BARBELL_BENCH_PRESS"


def test_strength_breakdown_vs_previous_session_and_warmup_excluded(env):
    from src.coach.debriefs import BREAKDOWN_VERSION, compute_breakdown
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 10, "strength_training", dur=3000, hr=110)
        add_exact(cur, 1, [(BENCH, "BENCH_PRESS", 8, 60)] * 3)
        add_activity(cur, 2, 1, "strength_training", dur=3600, hr=118)
        t0 = datetime(2030, 2, 1, 10, 0, 0)
        add_exact(cur, 2, [(None, "WARM_UP", 10, 20), (BENCH, "BENCH_PRESS", 8, 62.5), (BENCH, "BENCH_PRESS", 8, 62.5),
                           (BENCH, "BENCH_PRESS", 6, 65)], t0)
        add_fit(cur, 2, [(None, "warm_up", 10, 20, 100, 30), (BENCH, "bench_press", 8, 62.5, 120, 60),
                         (BENCH, "bench_press", 8, 62.5, 130, 90), (BENCH, "bench_press", 6, 65, 140, 120)], t0)
        bd = compute_breakdown(cur, 2)
    assert bd["kind"] == "strength" and bd["source"] == "exact" and bd["exact_sets_pending"] is False
    assert bd["breakdown_version"] == BREAKDOWN_VERSION and "TOTAL of both" in bd["weights_note"]
    assert [e["exercise"] for e in bd["exercises"]] == ["barbell_bench_press"]  # warm-up excluded
    ex = bd["exercises"][0]
    assert (ex["sets"], ex["total_reps"], ex["volume_kg"]) == (3, 22, 1390.0)
    assert ex["top_set"] == {"weight_kg": 65.0, "reps": 6}
    assert ex["best_est_1rm_kg"] == 79.2
    assert ex["avg_hr"] == 130.0 and ex["avg_rest_sec"] == 90.0
    vs = ex["vs_previous"]
    assert vs["activity_id"] == 1
    assert vs["volume_delta_kg"] == -50.0 and vs["top_weight_delta_kg"] == 5.0 and vs["est_1rm_delta_kg"] == 3.2
    assert vs["date"] and vs["previous"]["volume_kg"] == 1440.0
    t = bd["totals"]
    assert (t["working_sets"], t["volume_kg"], t["duration_min"], t["avg_hr"]) == (3, 1390.0, 60.0, 118.0)
    assert t["total_rest_min"] == 4.5
    import json
    json.dumps(bd)  # plain JSON values


def test_fit_flag_then_refresh_when_exact_arrives(env):
    from src.coach import debriefs as svc
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 5, 1, "strength_training")
        add_fit(cur, 5, [(None, "bench_press", 5, 20, 110, 60)] * 2)  # pre-edit watch guess
        assert svc.create_pending(cur) == 1
        row = svc.fetch_debrief(cur, 1)
        assert row["exact_sets_pending"] is True and row["breakdown"]["source"] == "fit"
        assert row["breakdown"]["exercises"][0]["top_set"]["weight_kg"] == 20.0
        cur.execute("UPDATE workout_debriefs SET status='answered', feeling=3, rpe=7, enjoyment=3, "
                    "coach_note='old note', coach_note_at=NOW() WHERE id=1")
        assert svc.refresh_exact(cur) == 0  # nothing exact yet
        add_exact(cur, 5, [(BENCH, "BENCH_PRESS", 8, 60)] * 2)
        assert svc.refresh_exact(cur) == 1
        row = svc.fetch_debrief(cur, 1)
        assert row["exact_sets_pending"] is False and row["breakdown"]["source"] == "exact"
        assert row["breakdown"]["exercises"][0]["top_set"]["weight_kg"] == 60.0
        assert row["coach_note"] is None  # stale note on pre-edit numbers is dropped
        assert svc.refresh_exact(cur) == 0  # idempotent
        assert svc.recompute(cur, 999) is None


def test_running_breakdown_without_comparison(env):
    from src.coach.debriefs import compute_breakdown
    from src.nutrition import db

    with db.cursor() as cur:
        for i, dur in enumerate([1500, 1550, 1600, 1650, 1700]):  # 5:00..5:40 per km, days 3..7 ago
            add_activity(cur, 10 + i, 3 + i, "running", dur=dur, dist=5000, hr=150 + i)
        add_activity(cur, 20, 30, "running", dur=6000, dist=10000, hr=170)  # 6th back: ignored
        add_activity(cur, 30, 1, "running", dur=1500, dist=5000, hr=160, max_hr=178, avg_cadence=172,
                     elevation_gain_m=40, hr_zone_3_sec=600, aerobic_training_effect=3.4, training_load=88)
        bd = compute_breakdown(cur, 30)
    assert bd["kind"] == "running" and bd["distance_km"] == 5.0
    assert bd["pace_str"] == "5:00" and bd["pace_min_per_km"] == 5.0
    assert (bd["avg_hr"], bd["max_hr"], bd["cadence_spm"], bd["elevation_gain_m"]) == (160.0, 178.0, 172.0, 40.0)
    assert bd["hr_zone_min"]["z3"] == 10.0 and bd["aerobic_te"] == 3.4 and bd["training_load"] == 88.0
    assert bd["vs_previous"] is None  # a run is read by itself, not against older runs
    assert "laps" not in bd  # no FIT file for this activity: breakdown stays without laps


def test_running_with_fit_laps_in_breakdown(env, monkeypatch):
    from src.coach import debriefs, run_laps
    from src.coach.debriefs import compute_breakdown
    from src.nutrition import db

    fake = {"laps": [{"n": 1}], "slowdowns": [], "fastest_lap": None, "slowest_lap": None}
    monkeypatch.setattr(run_laps, "run_laps_for_activity", lambda aid: fake)
    with db.cursor() as cur:
        add_activity(cur, 31, 1, "running", dur=1500, dist=5000, hr=160)
        bd = compute_breakdown(cur, 31)
    assert bd["laps"] == [{"n": 1}] and bd["vs_previous"] is None
    assert debriefs.BREAKDOWN_VERSION >= 2


def test_swim_pace_and_stroke_flag_and_other_types(env):
    from src.coach.debriefs import compute_breakdown
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 6, "lap_swimming", dur=1800, dist=1000, hr=130)
        add_activity(cur, 2, 1, "lap_swimming", dur=1700, dist=1000, hr=128)
        add_activity(cur, 3, 1, "basketball", dur=2400, hr=140, max_hr=170, calories=300)
        bd, other = compute_breakdown(cur, 2), compute_breakdown(cur, 3)
        with pytest.raises(LookupError):
            compute_breakdown(cur, 404)
    assert bd["kind"] == "swim" and bd["pace_per_100m_str"] == "2:50" and bd["stroke_split_from_owner"] is True
    assert bd["vs_previous"]["pace_delta_sec_per_100m"] == -10.0 and bd["distance_m"] == 1000.0
    assert other["kind"] == "other" and other["max_hr"] == 170.0 and other["calories"] == 300.0
    assert other["duration_min"] == 40.0 and other["start_time"]


def test_create_pending_window_skip_types_idempotent(env, monkeypatch):
    from src.coach.debriefs import BREAKDOWN_VERSION, create_pending
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 1, "running", dur=1500, dist=5000)
        add_activity(cur, 2, 5, "running", dur=1500, dist=5000)  # outside the 3-day window
        add_activity(cur, 3, 1, "walking")  # default skip type
        add_activity(cur, 4, 2, "pilates")
        assert create_pending(cur, since_days=3) == 2
        assert create_pending(cur, since_days=3) == 0  # idempotent
        cur.execute("SELECT activity_id, status, breakdown_version FROM workout_debriefs ORDER BY activity_id")
        assert [(r["activity_id"], r["status"], r["breakdown_version"]) for r in cur.fetchall()] == [
            (1, "pending", BREAKDOWN_VERSION), (4, "pending", BREAKDOWN_VERSION)]
        assert create_pending(cur, since_days=10) == 1  # the older run shows up with a wider window
        cur.execute("DELETE FROM workout_debriefs")
        monkeypatch.setenv("DEBRIEF_SKIP_TYPES", "walking, Pilates")
        assert create_pending(cur, since_days=3) == 1
        cur.execute("DELETE FROM workout_debriefs")
        monkeypatch.setenv("DEBRIEF_SKIP_TYPES", "")
        assert create_pending(cur, since_days=3) == 3


def test_create_pending_skips_short_activities(env, monkeypatch):
    """A 9-minute morning ski routine (HIIT) gets no debrief; DEBRIEF_MIN_MINUTES moves the bar."""
    from src.coach.debriefs import create_pending
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 1, "hiit", dur=540)
        add_activity(cur, 2, 1, "running", dur=1500, dist=5000)
        assert create_pending(cur, since_days=3) == 1
        cur.execute("SELECT activity_id FROM workout_debriefs")
        assert [r["activity_id"] for r in cur.fetchall()] == [2]
        monkeypatch.setenv("DEBRIEF_MIN_MINUTES", "0")
        assert create_pending(cur, since_days=3) == 1


def test_create_pending_respects_start_date(env, monkeypatch):
    from src.coach.debriefs import create_pending
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 1, "running", dur=1500, dist=5000)
        add_activity(cur, 2, 2, "running", dur=1500, dist=5000)
        monkeypatch.setenv("DEBRIEF_START_DATE", (today(cur) - timedelta(days=1)).isoformat())
        assert create_pending(cur, since_days=5) == 1
        monkeypatch.setenv("DEBRIEF_START_DATE", "garbage")  # ignored, only the window applies
        assert create_pending(cur, since_days=5) == 1


def _make_debrief(activity_id, typ):
    from src.coach.debriefs import create_pending
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, activity_id, 1, typ, dur=1700, dist=1000 if "swim" in typ else 5000)
        create_pending(cur)
        cur.execute("SELECT id FROM workout_debriefs WHERE activity_id=%s", (activity_id,))
        return cur.fetchone()["id"]


GOOD = {"feeling": 4, "rpe": 7, "enjoyment": 3, "pain_notes": "left shoulder twinge", "notes": "tired"}


@pytest.mark.parametrize("patch", [
    {"feeling": 6}, {"feeling": 0}, {"rpe": 11}, {"rpe": 0}, {"enjoyment": 6},
    {"swim_strokes": {"freestyle": 50, "breaststroke": 20}},   # sums to 70
    {"swim_strokes": {"freestyle": 100, "crawl": 0}},          # unknown stroke
])
def test_answer_validation(client, patch):
    did = _make_debrief(1, "lap_swimming")
    assert client.post(f"/api/v1/debriefs/{did}/answer", json={**GOOD, **patch}).status_code == 422


def test_answer_missing_required_and_non_swim_strokes(client):
    did = _make_debrief(1, "running")
    bad = {k: v for k, v in GOOD.items() if k != "enjoyment"}
    assert client.post(f"/api/v1/debriefs/{did}/answer", json=bad).status_code == 422
    r = client.post(f"/api/v1/debriefs/{did}/answer", json={**GOOD, "swim_strokes": {"freestyle": 100}})
    assert r.status_code == 422
    assert client.post("/api/v1/debriefs/999/answer", json=GOOD).status_code == 404


def test_routes_flow(client):
    did = _make_debrief(1, "lap_swimming")
    r = client.get("/api/v1/debriefs")
    assert r.status_code == 200 and r.json()["count"] == 1 and r.json()["debriefs"][0]["status"] == "pending"
    d = client.get(f"/api/v1/debriefs/{did}").json()
    assert d["activity_name"] == "Synthetic" and d["activity_type"] == "lap_swimming" and d["activity_date"]
    assert d["breakdown"]["kind"] == "swim"
    r = client.post(f"/api/v1/debriefs/{did}/answer",
                    json={**GOOD, "swim_strokes": {"freestyle": 70, "breaststroke": 30.5}})  # 100.5 within +-1
    assert r.status_code == 200
    a = r.json()
    assert a["status"] == "answered" and a["answered_at"] and a["rpe"] == 7 and a["swim_strokes"]["freestyle"] == 70
    assert a["pain_notes"] == "left shoulder twinge"
    assert client.get("/api/v1/debriefs?status=pending").json()["count"] == 0
    assert client.get("/api/v1/debriefs?status=answered").json()["count"] == 1
    assert client.get("/api/v1/debriefs?status=all&limit=1").json()["count"] == 1
    assert client.get("/api/v1/debriefs?status=bogus").status_code == 422
    assert client.post(f"/api/v1/debriefs/{did}/skip").status_code == 409  # already answered
    assert client.post(f"/api/v1/debriefs/{did}/recompute").json()["breakdown"]["kind"] == "swim"
    assert client.get("/api/v1/debriefs/999").status_code == 404

    did2 = _make_debrief(2, "running")
    s = client.post(f"/api/v1/debriefs/{did2}/skip").json()
    assert s["status"] == "skipped"
    assert client.get("/api/v1/debriefs?status=skipped").json()["count"] == 1
    # skipped can still be answered later
    assert client.post(f"/api/v1/debriefs/{did2}/answer", json=GOOD).json()["status"] == "answered"


def test_scan_route(client):
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 1, 1, "running", dur=1500, dist=5000)
    r = client.post("/api/v1/debriefs/scan").json()
    assert (r["created"], r["refreshed"], r["linked"]) == (1, 0, 0)
    r = client.post("/api/v1/debriefs/scan?days=7").json()
    assert (r["created"], r["refreshed"]) == (0, 0)


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, fail_on=None):
        self.prompts, self.systems, self.fail_on = [], [], fail_on

    def complete(self, prompt, system):
        self.prompts.append(prompt)
        self.systems.append(system)
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("boom")
        return "  ```\nהערה קצרה\n```  "


def test_write_coach_notes_with_fake_backend(client):
    from src.coach.debrief_agent import SYSTEM_PROMPT, write_coach_notes
    from src.nutrition import db

    d1 = _make_debrief(1, "running")
    d2 = _make_debrief(2, "running")  # stays pending: no note
    client.post(f"/api/v1/debriefs/{d1}/answer", json=GOOD)
    fb = FakeBackend()
    assert write_coach_notes(fb) == {"found": 1, "written": 1, "failed": 0}
    assert len(fb.prompts) == 1
    p = fb.prompts[0]
    assert '"pace_str": "' in p and "left shoulder twinge" in p and '"rpe_1_to_10": 7' in p
    assert "Hebrew" in SYSTEM_PROMPT and "120" in SYSTEM_PROMPT and "medical" in SYSTEM_PROMPT
    row = client.get(f"/api/v1/debriefs/{d1}").json()
    assert row["coach_note"] == "הערה קצרה" and row["coach_note_model"] == "fake-model" and row["coach_note_at"]
    assert client.get(f"/api/v1/debriefs/{d2}").json()["coach_note"] is None
    assert write_coach_notes(fb)["found"] == 0  # nothing left
    # re-answering clears the note, which is then rewritten
    client.post(f"/api/v1/debriefs/{d1}/answer", json={**GOOD, "feeling": 2})
    assert client.get(f"/api/v1/debriefs/{d1}").json()["coach_note"] is None
    assert write_coach_notes(fb)["written"] == 1


def test_write_coach_notes_failure_is_isolated_and_fit_is_flagged(client):
    from src.coach.debrief_agent import write_coach_notes
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 7, 1, "strength_training")
        add_fit(cur, 7, [(None, "bench_press", 5, 20, 110, 60)])
    from src.coach.debriefs import create_pending
    with db.cursor() as cur:
        create_pending(cur)
        cur.execute("SELECT id FROM workout_debriefs")
        did = cur.fetchone()["id"]
    client.post(f"/api/v1/debriefs/{did}/answer", json=GOOD)
    bad = FakeBackend(fail_on="PRE-EDIT")
    assert write_coach_notes(bad) == {"found": 1, "written": 0, "failed": 1}
    assert "PRE-EDIT" in bad.prompts[0]
    assert client.get(f"/api/v1/debriefs/{did}").json()["coach_note"] is None


def test_cli_command_has_no_tools_and_no_bypass():
    from src.coach.debrief_agent import ClaudeCliTextBackend

    cmd = ClaudeCliTextBackend(binary="claude", model="sonnet").command("sys")
    assert "--dangerously-skip-permissions" not in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--model") + 1] == "sonnet"


def test_schema_statements_split_cleanly():
    from src.coach.debrief_schema import DEBRIEF_SCHEMA_SQL

    stmts = [s.strip() for s in DEBRIEF_SCHEMA_SQL.split(";") if s.strip()]
    assert len(stmts) == 2 and stmts[0].startswith("CREATE TABLE IF NOT EXISTS workout_debriefs")


def test_refresh_stale_recomputes_old_versions_only(env):
    from src.coach.debriefs import BREAKDOWN_VERSION, create_pending, refresh_stale
    from src.nutrition import db

    with db.cursor() as cur:
        add_activity(cur, 41, 1, "running", dur=1500, dist=5000)
        add_activity(cur, 42, 1, "running", dur=1500, dist=5000)
        create_pending(cur, since_days=3)
        cur.execute("UPDATE workout_debriefs SET breakdown_version = 1 WHERE activity_id = 41")
        assert refresh_stale(cur) == 1
        cur.execute("SELECT breakdown_version FROM workout_debriefs WHERE activity_id = 41")
        assert cur.fetchone()["breakdown_version"] == BREAKDOWN_VERSION
        assert refresh_stale(cur) == 0
