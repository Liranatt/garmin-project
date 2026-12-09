"""Meal logging: upload grouping/dedupe, edits, analyzer plumbing, totals.

Uses an isolated temporary Postgres schema (skipped when no DB is reachable), synthetic Pillow
images with fake EXIF times, and a mocked Claude CLI / fake backend.  No real data anywhere.
"""
import io
import json
import os
import random
import subprocess
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image

from src.nutrition import analyzer, images, runner, store
from src.nutrition.analyzer import AnalysisError, ClaudeCliBackend, parse_analysis

BASE = datetime(2030, 5, 17, 12, 0, 0)


def make_img(taken: datetime | None, seed: int = 0, fmt="JPEG", size=(64, 48)) -> bytes:
    rnd = random.Random(seed)
    img = Image.new("RGB", size)
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(size[0] * size[1])])
    buf = io.BytesIO()
    if taken is not None and fmt == "JPEG":
        exif = Image.Exif()
        exif[0x8769] = {0x9003: taken.strftime("%Y:%m:%d %H:%M:%S")}
        img.save(buf, fmt, exif=exif)
    else:
        img.save(buf, fmt)
    return buf.getvalue()


# ---- pure unit tests (no DB) -----------------------------------------------------------------

def test_exif_time_read_and_fallback():
    ing = images.read_image(make_img(BASE, 1))
    assert ing.taken_at.replace(tzinfo=None) == BASE
    now = datetime(2031, 1, 1, 8, 0)
    ing2 = images.read_image(make_img(None, 2), now=now)
    assert ing2.taken_at.replace(tzinfo=None) == now
    with pytest.raises(ValueError):
        images.read_image(b"not an image")


def test_group_by_gap_boundaries():
    mk = lambda mins, s: images.read_image(make_img(BASE + timedelta(minutes=mins), s))  # noqa: E731
    groups = store.group_by_gap([mk(0, 1), mk(20, 2), mk(41, 3), mk(100, 4)])
    assert [len(g) for g in groups] == [2, 1, 1]  # 20 min gap joins, 21 splits


def test_parse_analysis_validation():
    ok = parse_analysis('```json\n{"meal_type":"lunch","items":[{"name":"rice","kcal":200,"confidence":0.8,'
                        '"source":"label"}],"clarifying_question":"  "}\n```')
    assert ok.items[0].locked is True  # label => locked
    assert ok.clarifying_question is None
    for bad in ("nothing", '{"items":[{"name":"x","kcal":-1,"confidence":0.5}]}',
                '{"items":[{"name":"x","kcal":1,"confidence":1.5}]}', '{"meal_type":"brunch"}'):
        with pytest.raises(ValueError):
            parse_analysis(bad)


GOOD = json.dumps({
    "meal_type": "dinner",
    "items": [
        {"name": "item a", "grams": 100, "kcal": 200, "protein_g": 10, "carbs_g": 20, "fat_g": 8,
         "fiber_g": 2, "confidence": 0.7, "source": "estimate", "notes": "plate ref"},
        {"name": "item b", "grams": 20, "kcal": 180, "protein_g": 0, "carbs_g": 0, "fat_g": 20,
         "fiber_g": 0, "confidence": 1, "source": "weighed", "locked": True},
    ],
    "clarifying_question": "how much oil?",
})


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, system, photo_dir):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_analyze_meal_retries_once_on_bad_json(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"x")
    be = FakeBackend(["sorry, here is some prose", GOOD])
    res = analyzer.analyze_meal(be, [p], caption="200g rice")
    assert len(res.items) == 2 and len(be.prompts) == 2
    assert "rejected" in be.prompts[1] and "rejected" not in be.prompts[0]
    assert "200g rice" in be.prompts[0] and str(p) in be.prompts[0]
    with pytest.raises(AnalysisError):
        analyzer.analyze_meal(FakeBackend(["bad", "still bad"]), [p])


def test_cli_backend_command_and_envelope(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        env = {"type": "result", "is_error": False, "result": GOOD, "total_cost_usd": 0.01}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(env), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("MEAL_MODEL", "sonnet")
    be = ClaudeCliBackend(binary="claude")
    assert be.complete("PROMPT", "SYS", tmp_path) == GOOD
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"] and "--dangerously-skip-permissions" not in cmd
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert cmd[cmd.index("--tools") + 1] == "Read" and cmd[cmd.index("--allowedTools") + 1] == "Read"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--add-dir") + 1] == str(tmp_path)
    assert seen["kw"]["input"] == "PROMPT"

    def fail_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, json.dumps({"is_error": True, "result": "boom"}), "")

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(analyzer.BackendError):
        be.complete("p", "s", tmp_path)


# ---- DB-backed tests -------------------------------------------------------------------------

@pytest.fixture()
def env(tmp_path, monkeypatch):
    from dotenv import load_dotenv

    load_dotenv()
    from src import db_utils

    if not db_utils.get_conn_str():
        pytest.skip("no database configured")
    schema = f"nutri_test_{uuid.uuid4().hex[:8]}"
    try:
        conn = db_utils.connect()
    except Exception:
        pytest.skip("database not reachable")
    conn.autocommit = True
    conn.cursor().execute(f"CREATE SCHEMA {schema}")
    monkeypatch.setenv("NUTRITION_DB_SCHEMA", schema)
    monkeypatch.setenv("PHOTOS_DIR", str(tmp_path / "photos"))
    monkeypatch.setenv("MEAL_TZ", "UTC")
    from src.base_schema import ensure_nutrition_schema
    from src.nutrition import db

    with db.cursor() as cur:
        ensure_nutrition_schema(cur)
        ensure_nutrition_schema(cur)  # idempotent
    yield schema
    conn.cursor().execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()


@pytest.fixture()
def client(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routes.meals import router

    try:  # see src/api.py: native telemetry hooks break with some opentelemetry versions
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def upload(client, shots):
    """shots: [(minutes_offset, seed, caption)]"""
    files = [("files[]", (f"p{i}.jpg", make_img(BASE + timedelta(minutes=m), s), "image/jpeg"))
             for i, (m, s, _) in enumerate(shots)]
    data = {"captions[]": [c for _, _, c in shots]}
    return client.post("/api/v1/meals/upload", files=files, data=data)


def test_upload_groups_dedupes_and_stores(client, tmp_path):
    r = upload(client, [(0, 1, "200g rice"), (12, 2, ""), (90, 3, "2 tbsp olive oil"), (95, 4, "salad")])
    assert r.status_code == 200, r.text
    meals = r.json()["meals"]
    assert len(meals) == 2
    first, second = sorted(meals, key=lambda m: m["eaten_at"])
    assert len(first["photos"]) == 2 and first["caption"] == "200g rice"
    assert second["caption"] == "2 tbsp olive oil; salad" and second["status"] == "pending"
    assert first["eaten_at"].startswith("2030-05-17T12:00")
    # storage layout: original + analysis jpeg
    day_dir = tmp_path / "photos" / "2030" / "05" / "17"
    names = sorted(p.name for p in day_dir.iterdir())
    assert sum(n.endswith(".analysis.jpg") for n in names) == 4 and len(names) == 8
    with Image.open(next(day_dir.glob("*.analysis.jpg"))) as im:
        assert max(im.size) <= images.ANALYSIS_MAX_PX
    # re-upload is a no-op
    r2 = upload(client, [(0, 1, "200g rice"), (12, 2, "")]).json()
    assert r2["meals"] == [] and r2["duplicates"] == 2 and r2["added_photos"] == 0
    assert len(client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()["meals"]) == 2
    # photo endpoints
    pid = first["photos"][0]["id"]
    assert client.get(f"/api/v1/meals/photo/{pid}?size=thumb").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/v1/meals/photo/{pid}?size=full").status_code == 200
    assert client.get("/api/v1/meals/photo/99999").status_code == 404


def test_non_image_skipped_and_late_photo_joins_pending_meal(client):
    r = client.post("/api/v1/meals/upload", files=[
        ("files[]", ("a.jpg", make_img(BASE, 11), "image/jpeg")),
        ("files[]", ("b.txt", b"hello", "text/plain"))])
    j = r.json()
    assert len(j["meals"]) == 1 and j["skipped"][0]["file"] == "b.txt"
    r = client.post("/api/v1/meals/upload", files=[("files[]", ("c.jpg", make_img(BASE + timedelta(minutes=15), 12), "image/jpeg"))])
    m = r.json()["meals"]
    assert len(m) == 1 and m[0]["id"] == j["meals"][0]["id"] and len(m[0]["photos"]) == 2


def seed_estimated(client):
    mid = upload(client, [(0, 21, "")]).json()["meals"][0]["id"]
    runner.analyze_pending(FakeBackend([GOOD]))
    return mid


def test_analyzer_persists_items_and_is_idempotent(client):
    mid = seed_estimated(client)
    m = client.get(f"/api/v1/meals/{mid}").json()
    assert m["status"] == "estimated" and m["meal_type"] == "dinner" and m["model"] == "fake-model"
    assert [i["name"] for i in m["items"]] == ["item a", "item b"]
    assert m["items"][1]["locked"] is True and m["items"][1]["source"] == "weighed"
    assert m["needs_answer"] is True and m["totals"]["kcal"] == 380
    be = FakeBackend([])
    res = runner.analyze_pending(be)  # nothing pending -> backend never called
    assert res["estimated"] == 0 and res["failed"] == 0


def test_per_meal_failure_marks_failed_and_continues(client):
    upload(client, [(0, 31, ""), (120, 32, ""), (240, 33, "")])
    res = runner.analyze_pending(FakeBackend([GOOD, analyzer.BackendError("cli exploded"), GOOD]))
    assert res["estimated"] == 2 and res["failed"] == 1
    meals = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()["meals"]
    failed = [m for m in meals if m["status"] == "failed"]
    assert len(failed) == 1 and "cli exploded" in failed[0]["error"]
    # reanalyze puts it back to pending and it succeeds
    client.post(f"/api/v1/meals/{failed[0]['id']}/reanalyze")
    assert runner.analyze_pending(FakeBackend([GOOD]))["estimated"] == 1


def test_each_photo_keeps_its_caption_and_the_analyzer_gets_them_in_order(client):
    from src.nutrition import db

    mid = upload(client, [(0, 31, "2 eggs, a can of tuna"), (1, 32, ""), (2, 33, "the juice's values")]).json()["meals"][0]["id"]
    with db.cursor() as cur:
        cur.execute("SELECT caption FROM meal_photos WHERE meal_id = %s ORDER BY taken_at, id", (mid,))
        assert [r["caption"] for r in cur.fetchall()] == ["2 eggs, a can of tuna", None, "the juice's values"]
    be = FakeBackend([GOOD])
    runner.analyze_pending(be)
    p = be.prompts[0]
    i1, i2, i3 = p.index("Photo 1: "), p.index("Photo 2: "), p.index("Photo 3: ")
    assert i1 < p.index('Caption: "2 eggs, a can of tuna"') < i2 < p.index("Caption: (none)") < i3 < p.index('Caption: "the juice\'s values"')
    assert "caption for the whole meal" not in p  # the meal caption is only the photo captions joined


def test_caption_is_source_of_truth_in_prompt():
    p = analyzer.build_prompt(["/x/a.jpg"], caption="2 slices cottage-cheese bread")
    assert '"2 slices cottage-cheese bread"' in p and "SOURCE OF TRUTH" in p and "never replace a captioned food" in p
    assert "Add nothing the owner did not write" in p and "in Hebrew" in p
    assert "hidden calories" not in p.lower()
    # an amount in the caption is that food's amount, not the meal's; the other foods are sized from the photo
    assert "belongs only to the food it is written next to" in p and "never to the whole meal" in p
    assert "even in a caption that gives another food's amount, is sized from the photo" in p
    assert "SOURCE OF TRUTH" not in analyzer.build_prompt(["/x/a.jpg"])
    # a meal caption the owner wrote on top of the photo captions is kept as its own line
    p = analyzer.build_prompt(["/x/a.jpg", "/x/b.jpg"], caption="a; b; and a coffee", photo_captions=["a", "b"])
    assert 'caption for the whole meal: "a; b; and a coffee"' in p
    # labels: row/column reading, mg rows, the owner's number wins after a re-read
    for q in (p, analyzer.build_prompt(["/x/a.jpg"])):
        assert "row by row" in q and "mg" in q and "use the owner's number" in q
    known = [{"name": "house bread", "kcal": 240.0, "protein_g": 12.0}]
    p = analyzer.build_prompt(["/x/a.jpg"], known_foods=known)
    assert "per 100 g" in p and '"house bread"' in p and "240.0" in p
    assert "corrected in earlier meals" not in analyzer.build_prompt(["/x/a.jpg"])


def test_owner_corrections_carry_into_later_analyses(client):
    """A food the owner corrected once (e.g. a home recipe) reaches the prompt of later meals, per 100 g."""
    upload(client, [(0, 41, "house bread"), (180, 42, "house bread again")])
    runner.analyze_pending(FakeBackend([GOOD, GOOD]))
    day = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()["meals"]
    first, second = sorted(day, key=lambda m: m["eaten_at"])
    a = next(i for i in first["items"] if i["name"] == "item a")
    client.patch(f"/api/v1/meals/{first['id']}/items/{a['id']}",
                 json={"name": "לחם קוטג' של אמא", "grams": 80, "kcal": 200, "protein_g": 10})
    client.post(f"/api/v1/meals/{second['id']}/reanalyze")
    be = FakeBackend([GOOD])
    assert runner.analyze_pending(be)["estimated"] == 1
    prompt = be.prompts[0]
    assert "corrected in earlier meals" in prompt
    known = json.loads(prompt.split("keep the owner's name for it:\n", 1)[1].split("\n", 1)[0])
    bread = next(k for k in known if k["name"] == "לחם קוטג' של אמא")
    assert bread["kcal"] == 250.0 and bread["protein_g"] == 12.5
    # the meal's own items never count as "known": only other meals' corrections
    assert all(k["name"] != "item b" for k in known)


def test_item_edit_locks_rescales_and_audits(client, env):
    mid = seed_estimated(client)
    a = client.get(f"/api/v1/meals/{mid}").json()["items"][0]
    r = client.patch(f"/api/v1/meals/{mid}/items/{a['id']}", json={"grams": 150})
    assert r.status_code == 200
    it = r.json()
    assert it["locked"] and it["source"] == "user_edit" and it["grams"] == 150
    assert it["kcal"] == 300 and it["protein_g"] == 15 and it["carbs_g"] == 30 and it["fat_g"] == 12
    # explicit macro edit: no rescale
    it = client.patch(f"/api/v1/meals/{mid}/items/{a['id']}", json={"grams": 160, "kcal": 301}).json()
    assert it["kcal"] == 301 and it["protein_g"] == 15
    assert client.patch(f"/api/v1/meals/{mid}/items/{a['id']}", json={}).status_code == 400
    assert client.patch(f"/api/v1/meals/{mid}/items/99999", json={"grams": 1}).status_code == 404
    from src.nutrition import db

    with db.cursor() as cur:
        cur.execute("SELECT field, old, new FROM meal_item_edits WHERE item_id = %s", (a["id"],))
        edits = {(r["field"], r["old"], r["new"]) for r in cur.fetchall()}
    assert ("grams", "100.0", "150.0") in edits and ("kcal", "200.0", "300.0") in edits
    assert ("locked", "False", "True") in edits
    assert client.get(f"/api/v1/meals/{mid}").json()["status"] == "confirmed"


def test_add_delete_item_and_meal_patch(client):
    mid = seed_estimated(client)
    r = client.post(f"/api/v1/meals/{mid}/items", json={"name": "olive oil", "grams": 27, "kcal": 240, "fat_g": 27})
    assert r.status_code == 201 and r.json()["locked"] and r.json()["source"] == "user_edit"
    iid = r.json()["id"]
    assert client.delete(f"/api/v1/meals/{mid}/items/{iid}").status_code == 200
    assert client.delete(f"/api/v1/meals/{mid}/items/{iid}").status_code == 404
    m = client.patch(f"/api/v1/meals/{mid}", json={"meal_type": "snack", "caption": "x",
                                                   "eaten_at": "2030-05-18T08:30:00"}).json()
    assert m["meal_type"] == "snack" and m["caption"] == "x" and m["eaten_at"].startswith("2030-05-18T08:30")
    assert client.patch(f"/api/v1/meals/{mid}", json={"meal_type": "brunch"}).status_code == 422
    assert client.patch("/api/v1/meals/99999", json={"caption": "x"}).status_code == 404


def test_answer_reanalysis_keeps_locked_items(client):
    mid = seed_estimated(client)
    a = client.get(f"/api/v1/meals/{mid}").json()["items"][0]
    client.patch(f"/api/v1/meals/{mid}/items/{a['id']}", json={"name": "my item a"})  # locks a
    r = client.post(f"/api/v1/meals/{mid}/answer", json={"answer": "1 tbsp"})
    assert r.json()["status"] == "pending" and r.json()["answer"] == "1 tbsp"
    new = json.dumps({"meal_type": "dinner", "clarifying_question": "again?", "items": [
        {"name": "oil", "grams": 14, "kcal": 120, "fat_g": 14, "confidence": 0.9}]})
    be = FakeBackend([new])
    runner.analyze_pending(be)
    assert "my item a" in be.prompts[0] and "1 tbsp" in be.prompts[0]  # locked items + answer sent
    m = client.get(f"/api/v1/meals/{mid}").json()
    names = sorted(i["name"] for i in m["items"])
    assert names == ["item b", "my item a", "oil"]  # unlocked 'item a' replaced, locked kept
    assert m["clarifying_question"] == "how much oil?" and m["needs_answer"] is False  # no 2nd question
    assert m["status"] == "estimated"


def test_day_and_summary_totals_and_checkin_profile(client):
    seed_estimated(client)
    d = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()
    assert d["totals"]["kcal"] == 380 and d["totals"]["protein_g"] == 10
    assert d["locked_kcal_share"] == round(180 / 380, 3)
    assert len(d["open_questions"]) == 1 and d["meals"][0]["totals"]["fat_g"] == 28
    empty = client.get("/api/v1/nutrition/day", params={"date": "2030-05-20"}).json()
    assert empty["meals"] == [] and empty["totals"]["kcal"] == 0 and empty["locked_kcal_share"] is None

    # profile + check-in
    assert client.get("/api/v1/profile").json()["height_cm"] is None
    p = client.put("/api/v1/profile", json={"height_cm": 180, "protein_target_g": 150}).json()
    assert p["protein_target_g"] == 150
    c = client.post("/api/v1/checkin", json={"date": "2030-05-17", "water_ml": 2500, "sleep_quality": 4}).json()
    assert c["water_ml"] == 2500
    c = client.post("/api/v1/checkin", json={"date": "2030-05-17", "waist_cm": 80}).json()  # partial update
    assert c["water_ml"] == 2500 and c["waist_cm"] == 80
    assert client.post("/api/v1/checkin", json={"date": "2030-05-17", "sleep_quality": 9}).status_code == 422
    assert client.get("/api/v1/checkin", params={"date": "2030-05-17"}).json()["sleep_quality"] == 4
    assert client.get("/api/v1/checkin", params={"date": "2030-05-01"}).json()["water_ml"] is None
    d = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()
    assert d["checkin"]["waist_cm"] == 80

    s = client.get("/api/v1/nutrition/summary", params={"days": 14}).json()
    assert len(s["days"]) == 14 and s["targets"]["protein_target_g"] == 150
    assert s["days_logged"] == 0  # 2030 is in the future relative to the window


def test_summary_aggregates_recent_days(client):
    yday = datetime.now(timezone.utc).replace(tzinfo=None).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)
    client.post("/api/v1/meals/upload", files=[("files[]", ("a.jpg", make_img(yday, 41), "image/jpeg"))])
    runner.analyze_pending(FakeBackend([GOOD]))
    client.post("/api/v1/checkin", json={"date": yday.date().isoformat(), "water_ml": 2000})
    s = client.get("/api/v1/nutrition/summary", params={"days": 7}).json()
    logged = [d for d in s["days"] if d["kcal"]]
    assert len(s["days"]) == 7 and len(logged) == 1 and s["days_logged"] == 1
    d = logged[0]
    assert d["kcal"] == 380 and d["protein_g"] == 10 and d["meals"] == 1 and d["water_ml"] == 2000
    assert d["locked_kcal_share"] == round(180 / 380, 3) and s["averages"]["kcal"] == 380


def _wait_idle(client, timeout=10):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/v1/meals/analyze-status").json()
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("analysis did not finish")


def test_analyze_pending_endpoint_runs_in_background_and_reports(client, monkeypatch):
    import threading

    from src.routes import meals as meals_route

    upload(client, [(0, 11, "rice")])
    gate = threading.Event()

    def fake(backend=None):
        gate.wait(5)
        return {"estimated": 1, "failed": 0, "meal_ids": []}

    monkeypatch.setattr(meals_route.runner, "analyze_pending", fake)
    monkeypatch.setattr(meals_route.analyzer, "cli_available", lambda binary=None: True)
    r = client.post("/api/v1/meals/analyze-pending")
    assert r.status_code == 202
    body = r.json()
    assert body["running"] is True and body["run_id"] and body["pending"] == 1
    # a second call while running joins the active run instead of starting another
    r2 = client.post("/api/v1/meals/analyze-pending")
    assert r2.status_code == 202 and r2.json()["already_running"] is True and r2.json()["run_id"] == body["run_id"]
    st = client.get("/api/v1/meals/analyze-status").json()
    assert st["running"] is True and st["processed"] == 0
    gate.set()
    st = _wait_idle(client)
    assert st["run_id"] == body["run_id"] and st["estimated"] == 1 and st["processed"] == 1
    assert st["failed"] == 0 and st["last_error"] is None and st["finished_at"]
    # lock released: a new run can start
    assert client.post("/api/v1/meals/analyze-pending").status_code == 202
    _wait_idle(client)


def test_analyze_pending_records_error_and_releases_lock(client, monkeypatch):
    from src.routes import meals as meals_route

    def boom(backend=None):
        raise RuntimeError("claude CLI missing")

    monkeypatch.setattr(meals_route.runner, "analyze_pending", boom)
    monkeypatch.setattr(meals_route.analyzer, "cli_available", lambda binary=None: True)
    assert client.post("/api/v1/meals/analyze-pending").status_code == 202
    st = _wait_idle(client)
    assert "claude CLI missing" in st["last_error"] and st["processed"] == 0
    assert not meals_route._run_lock.locked()


def test_analyze_pending_without_cli_defers_to_the_meal_check_job(client, monkeypatch):
    """The server's api container has no Claude CLI: the meal must stay pending (not 'failed') for the job."""
    from src.routes import meals as meals_route

    def never(backend=None):
        raise AssertionError("must not analyze in-process without the CLI")

    mid = upload(client, [(0, 11, "rice")]).json()["meals"][0]["id"]
    monkeypatch.setattr(meals_route.runner, "analyze_pending", never)
    monkeypatch.setattr(meals_route.analyzer, "cli_available", lambda binary=None: False)
    r = client.post("/api/v1/meals/analyze-pending")
    assert r.status_code == 202
    assert r.json() == {"running": False, "deferred": True, "pending": 1}
    assert client.get("/api/v1/meals/analyze-status").json()["deferred"] is True
    assert not meals_route._run_lock.locked()
    assert client.get(f"/api/v1/meals/{mid}").json()["status"] == "pending"


def test_cli_available(tmp_path, monkeypatch):
    from src.nutrition import analyzer

    monkeypatch.setenv("CLAUDE_BIN", str(tmp_path / "missing-claude"))
    assert analyzer.cli_available() is False
    exe = tmp_path / "claude-bin"
    exe.write_text("")
    assert analyzer.cli_available(str(exe)) is True


# ---- text-only meals -------------------------------------------------------------------------

def test_text_only_prompt_and_system_prompt():
    p = analyzer.build_prompt([], caption="2 eggs and toast")
    assert '"2 eggs and toast"' in p and "no photos" in p and "SOURCE OF TRUTH" in p
    assert "Read each one" not in p and "Photos (" not in p and "- /" not in p
    assert "belongs only to the food it is written next to" in p and "gets a typical serving" in p
    assert "Output schema" in p
    assert "photo" not in analyzer.SYSTEM_PROMPT_TEXT.replace("no photos", "")


def test_analyze_meal_text_only(tmp_path):
    class Spy(FakeBackend):
        def complete(self, prompt, system, photo_dir):
            self.systems = getattr(self, "systems", []) + [(system, photo_dir)]
            return super().complete(prompt, system, photo_dir)

    be = Spy([GOOD])
    res = analyzer.analyze_meal(be, [], caption="200g rice")
    assert len(res.items) == 2 and "200g rice" in be.prompts[0] and "no photos" in be.prompts[0]
    assert be.systems[0][0] == analyzer.SYSTEM_PROMPT_TEXT and be.systems[0][1].exists()
    with pytest.raises(AnalysisError):
        analyzer.analyze_meal(FakeBackend([GOOD]), [], caption="  ")
    with pytest.raises(AnalysisError):
        analyzer.analyze_meal(FakeBackend([GOOD]), [])


def test_text_meal_endpoint(client):
    r = client.post("/api/v1/meals/text", json={"caption": "  oatmeal with milk ", "eaten_at": "2030-03-03T08:30:00"})
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["status"] == "pending" and m["caption"] == "oatmeal with milk"
    assert m["photos"] == [] and m["items"] == []
    assert datetime.fromisoformat(m["eaten_at"]) == datetime(2030, 3, 3, 8, 30, tzinfo=timezone.utc)  # MEAL_TZ=UTC
    r = client.post("/api/v1/meals/text", json={"caption": "tea", "eaten_at": "2030-03-03T10:00:00+02:00"})
    assert datetime.fromisoformat(r.json()["eaten_at"]) == datetime(2030, 3, 3, 8, 0, tzinfo=timezone.utc)
    r = client.post("/api/v1/meals/text", json={"caption": "snack"})
    assert r.status_code == 201 and r.json()["eaten_at"]
    for bad in ({"caption": ""}, {"caption": "   "}, {"caption": "x" * 501}, {}):
        assert client.post("/api/v1/meals/text", json=bad).status_code == 422


def test_text_meal_is_analyzed_and_reanalyzable(client):
    mid = client.post("/api/v1/meals/text", json={"caption": "200g rice"}).json()["id"]
    be = FakeBackend([GOOD, GOOD])
    assert runner.analyze_pending(be)["estimated"] == 1
    assert "200g rice" in be.prompts[0] and "no photos" in be.prompts[0]
    assert len(client.get(f"/api/v1/meals/{mid}").json()["items"]) == 2
    assert client.post(f"/api/v1/meals/{mid}/reanalyze").status_code in (200, 202)
    assert runner.analyze_pending(be)["estimated"] == 1
