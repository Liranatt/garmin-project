"""The food list: CRUD, combos, logging without a photo or a model, and the analyzer's known foods.

Synthetic foods only; uses the isolated schema fixtures from test_nutrition."""
import json

import pytest

from src.nutrition import runner
from tests.test_nutrition import GOOD, FakeBackend, env, upload  # noqa: F401 (env is a fixture)


@pytest.fixture()
def client(env):  # noqa: F811
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routes import foods, meals

    try:  # see src/api.py
        app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    except TypeError:
        app = FastAPI()
    app.include_router(foods.router)
    app.include_router(meals.router)
    return TestClient(app)

BREAD = {"name": "toast", "category": "bread", "portion": "slice", "grams": 40, "kcal": 100, "protein_g": 4,
         "carbs_g": 18, "fat_g": 1.5, "fiber_g": 1}
EGG = {"name": "egg", "portion": "1 egg", "grams": 50, "kcal": 72, "protein_g": 6.3, "carbs_g": 0.4, "fat_g": 4.8}


def add(client, body):
    r = client.post("/api/v1/foods", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_food_crud_and_unique_names(client):
    b = add(client, BREAD)
    assert b["kcal"] == 100 and b["parts"] is None and b["uses"] == 0
    assert client.post("/api/v1/foods", json={**BREAD, "name": " TOAST "}).status_code == 409
    assert client.post("/api/v1/foods", json={"name": "  "}).status_code == 422
    assert client.post("/api/v1/foods", json={**BREAD, "name": "x", "kcal": -1}).status_code == 422
    r = client.patch(f"/api/v1/foods/{b['id']}", json={"kcal": 110, "portion": "big slice"})
    assert r.status_code == 200 and r.json()["kcal"] == 110 and r.json()["grams"] == 40
    e = add(client, EGG)
    assert client.patch(f"/api/v1/foods/{e['id']}", json={"name": "Toast"}).status_code == 409
    assert client.patch("/api/v1/foods/999999", json={"kcal": 1}).status_code == 404
    assert {f["name"] for f in client.get("/api/v1/foods").json()["foods"]} == {"toast", "egg"}
    assert client.delete(f"/api/v1/foods/{e['id']}").status_code == 200
    assert client.delete(f"/api/v1/foods/{e['id']}").status_code == 404


def test_combo_totals_and_bad_parts(client):
    b, e = add(client, BREAD), add(client, EGG)
    c = add(client, {"name": "breakfast", "parts": [{"food_id": b["id"], "qty": 2}, {"food_id": e["id"], "qty": 2}]})
    assert c["kcal"] == 344 and c["grams"] == 180 and round(c["protein_g"], 1) == 20.6
    assert [p["name"] for p in c["parts"]] == ["toast", "egg"]
    foods = client.get("/api/v1/foods").json()["foods"]
    assert foods[0]["name"] == "breakfast"  # combos first
    bad = {"name": "bad", "parts": [{"food_id": 999999, "qty": 1}]}
    assert client.post("/api/v1/foods", json=bad).status_code == 400
    nested = {"name": "nested", "parts": [{"food_id": c["id"], "qty": 1}]}
    assert client.post("/api/v1/foods", json=nested).status_code == 400  # a combo is not a part
    assert client.post("/api/v1/foods", json={"name": "empty", "parts": []}).status_code == 400
    # a deleted part drops out of the combo instead of breaking it
    client.delete(f"/api/v1/foods/{e['id']}")
    c2 = next(f for f in client.get("/api/v1/foods").json()["foods"] if f["id"] == c["id"])
    assert c2["kcal"] == 200 and len(c2["parts"]) == 1


def test_quick_meal_logs_identical_locked_items(client):
    b, e = add(client, BREAD), add(client, EGG)
    c = add(client, {"name": "breakfast", "parts": [{"food_id": b["id"], "qty": 2}, {"food_id": e["id"], "qty": 1}]})
    body = {"items": [{"food_id": c["id"]}, {"food_id": e["id"], "qty": 0.5}],
            "eaten_at": "2030-05-17T08:15:00", "meal_type": "breakfast"}
    r = client.post("/api/v1/meals/quick", json=body)
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["status"] == "confirmed" and m["meal_type"] == "breakfast" and m["photos"] == []
    assert [i["name"] for i in m["items"]] == ["toast × 2", "egg", "egg × 0.5"]
    assert all(i["locked"] and i["source"] == "recipe" for i in m["items"])
    assert m["totals"]["kcal"] == 200 + 72 + 36 and m["items"][0]["grams"] == 80
    # the same pick always gives the same numbers
    again = client.post("/api/v1/meals/quick", json=body).json()
    assert again["totals"] == m["totals"] and again["id"] != m["id"]
    uses = {f["name"]: f["uses"] for f in client.get("/api/v1/foods").json()["foods"]}
    assert uses == {"breakfast": 2, "egg": 2, "toast": 0}
    day = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()
    assert day["totals"]["kcal"] == 2 * 308 and day["pending_meals"] == 0 and day["locked_kcal_share"] == 1.0
    # nothing is pending, so the analyzer has nothing to do
    assert runner.analyze_pending(FakeBackend([]))["meal_ids"] == []


def test_quick_meal_adds_to_an_existing_meal_and_validates(client):
    e = add(client, EGG)
    upload(client, [(0, 51, "photo meal")])
    mid = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()["meals"][0]["id"]
    r = client.post("/api/v1/meals/quick", json={"meal_id": mid, "items": [{"food_id": e["id"], "qty": 2}]})
    assert r.status_code == 201 and r.json()["id"] == mid and r.json()["status"] == "pending"
    assert [i["name"] for i in r.json()["items"]] == ["egg × 2"]
    # the analyzer keeps the locked list items and does not count them twice
    be = FakeBackend([GOOD])
    runner.analyze_pending(be)
    assert "egg × 2" in be.prompts[0]
    items = client.get(f"/api/v1/meals/{mid}").json()["items"]
    assert sum(1 for i in items if i["name"] == "egg × 2") == 1
    for bad, code in (({"items": []}, 422), ({"items": [{"food_id": e["id"], "qty": 0}]}, 422),
                      ({"items": [{"food_id": e["id"], "qty": 21}]}, 422),
                      ({"items": [{"food_id": 999999}]}, 400),
                      ({"meal_id": 999999, "items": [{"food_id": e["id"]}]}, 404),
                      ({"items": [{"food_id": e["id"]}], "meal_type": "brunch"}, 422)):
        assert client.post("/api/v1/meals/quick", json=bad).status_code == code, bad


def test_list_foods_reach_the_analyzer_per_100g_and_win_name_clashes(client):
    add(client, BREAD)
    add(client, {"name": "combo", "parts": [{"food_id": add(client, EGG)["id"], "qty": 1}]})
    upload(client, [(0, 61, "toast"), (180, 62, "toast again")])
    runner.analyze_pending(FakeBackend([GOOD, GOOD]))
    day = client.get("/api/v1/nutrition/day", params={"date": "2030-05-17"}).json()["meals"]
    first, second = sorted(day, key=lambda m: m["eaten_at"])
    a = next(i for i in first["items"] if i["name"] == "item a")
    client.patch(f"/api/v1/meals/{first['id']}/items/{a['id']}", json={"name": "Toast", "grams": 100, "kcal": 999})
    client.post(f"/api/v1/meals/{second['id']}/reanalyze")
    be = FakeBackend([GOOD])
    runner.analyze_pending(be)
    known = json.loads(be.prompts[0].split("keep the owner's name for it:\n", 1)[1].split("\n", 1)[0])
    toast = [k for k in known if k["name"].lower() == "toast"]
    assert toast == [{"name": "toast", "kcal": 250.0, "protein_g": 10.0, "carbs_g": 45.0, "fat_g": 3.8,
                      "fiber_g": 2.5}]
    assert any(k["name"] == "egg" for k in known) and all(k["name"] != "combo" for k in known)
