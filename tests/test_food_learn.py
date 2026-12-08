"""Nightly food-list update: code filters first, the model names and sizes, code computes the values.

Synthetic foods and a fake backend only."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from src.nutrition import db, learn
from tests.test_foods import add, client, env  # noqa: F401 (fixtures)

EGG = {"name": "egg", "portion": "1 egg", "grams": 50, "kcal": 72, "protein_g": 6.3}


class Fake:
    model = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt, system):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def meal(items, status="estimated", question=None, days_ago=0):
    with db.cursor() as cur:
        cur.execute("INSERT INTO meals (eaten_at, status, caption, clarifying_question) VALUES (%s,%s,'dinner',%s) "
                    "RETURNING id", (datetime.now(timezone.utc) - timedelta(days=days_ago), status, question))
        mid = cur.fetchone()["id"]
        ids = []
        for name, grams, kcal, notes in items:
            cur.execute("INSERT INTO meal_items (meal_id, name, grams, kcal, protein_g, carbs_g, fat_g, notes) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                        (mid, name, grams, kcal, kcal / 20, kcal / 10, kcal / 50, notes))
            ids.append(cur.fetchone()["id"])
    return mid, ids


def reviewed(mid):
    with db.cursor() as cur:
        cur.execute("SELECT foods_reviewed_at FROM meals WHERE id = %s", (mid,))
        return cur.fetchone()["foods_reviewed_at"] is not None


def test_nothing_new_means_no_model_call(client):
    add(client, EGG)
    m1, _ = meal([("Egg", 100, 144, None), ("toast × 2", 60, 160, "מהרשימה: slice × 2")])
    pending, _ = meal([("rice", 150, 200, None)], status="pending")
    res = learn.learn_new_foods(Fake([]))
    assert res == {"meals": 1, "candidates": 0, "added": [], "skipped": 0, "model_called": False}
    assert reviewed(m1) and not reviewed(pending)
    assert learn.learn_new_foods(Fake([]))["meals"] == 0  # reviewed once only


def test_new_items_are_added_with_values_scaled_in_code(client):
    add(client, EGG)
    m1, (rice, eggs2, salad) = meal([("אורז לבן מבושל", 300, 390, "plate ref"), ("2 eggs", 100, 144, None),
                                    ("salad", 200, 40, None)])
    m2, (rice2,) = meal([("rice again", 150, 195, None)])
    reply = {"add": [{"item_id": rice, "name": "אורז לבן", "category": "דגנים ותוספות", "portion": "כוס",
                      "portion_grams": 150, "kcal": 99999},
                     {"item_id": rice2, "name": "אורז לבן", "category": "x", "portion": "כוס", "portion_grams": 150},
                     {"item_id": 999999, "name": "ghost"},
                     {"item_id": str(salad), "name": "Egg", "portion_grams": 50}],
             "skip": [{"item_id": eggs2, "reason": "same as egg"}]}
    be = Fake(["```json\n" + json.dumps(reply, ensure_ascii=False) + "\n```"])
    res = learn.learn_new_foods(be)
    assert res["added"] == ["אורז לבן"] and res["skipped"] == 3 and res["candidates"] == 4 and res["meals"] == 2
    prompt = be.prompts[0]
    assert '"egg"' in prompt and "2 eggs" in prompt and "plate ref" in prompt and "דגנים ותוספות" in prompt
    rice_food = next(f for f in client.get("/api/v1/foods").json()["foods"] if f["name"] == "אורז לבן")
    # the model chose the name and the portion; the values are the item's, halved for 150 of 300 g
    assert (rice_food["grams"], rice_food["kcal"], rice_food["protein_g"]) == (150, 195, 9.8)
    assert rice_food["category"] == "דגנים ותוספות" and rice_food["portion"] == "כוס"
    assert "נוסף אוטומטית" in rice_food["notes"] and reviewed(m1) and reviewed(m2)


def test_model_failure_leaves_meals_for_next_night(client):
    m1, _ = meal([("pasta", 250, 330, None)])
    with pytest.raises(learn.BackendError):
        learn.learn_new_foods(Fake([learn.BackendError("cli down")]))
    with pytest.raises(ValueError):
        learn.learn_new_foods(Fake(["no json here"]))
    assert not reviewed(m1)
    res = learn.learn_new_foods(Fake(['{"add": [], "skip": []}']))
    assert res["model_called"] and res["added"] == [] and reviewed(m1)


def test_meal_waiting_for_an_answer_waits_a_few_days(client):
    fresh, _ = meal([("soup", 300, 150, None)], question="how much oil?")
    old, _ = meal([("stew", 300, 450, None)], question="how much oil?", days_ago=learn.QUESTION_GRACE_DAYS + 1)
    be = Fake(['{"add": []}'])
    assert learn.learn_new_foods(be)["meals"] == 1
    assert "stew" in be.prompts[0] and "soup" not in be.prompts[0]
    assert reviewed(old) and not reviewed(fresh)


def test_food_from_item_without_grams_keeps_the_whole_item():
    f = learn.food_from_item({"name": "shake", "grams": None, "kcal": 200, "protein_g": 30, "carbs_g": None,
                              "fat_g": 2, "fiber_g": None, "water_ml": None},
                             {"name": " shake ", "portion": "", "portion_grams": 80}, "2030-01-01")
    assert f["grams"] is None and f["kcal"] == 200 and f["portion"] == "מנה" and "carbs_g" not in f
    assert learn.food_from_item({"name": "x", "grams": 10, "kcal": 1}, {"name": "  "}, "2030-01-01") is None
