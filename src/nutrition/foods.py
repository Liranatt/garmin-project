"""The owner's food list: foods eaten often, each with one fixed portion, logged without a photo or a model.

A food has values for one portion (``grams`` and the macros). A combo ("a usual meal") has ``parts``, a list of
``{"food_id", "qty"}``; its values are the sum of its parts, and logging it adds one item per part. Logged items are
locked, so the analyzer never changes them, and the same pick always gives the same numbers.
All functions take an open cursor (RealDictCursor), like ``store``.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from psycopg2.extras import Json

from .store import MACRO_FIELDS, sum_items

FOOD_FIELDS = ("name", "category", "portion", "grams", *MACRO_FIELDS, "notes")
# The list's groups, in the order the page shows them (web/js/foods.js FOOD_CATS has the same list); other = null.
CATEGORIES = ["לחם ומאפים", "חלב, גבינות וביצים", "בשר, עוף ודגים", "ירקות ופירות", "דגנים ותוספות", "שתייה",
              "מסעדות"]
VALUE_FIELDS = ("grams", *MACRO_FIELDS)
MAX_QTY = 20.0


class FoodError(ValueError):
    """A request the food list cannot satisfy (duplicate name, unknown food, bad combo)."""


def _r1(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v), 1)


def _scaled(food: dict, qty: float) -> Dict[str, Optional[float]]:
    return {f: _r1(food[f] * qty) if food.get(f) is not None else None for f in VALUE_FIELDS}


def _qty_label(qty: float) -> str:
    return str(int(qty)) if float(qty).is_integer() else str(round(qty, 2))


def _all(cur) -> Dict[int, dict]:
    cur.execute(f"SELECT id, {', '.join(FOOD_FIELDS)}, parts, uses, last_used_at FROM foods")
    return {r["id"]: dict(r) for r in cur.fetchall()}


def _combo_parts(food: dict, by_id: Dict[int, dict]) -> List[Tuple[dict, float]]:
    """(part food, qty) for a combo; parts whose food was deleted are skipped."""
    out = []
    for p in food.get("parts") or []:
        part = by_id.get(int(p["food_id"]))
        if part and not part.get("parts"):
            out.append((part, float(p["qty"])))
    return out


def _public(food: dict, by_id: Dict[int, dict]) -> dict:
    d = {k: food[k] for k in ("id", *FOOD_FIELDS, "uses")}
    d["last_used_at"] = food["last_used_at"].isoformat() if food.get("last_used_at") else None
    if food.get("parts"):
        parts = _combo_parts(food, by_id)
        d["parts"] = [{"food_id": p["id"], "name": p["name"], "portion": p["portion"], "qty": q} for p, q in parts]
        tot = sum_items(_scaled(p, q) for p, q in parts)
        grams = sum((p["grams"] or 0) * q for p, q in parts)
        d.update(tot, grams=_r1(grams) if grams else None)
    else:
        d["parts"] = None
    return d


def list_foods(cur) -> List[dict]:
    """Every food, combos first, then by use count and name."""
    by_id = _all(cur)
    rows = [_public(f, by_id) for f in by_id.values()]
    rows.sort(key=lambda f: (f["parts"] is None, -(f["uses"] or 0), f["name"]))
    return rows


def get_food(cur, food_id: int) -> Optional[dict]:
    by_id = _all(cur)
    return _public(by_id[food_id], by_id) if food_id in by_id else None


def _name_taken(cur, name: str, other_than: Optional[int] = None) -> bool:
    cur.execute("SELECT id FROM foods WHERE lower(name) = lower(%s) AND id IS DISTINCT FROM %s", (name, other_than))
    return cur.fetchone() is not None


def _check_parts(cur, parts: List[dict]) -> List[dict]:
    if not parts:
        raise FoodError("a combo needs at least one part")
    ids = [int(p["food_id"]) for p in parts]
    cur.execute("SELECT id FROM foods WHERE id = ANY(%s) AND parts IS NULL", (ids,))
    found = {r["id"] for r in cur.fetchall()}
    missing = [i for i in ids if i not in found]
    if missing:
        raise FoodError(f"unknown food in combo: {missing[0]}")
    return [{"food_id": int(p["food_id"]), "qty": float(p["qty"])} for p in parts]


def create_food(cur, data: Dict[str, Any]) -> dict:
    name = data["name"].strip()
    if _name_taken(cur, name):
        raise FoodError("a food with this name already exists")
    parts = _check_parts(cur, data["parts"]) if data.get("parts") is not None else None
    cols = [c for c in FOOD_FIELDS if c in data and c != "name"]
    cur.execute(
        f"INSERT INTO foods (name, parts{''.join(', ' + c for c in cols)}) "
        f"VALUES (%s, %s{', %s' * len(cols)}) RETURNING id",
        (name, Json(parts) if parts else None, *[data[c] for c in cols]),
    )
    return get_food(cur, cur.fetchone()["id"])


def patch_food(cur, food_id: int, changes: Dict[str, Any]) -> Optional[dict]:
    ch = {k: v for k, v in changes.items() if k in FOOD_FIELDS}
    if "name" in ch:
        ch["name"] = (ch["name"] or "").strip()
        if not ch["name"]:
            raise FoodError("name must not be empty")
        if _name_taken(cur, ch["name"], food_id):
            raise FoodError("a food with this name already exists")
    if "parts" in changes:
        ch["parts"] = Json(_check_parts(cur, changes["parts"]))
    if ch:
        cur.execute(f"UPDATE foods SET {', '.join(f'{k} = %s' for k in ch)} WHERE id = %s", (*ch.values(), food_id))
        if not cur.rowcount:
            return None
    return get_food(cur, food_id)


def delete_food(cur, food_id: int) -> bool:
    cur.execute("DELETE FROM foods WHERE id = %s", (food_id,))
    return cur.rowcount > 0


def expand(cur, picks: Iterable[Tuple[int, float]]) -> Tuple[List[dict], List[int]]:
    """Picks of (food_id, qty) -> meal items (a combo becomes one item per part) and the picked ids."""
    by_id = _all(cur)
    items, used = [], []
    for food_id, qty in picks:
        food = by_id.get(int(food_id))
        if food is None:
            raise FoodError(f"unknown food: {food_id}")
        used.append(food["id"])
        parts = _combo_parts(food, by_id) if food.get("parts") else [(food, 1.0)]
        for part, pq in parts:
            q = qty * pq
            label = f"{part['portion']} × {_qty_label(q)}" if part.get("portion") else f"× {_qty_label(q)}"
            items.append({
                "name": part["name"] if q == 1 else f"{part['name']} × {_qty_label(q)}",
                **_scaled(part, q),
                "notes": f"מהרשימה: {label}" + (f" (מתוך {food['name']})" if food is not part else ""),
            })
    return items, used


def log_foods(cur, picks: List[Tuple[int, float]], eaten_at, meal_type: Optional[str] = None,
              meal_id: Optional[int] = None) -> int:
    """Add the picked foods as locked items: to ``meal_id``, or to a new meal that is already confirmed (there is
    nothing for the analyzer to estimate). Returns the meal id."""
    items, used = expand(cur, picks)
    if meal_id is None:
        cur.execute("SELECT name FROM foods WHERE id = ANY(%s)", (used,))
        names = {r["name"] for r in cur.fetchall()}
        caption = "מהרשימה: " + ", ".join(sorted(names))
        cur.execute("INSERT INTO meals (eaten_at, meal_type, status, caption) VALUES (%s, %s, 'confirmed', %s) "
                    "RETURNING id", (eaten_at, meal_type, caption[:500]))
        meal_id = cur.fetchone()["id"]
    else:
        cur.execute("UPDATE meals SET status = 'confirmed' WHERE id = %s AND status = 'estimated'", (meal_id,))
    for it in items:
        cur.execute(
            """INSERT INTO meal_items (meal_id, name, grams, kcal, protein_g, carbs_g, fat_g, fiber_g, water_ml,
               source, locked, notes) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'recipe',TRUE,%s)""",
            (meal_id, it["name"], it["grams"], it["kcal"], it["protein_g"], it["carbs_g"], it["fat_g"],
             it["fiber_g"], it["water_ml"], it["notes"]),
        )
    cur.execute("UPDATE foods SET uses = uses + 1, last_used_at = NOW() WHERE id = ANY(%s)", (used,))
    return meal_id


def known_per_100g(cur) -> List[dict]:
    """Single foods with a weight, as values per 100 g, for the analyzer's "known foods"."""
    cur.execute("SELECT name, grams, kcal, protein_g, carbs_g, fat_g, fiber_g FROM foods "
                "WHERE parts IS NULL AND grams > 0 AND kcal IS NOT NULL ORDER BY uses DESC, id")
    out = []
    for r in cur.fetchall():
        f = 100.0 / float(r["grams"])
        out.append({"name": r["name"], **{k: round(float(r[k]) * f, 1) for k in
                                         ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g") if r[k] is not None}})
    return out
