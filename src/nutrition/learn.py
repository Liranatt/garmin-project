"""Nightly: add the day's new foods to the owner's food list.

Analyzed meals that were not reviewed yet are checked once. Code drops the items that came from the list or already
match a list name; only when something is left does Claude decide which of those are new foods, and give each a short
name, a category and one natural portion. The values are never the model's: they are the analyzed item's values,
scaled in code to the portion's grams. CLI: ``python -m src.nutrition.learn`` (ops/nightly.sh, mode ``meals``).
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from ..llm import claude_cli
from . import db, foods
from .analyzer import BackendError
from .store import MACRO_FIELDS

log = logging.getLogger("nutrition.learn")

QUESTION_GRACE_DAYS = 3  # a meal waiting for the owner's answer is reviewed after it is answered, or after this

SYSTEM_PROMPT = (
    "You keep a person's list of foods they eat often. Each list entry is one simple food with one natural "
    "portion. You get the current list and some items from meals that were analyzed today. Decide which items are "
    "foods that are NOT in the list yet. Reply with one JSON object only, no prose. You have no tools."
)

RULES = """Rules:
- An item that is the same food as a list entry is not new, even when the names differ or the item name has a
  quantity in it ("2 ביצים" is the list's "ביצה"). Skip it.
- An item that is a mix of foods already in the list (for example a salad of listed vegetables) is not new. Skip it.
- Keep each item as one food; do not merge items or split them.
- When two items are the same new food, add it once (the clearer one) and skip the other.
- name: a short Hebrew name without quantities ("ביצה", not "2 ביצים"); keep the brand or product when the item has
  one. category: exactly one of the given categories, or null.
- portion: a natural single portion in Hebrew ("יחידה", "פרוסה", "כוס (250 מ\\"ל)", "100 גרם").
  portion_grams: the grams of that portion. You never give nutrition values: the program scales the item's own
  values to portion_grams.
- Skip water and anything that is not food or drink.
Output schema: {"add": [{"item_id": int, "name": str, "category": str|null, "portion": str,
"portion_grams": number}], "skip": [{"item_id": int, "reason": str}]}"""


class TextBackend(Protocol):
    model: str

    def complete(self, prompt: str, system: str) -> str:
        """Return the raw text answer. Raise BackendError on transport/CLI failure."""


@dataclass
class ClaudeCliBackend:
    """Claude Code CLI headless, no tools, no permission bypass, in an empty temp dir."""
    model: str = field(default_factory=lambda: os.getenv("FOODS_MODEL") or os.getenv("MEAL_MODEL") or "sonnet")
    timeout: int = 300

    def complete(self, prompt: str, system: str) -> str:
        try:
            env = claude_cli.run(prompt, system, self.model, tools="", timeout=self.timeout)
        except claude_cli.ClaudeCliError as e:
            raise BackendError(str(e)) from e
        return str(env.get("result") or "")


def _meals_to_review(cur) -> List[dict]:
    cur.execute(
        """SELECT id, eaten_at, caption FROM meals
           WHERE foods_reviewed_at IS NULL AND status IN ('estimated', 'confirmed')
             AND (clarifying_question IS NULL OR answer IS NOT NULL
                  OR eaten_at < NOW() - make_interval(days => %s))
           ORDER BY eaten_at, id""", (QUESTION_GRACE_DAYS,))
    return [dict(r) for r in cur.fetchall()]


def _candidates(cur, meal_ids: List[int], listed: set) -> List[dict]:
    cur.execute(f"SELECT id, meal_id, name, grams, {', '.join(MACRO_FIELDS)}, notes FROM meal_items "
                "WHERE meal_id = ANY(%s) AND kcal IS NOT NULL ORDER BY meal_id, id", (meal_ids,))
    out = []
    for r in cur.fetchall():
        if (r["notes"] or "").startswith("מהרשימה") or r["name"].strip().lower() in listed:
            continue
        out.append(dict(r))
    return out


def build_prompt(current: List[dict], items: List[dict], captions: Dict[int, str]) -> str:
    lst = [{"name": f["name"], "category": f["category"], "portion": f["portion"], "grams": f["grams"]}
           for f in current if not f["parts"]]
    its = [{"item_id": i["id"], "name": i["name"], "grams": i["grams"], "kcal": i["kcal"],
            "protein_g": i["protein_g"], "analyzer_notes": (i["notes"] or "")[:300] or None,
            "meal_caption": captions.get(i["meal_id"]) or None} for i in items]
    return "\n".join([
        "Categories: " + json.dumps(foods.CATEGORIES, ensure_ascii=False),
        "", "The current list (JSON):", json.dumps(lst, ensure_ascii=False),
        "", "Items from today's analyzed meals (JSON):", json.dumps(its, ensure_ascii=False),
        "", RULES,
    ])


def parse_reply(text: str) -> Dict[str, Any]:
    t = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(t[start:end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("add", []), list):
        raise ValueError("reply is not {add: [...]}")
    return data


def food_from_item(item: dict, pick: dict, meal_day: str) -> Optional[dict]:
    """The list entry for one picked item: the model's name and portion, the item's values scaled in code."""
    name = str(pick.get("name") or "").strip()[:120]
    if not name:
        return None
    try:
        pg = float(pick.get("portion_grams") or 0)
    except (TypeError, ValueError):
        pg = 0.0
    g = float(item["grams"] or 0)
    scale = min(max(pg / g, 0.05), 20.0) if g > 0 and pg > 0 else 1.0
    cat = pick.get("category") if pick.get("category") in foods.CATEGORIES else None
    portion = str(pick.get("portion") or "").strip()[:80] or (f"{round(g)} גרם" if g else "מנה")
    food = {"name": name, "category": cat, "portion": portion,
            "grams": round(g * scale, 1) if g else None,
            "notes": f"נוסף אוטומטית מארוחה ב-{meal_day}: {item['name']}" + (f", {round(g)} גרם" if g else "")}
    for f in MACRO_FIELDS:
        if item.get(f) is not None:
            food[f] = round(float(item[f]) * scale, 1)
    return food


def learn_new_foods(backend: Optional[TextBackend] = None) -> Dict[str, Any]:
    with db.cursor() as cur:
        meals = _meals_to_review(cur)
        if not meals:
            return {"meals": 0, "candidates": 0, "added": [], "skipped": 0, "model_called": False}
        current = foods.list_foods(cur)
        listed = {f["name"].strip().lower() for f in current}
        items = _candidates(cur, [m["id"] for m in meals], listed)
    out = {"meals": len(meals), "candidates": len(items), "added": [], "skipped": 0, "model_called": bool(items)}
    if items:
        backend = backend or ClaudeCliBackend()
        days = {m["id"]: m["eaten_at"].date().isoformat() for m in meals}
        reply = parse_reply(backend.complete(build_prompt(current, items, {m["id"]: m["caption"] for m in meals}),
                                             SYSTEM_PROMPT))  # a failure raises: the meals stay unreviewed
        by_id = {i["id"]: i for i in items}
        with db.cursor() as cur:
            for pick in reply.get("add") or []:
                try:
                    item = by_id.get(int(pick.get("item_id")))
                except (AttributeError, TypeError, ValueError):
                    item = None
                food = food_from_item(item, pick, days[item["meal_id"]]) if item else None
                if not food:
                    out["skipped"] += 1
                    continue
                try:
                    out["added"].append(foods.create_food(cur, food)["name"])
                except foods.FoodError:  # the name is taken: already in the list
                    out["skipped"] += 1
    with db.cursor() as cur:
        cur.execute("UPDATE meals SET foods_reviewed_at = NOW() WHERE id = ANY(%s)", ([m["id"] for m in meals],))
    return out


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from ..base_schema import ensure_nutrition_schema

    with db.cursor() as cur:
        ensure_nutrition_schema(cur)
    try:
        res = learn_new_foods()
    except Exception as e:  # noqa: BLE001  (logged as a failed step; the meals are retried next night)
        print(f"food list: failed: {type(e).__name__}: {e}"[:500])
        return 1
    print("food list: " + json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
