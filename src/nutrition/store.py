"""DB logic for meals: upload grouping, edits, reads.  All functions take an open cursor
(RealDictCursor) so callers control the transaction."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import images

GROUP_GAP = timedelta(minutes=20)
MACRO_FIELDS = ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "water_ml")
ITEM_EDITABLE = ("name", "grams", *MACRO_FIELDS, "confidence", "notes")
ITEM_COLS = ("id", "meal_id", "name", "grams", "kcal", "protein_g", "carbs_g", "fat_g", "fiber_g",
             "water_ml", "confidence", "source", "locked", "notes")


def _iso(v: Any) -> Any:
    return v.isoformat() if isinstance(v, (datetime, date)) else v


def _row(r: Optional[dict]) -> Optional[dict]:
    return None if r is None else {k: _iso(v) for k, v in r.items()}


# ---- upload ----------------------------------------------------------------------------------

def group_by_gap(photos: List[images.Ingested], gap: timedelta = GROUP_GAP) -> List[List[images.Ingested]]:
    """Group photos (sorted by taken_at) so consecutive photos are <= ``gap`` apart."""
    groups: List[List[images.Ingested]] = []
    for p in sorted(photos, key=lambda x: x.taken_at):
        if groups and p.taken_at - groups[-1][-1].taken_at <= gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def _join_captions(*parts: Optional[str]) -> Optional[str]:
    seen: List[str] = []
    for p in parts:
        p = (p or "").strip()
        if p and p not in seen:
            seen.append(p)
    return "; ".join(seen) or None


def add_photos(cur, photos: List[images.Ingested]) -> Dict[str, Any]:
    """Dedupe by sha256, group by time gap, create/extend pending meals.

    Returns {"meal_ids": [...], "duplicates": n, "added": n}.
    """
    uniq: Dict[str, images.Ingested] = {}
    for p in photos:
        uniq.setdefault(p.sha256, p)
    duplicates = len(photos) - len(uniq)
    if uniq:
        cur.execute("SELECT sha256 FROM meal_photos WHERE sha256 = ANY(%s)", (list(uniq),))
        known = {r["sha256"] for r in cur.fetchall()}
        duplicates += len(known)
        fresh = [p for h, p in uniq.items() if h not in known]
    else:
        fresh = []

    meal_ids: List[int] = []
    added = 0
    for group in group_by_gap(fresh):
        first, last = group[0].taken_at, group[-1].taken_at
        caption = _join_captions(*[p.caption for p in group])
        cur.execute(
            """SELECT m.id FROM meals m JOIN meal_photos p ON p.meal_id = m.id
               WHERE m.status = 'pending' AND p.taken_at BETWEEN %s AND %s
               ORDER BY m.id LIMIT 1""",
            (first - GROUP_GAP, last + GROUP_GAP),
        )
        hit = cur.fetchone()
        if hit:
            meal_id = hit["id"]
            cur.execute("SELECT caption FROM meals WHERE id = %s", (meal_id,))
            merged = _join_captions(cur.fetchone()["caption"], caption)
            cur.execute("UPDATE meals SET eaten_at = LEAST(eaten_at, %s), caption = %s WHERE id = %s",
                        (first, merged, meal_id))
        else:
            cur.execute(
                "INSERT INTO meals (eaten_at, status, caption) VALUES (%s, 'pending', %s) RETURNING id",
                (first, caption),
            )
            meal_id = cur.fetchone()["id"]
        for p in group:
            rel = images.store(p)
            cur.execute(  # the photo keeps its own caption: the analyzer needs to know which text is which photo
                """INSERT INTO meal_photos (meal_id, path, sha256, taken_at, width, height, caption)
                   VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (sha256) DO NOTHING""",
                (meal_id, rel, p.sha256, p.taken_at, p.width, p.height, (p.caption or "").strip() or None),
            )
            if cur.rowcount:
                added += 1
            else:
                duplicates += 1
        if meal_id not in meal_ids:
            meal_ids.append(meal_id)
    return {"meal_ids": meal_ids, "duplicates": duplicates, "added": added}


def add_text_meal(cur, caption: str, eaten_at) -> int:
    """Create a pending meal from a description alone (no photos); returns its id."""
    cur.execute("INSERT INTO meals (eaten_at, status, caption) VALUES (%s, 'pending', %s) RETURNING id",
                (eaten_at, caption))
    return cur.fetchone()["id"]


# ---- serialization ---------------------------------------------------------------------------

def sum_items(items: Iterable[dict]) -> Dict[str, float]:
    tot = {f: 0.0 for f in MACRO_FIELDS}
    for it in items:
        for f in MACRO_FIELDS:
            tot[f] += float(it.get(f) or 0)
    return {k: round(v, 1) for k, v in tot.items()}


def photo_urls(photo_id: int) -> Dict[str, str]:
    base = f"/api/v1/meals/photo/{photo_id}"
    return {"thumb_url": f"{base}?size=thumb", "full_url": f"{base}?size=full"}


def load_meals(cur, where: str = "TRUE", params: Tuple = ()) -> List[dict]:
    cur.execute(f"SELECT * FROM meals WHERE {where} ORDER BY eaten_at, id", params)
    meals = cur.fetchall()
    if not meals:
        return []
    ids = [m["id"] for m in meals]
    cur.execute("SELECT id, meal_id, taken_at, width, height FROM meal_photos "
                "WHERE meal_id = ANY(%s) ORDER BY taken_at, id", (ids,))
    photos: Dict[int, list] = {}
    for p in cur.fetchall():
        photos.setdefault(p["meal_id"], []).append({**_row(p), **photo_urls(p["id"])})
    cur.execute(f"SELECT {', '.join(ITEM_COLS)} FROM meal_items WHERE meal_id = ANY(%s) ORDER BY id", (ids,))
    items: Dict[int, list] = {}
    for it in cur.fetchall():
        items.setdefault(it["meal_id"], []).append(dict(it))
    out = []
    for m in meals:
        its = items.get(m["id"], [])
        d = _row({k: v for k, v in m.items() if k != "raw_json"})
        d["photos"] = photos.get(m["id"], [])
        d["items"] = its
        d["totals"] = sum_items(its)
        d["needs_answer"] = bool(m["clarifying_question"]) and not m["answer"]
        out.append(d)
    return out


def get_meal(cur, meal_id: int) -> Optional[dict]:
    r = load_meals(cur, "id = %s", (meal_id,))
    return r[0] if r else None


def day_view(cur, day: date) -> Dict[str, Any]:
    meals = load_meals(cur, "eaten_at::date = %s", (day,))
    all_items = [i for m in meals for i in m["items"]]
    totals = sum_items(all_items)
    kcal_locked = sum(float(i["kcal"] or 0) for i in all_items if i["locked"])
    cur.execute("SELECT * FROM daily_checkin WHERE date = %s", (day,))
    return {
        "date": day.isoformat(),
        "meals": meals,
        "totals": totals,
        "locked_kcal_share": round(kcal_locked / totals["kcal"], 3) if totals["kcal"] else None,
        "open_questions": [
            {"meal_id": m["id"], "question": m["clarifying_question"]} for m in meals if m["needs_answer"]
        ],
        "pending_meals": sum(1 for m in meals if m["status"] == "pending"),
        "checkin": _row(cur.fetchone()),
    }


def summary(cur, days: int) -> Dict[str, Any]:
    cur.execute(
        """SELECT m.eaten_at::date AS d, COUNT(DISTINCT m.id) AS meals,
                  COALESCE(SUM(i.kcal),0) AS kcal, COALESCE(SUM(i.protein_g),0) AS protein_g,
                  COALESCE(SUM(i.carbs_g),0) AS carbs_g, COALESCE(SUM(i.fat_g),0) AS fat_g,
                  COALESCE(SUM(i.fiber_g),0) AS fiber_g, COALESCE(SUM(i.water_ml),0) AS water_ml,
                  COALESCE(SUM(i.kcal) FILTER (WHERE i.locked),0) AS kcal_locked
           FROM meals m LEFT JOIN meal_items i ON i.meal_id = m.id
           WHERE m.eaten_at::date > CURRENT_DATE - %s
           GROUP BY 1""", (days,))
    by_day = {r["d"]: r for r in cur.fetchall()}
    cur.execute("SELECT date, water_ml FROM daily_checkin WHERE date > CURRENT_DATE - %s", (days,))
    water_ci = {r["date"]: r["water_ml"] for r in cur.fetchall()}
    cur.execute("SELECT CURRENT_DATE AS today")
    today = cur.fetchone()["today"]
    cur.execute("SELECT protein_target_g, kcal_target FROM user_profile WHERE id = 1")
    prof = cur.fetchone() or {}
    rows = []
    for n in range(days - 1, -1, -1):
        d = today - timedelta(days=n)
        r = by_day.get(d)
        items_water = round(float(r["water_ml"]), 1) if r else 0.0
        ci = water_ci.get(d)
        row = {
            "date": d.isoformat(),
            "meals": int(r["meals"]) if r else 0,
            "kcal": round(float(r["kcal"]), 1) if r else None,
            "protein_g": round(float(r["protein_g"]), 1) if r else None,
            "carbs_g": round(float(r["carbs_g"]), 1) if r else None,
            "fat_g": round(float(r["fat_g"]), 1) if r else None,
            "fiber_g": round(float(r["fiber_g"]), 1) if r else None,
            "water_items_ml": items_water if r else None,
            "water_checkin_ml": ci,
            "water_ml": ci if ci is not None else (items_water if r else None),
            "locked_kcal_share": (round(float(r["kcal_locked"]) / float(r["kcal"]), 3)
                                  if r and float(r["kcal"]) else None),
        }
        rows.append(row)
    logged = [r for r in rows if r["kcal"]]
    avg = {}
    if logged:
        for f in ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g"):
            avg[f] = round(sum(r[f] for r in logged) / len(logged), 1)
    return {
        "days": rows,
        "days_logged": len(logged),
        "averages": avg,
        "targets": {"protein_target_g": prof.get("protein_target_g"), "kcal_target": prof.get("kcal_target")},
    }


# ---- edits -----------------------------------------------------------------------------------

def _audit(cur, item_id: int, meal_id: int, field: str, old: Any, new: Any) -> None:
    cur.execute("INSERT INTO meal_item_edits (item_id, meal_id, field, old, new) VALUES (%s,%s,%s,%s,%s)",
                (item_id, meal_id, field, None if old is None else str(old), None if new is None else str(new)))


def _touch_confirmed(cur, meal_id: int) -> None:
    cur.execute("UPDATE meals SET status = 'confirmed' WHERE id = %s AND status = 'estimated'", (meal_id,))


def patch_item(cur, meal_id: int, item_id: int, changes: Dict[str, Any]) -> Optional[dict]:
    """Apply a user edit. Any edit locks the item (source user_edit). A grams-only change
    rescales every macro proportionally."""
    cur.execute("SELECT * FROM meal_items WHERE id = %s AND meal_id = %s FOR UPDATE", (item_id, meal_id))
    row = cur.fetchone()
    if row is None:
        return None
    new = {k: v for k, v in changes.items() if k in ITEM_EDITABLE}
    if set(new) == {"grams"} and new["grams"] is not None and (row["grams"] or 0) > 0:
        ratio = new["grams"] / row["grams"]
        for f in MACRO_FIELDS:
            if row[f] is not None:
                new[f] = round(row[f] * ratio, 1)
    for f, v in new.items():
        if row[f] != v:
            _audit(cur, item_id, meal_id, f, row[f], v)
    if new:
        sets = ", ".join(f"{f} = %s" for f in new)
        cur.execute(f"UPDATE meal_items SET {sets}, locked = TRUE, source = 'user_edit' WHERE id = %s",
                    (*new.values(), item_id))
        if not row["locked"]:
            _audit(cur, item_id, meal_id, "locked", False, True)
        _touch_confirmed(cur, meal_id)
    cur.execute(f"SELECT {', '.join(ITEM_COLS)} FROM meal_items WHERE id = %s", (item_id,))
    return dict(cur.fetchone())


def add_item(cur, meal_id: int, data: Dict[str, Any]) -> dict:
    cols = [c for c in ITEM_EDITABLE if c in data]
    cur.execute(
        f"INSERT INTO meal_items (meal_id, source, locked, {', '.join(cols)}) "
        f"VALUES (%s, 'user_edit', TRUE, {', '.join(['%s'] * len(cols))}) RETURNING {', '.join(ITEM_COLS)}",
        (meal_id, *[data[c] for c in cols]),
    )
    item = dict(cur.fetchone())
    _audit(cur, item["id"], meal_id, "created", None, item["name"])
    _touch_confirmed(cur, meal_id)
    return item


def delete_item(cur, meal_id: int, item_id: int) -> bool:
    cur.execute("DELETE FROM meal_items WHERE id = %s AND meal_id = %s RETURNING name", (item_id, meal_id))
    r = cur.fetchone()
    if not r:
        return False
    _audit(cur, item_id, meal_id, "deleted", r["name"], None)
    _touch_confirmed(cur, meal_id)
    return True


def set_pending(cur, meal_id: int, answer: Optional[str] = None) -> bool:
    if answer is not None:
        cur.execute("UPDATE meals SET answer = %s, status = 'pending', error = NULL WHERE id = %s",
                    (answer, meal_id))
    else:
        cur.execute("UPDATE meals SET status = 'pending', error = NULL WHERE id = %s", (meal_id,))
    return cur.rowcount > 0
