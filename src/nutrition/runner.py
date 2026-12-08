"""Process pending meals: analyze, persist items, never let one failure stop the batch."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from psycopg2.extras import Json

from . import db, foods, images
from .analyzer import AnalysisError, VisionBackend, analyze_meal, default_backend

log = logging.getLogger("nutrition.runner")
_LOCK_KEY = 7_420_001  # pg advisory lock: one analyzer run at a time


def _locked_items(cur, meal_id: int) -> List[dict]:
    cur.execute("SELECT name, grams, kcal, protein_g, carbs_g, fat_g, fiber_g, water_ml "
                "FROM meal_items WHERE meal_id = %s AND locked ORDER BY id", (meal_id,))
    return [dict(r) for r in cur.fetchall()]


KNOWN_FOODS_DAYS = 180
KNOWN_FOODS_MAX = 80


def _known_foods(cur, meal_id: int) -> List[dict]:
    """The owner's food list and corrected items from other meals (latest per name), as values per 100 g, so a
    correction made once (a home recipe, a product) carries into later analyses. The list wins on a name clash."""
    listed = foods.known_per_100g(cur)
    seen = {k["name"].lower() for k in listed}
    cur.execute(
        """SELECT name, grams, kcal, protein_g, carbs_g, fat_g, fiber_g FROM (
             SELECT DISTINCT ON (lower(i.name)) i.name, i.grams, i.kcal, i.protein_g, i.carbs_g, i.fat_g,
                    i.fiber_g, m.eaten_at
             FROM meal_items i JOIN meals m ON m.id = i.meal_id
             WHERE i.source = 'user_edit' AND i.grams > 0 AND i.kcal IS NOT NULL AND m.id <> %s
               AND m.eaten_at > NOW() - make_interval(days => %s)
             ORDER BY lower(i.name), m.eaten_at DESC, i.id DESC) k
           ORDER BY eaten_at DESC LIMIT %s""",
        (meal_id, KNOWN_FOODS_DAYS, KNOWN_FOODS_MAX))
    out = []
    for r in cur.fetchall():
        if r["name"].lower() in seen:
            continue
        f = 100.0 / float(r["grams"])
        out.append({"name": r["name"], **{k: round(float(r[k]) * f, 1) for k in
                                         ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g") if r[k] is not None}})
    return (listed + out)[:KNOWN_FOODS_MAX]


def analyze_one(backend: VisionBackend, meal_id: int) -> str:
    """Analyze one pending meal. Returns the final status ('estimated' or 'failed')."""
    with db.cursor() as cur:
        cur.execute("SELECT * FROM meals WHERE id = %s", (meal_id,))
        meal = cur.fetchone()
        cur.execute("SELECT path, caption FROM meal_photos WHERE meal_id = %s ORDER BY taken_at, id", (meal_id,))
        photo_rows = cur.fetchall()
        rels = [r["path"] for r in photo_rows]
        photo_captions = [r.get("caption") for r in photo_rows]
        locked = _locked_items(cur, meal_id)
        known = _known_foods(cur, meal_id)
    model = getattr(backend, "model", None)
    try:
        paths = [images.analysis_path(r) for r in rels]
        paths = [p if p.exists() else images.photos_root() / r for p, r in zip(paths, rels)]
        result = analyze_meal(
            backend, paths, caption=meal["caption"], answer=meal["answer"],
            prior_question=meal["clarifying_question"], locked_items=locked,
            eaten_at=meal["eaten_at"].astimezone(images.local_tz()).strftime("%Y-%m-%d %H:%M"),
            known_foods=known, photo_captions=photo_captions,
        )
    except Exception as e:  # per-meal isolation
        log.warning("meal %s failed: %s", meal_id, e)
        with db.cursor() as cur:
            cur.execute("UPDATE meals SET status = 'failed', error = %s, model = %s, analyzed_at = NOW() "
                        "WHERE id = %s AND status = 'pending'", (str(e)[:1000], model, meal_id))
        return "failed"

    raw: Dict[str, Any] = {"analysis": result.model_dump(), "backend": getattr(backend, "name", None),
                           "meta": getattr(backend, "last_meta", None)}
    with db.cursor() as cur:
        cur.execute("SELECT status FROM meals WHERE id = %s FOR UPDATE", (meal_id,))
        row = cur.fetchone()
        if not row or row["status"] != "pending":
            return row["status"] if row else "failed"
        cur.execute("DELETE FROM meal_items WHERE meal_id = %s AND NOT locked", (meal_id,))
        for it in result.items:
            cur.execute(
                """INSERT INTO meal_items (meal_id, name, grams, kcal, protein_g, carbs_g, fat_g, fiber_g,
                   water_ml, confidence, source, locked, notes) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (meal_id, it.name, it.grams, it.kcal, it.protein_g, it.carbs_g, it.fat_g, it.fiber_g,
                 it.water_ml, it.confidence, it.source, it.locked, it.notes),
            )
        question = meal["clarifying_question"] if meal["answer"] else result.clarifying_question
        cur.execute(
            """UPDATE meals SET status = 'estimated', error = NULL, model = %s, raw_json = %s,
               clarifying_question = %s, meal_type = COALESCE(%s, meal_type), analyzed_at = NOW()
               WHERE id = %s""",
            (model, Json(raw), question, result.meal_type, meal_id),
        )
    return "estimated"


def analyze_pending(backend: Optional[VisionBackend] = None) -> Dict[str, Any]:
    """Process every pending meal, oldest first. Idempotent; safe against concurrent runs."""
    backend = backend or default_backend()
    conn = db.connect()
    try:
        with conn.cursor() as c:
            c.execute("SELECT pg_try_advisory_lock(%s)", (_LOCK_KEY,))
            if not c.fetchone()[0]:
                return {"skipped": "another analyzer run is active", "estimated": 0, "failed": 0}
        with db.cursor() as cur:
            cur.execute("SELECT id FROM meals WHERE status = 'pending' ORDER BY eaten_at, id")
            ids = [r["id"] for r in cur.fetchall()]
        out = {"estimated": 0, "failed": 0, "meal_ids": ids}
        for mid in ids:
            status = analyze_one(backend, mid)
            if status == "estimated":
                out["estimated"] += 1
            elif status == "failed":
                out["failed"] += 1
        return out
    finally:
        try:
            with conn.cursor() as c:
                c.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_KEY,))
        finally:
            conn.close()
