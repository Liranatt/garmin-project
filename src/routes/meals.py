"""Meal logging, nutrition reads, daily check-in and profile endpoints."""
from __future__ import annotations

import os
import threading
import uuid
import datetime as _dt
from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from ..nutrition import analyzer, db, images, runner, store

router = APIRouter(prefix="/api/v1", tags=["nutrition"])

MealType = Literal["breakfast", "lunch", "dinner", "snack", "drink", "other"]
MAX_FILE_BYTES = int(os.getenv("MAX_UPLOAD_MB", "40")) * 1024 * 1024
MAX_FILES = int(os.getenv("MAX_UPLOAD_FILES", "60"))


def _nf(what: str = "meal"):
    return HTTPException(404, f"{what} not found")


# ---- upload ----------------------------------------------------------------------------------

def _ingest(blobs):
    photos, skipped = [], []
    for name, data, cap in blobs:
        if len(data) > MAX_FILE_BYTES:
            skipped.append({"file": name, "reason": "file too large"})
            continue
        try:
            photos.append(images.read_image(data, cap))
        except ValueError as e:
            skipped.append({"file": name, "reason": str(e)})
    with db.cursor() as cur:
        res = store.add_photos(cur, photos)
        meals = store.load_meals(cur, "id = ANY(%s)", (res["meal_ids"],)) if res["meal_ids"] else []
    return {"meals": meals, "added_photos": res["added"], "duplicates": res["duplicates"], "skipped": skipped}


@router.post("/meals/upload")
async def upload_meals(request: Request):
    """multipart: ``files[]`` (images) + optional ``captions[]`` in the same order."""
    form = await request.form()
    files = form.getlist("files[]") + form.getlist("files")
    captions = [str(c) for c in (form.getlist("captions[]") + form.getlist("captions"))]
    if not files:
        raise HTTPException(400, "no files[] provided")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"too many files (max {MAX_FILES})")
    blobs = []
    for i, f in enumerate(files):
        if not hasattr(f, "read"):
            raise HTTPException(400, "files[] must be file uploads")
        blobs.append((getattr(f, "filename", None) or f"file{i}", await f.read(),
                      captions[i] if i < len(captions) else ""))
    return await run_in_threadpool(_ingest, blobs)


class TextMealIn(BaseModel):
    caption: str = Field(min_length=1, max_length=500)
    eaten_at: Optional[datetime] = None

    @field_validator("caption", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


@router.post("/meals/text", status_code=201)
def add_text_meal(body: TextMealIn):
    """A meal from a description alone (no photo). Naive ``eaten_at`` is local time; missing means now."""
    when = body.eaten_at or datetime.now(_dt.timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=images.local_tz())
    with db.cursor() as cur:
        meal_id = store.add_text_meal(cur, body.caption, when)
        return store.get_meal(cur, meal_id)


# ---- on-demand analysis (background thread) --------------------------------------------------

_run_lock = threading.Lock()  # only one in-process analysis run at a time
_run_state = {"run_id": None, "running": False, "started_at": None, "finished_at": None,
              "pending": 0, "processed": 0, "estimated": 0, "failed": 0, "last_error": None, "skipped": None}


def _run_analysis(run_id: str) -> None:
    """Thread body: holds ``_run_lock`` until done (acquired by the endpoint)."""
    try:
        res = runner.analyze_pending()
        _run_state.update(estimated=int(res.get("estimated", 0)), failed=int(res.get("failed", 0)),
                          skipped=res.get("skipped"))
        _run_state["processed"] = _run_state["estimated"] + _run_state["failed"]
    except Exception as e:  # never kill the thread silently
        _run_state["last_error"] = f"{type(e).__name__}: {e}"[:500]
    finally:
        _run_state.update(running=False, finished_at=datetime.now(_dt.timezone.utc).isoformat())
        _run_lock.release()


@router.post("/meals/analyze-pending", status_code=202)
def analyze_pending_meals():
    """Start analysis of pending meals in a background thread; poll ``GET /meals/analyze-status``.

    Without the Claude CLI in this process (the server's api container) nothing runs here: the meals stay pending
    and the ``meal-check`` job (ops/nightly.sh, every few minutes) analyzes them. Answer ``deferred: true``."""
    if not analyzer.cli_available():
        with db.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM meals WHERE status = 'pending'")
            n = int(cur.fetchone()["n"])
        return JSONResponse({"running": False, "deferred": True, "pending": n}, status_code=202)
    if not _run_lock.acquire(blocking=False):
        return JSONResponse({"run_id": _run_state["run_id"], "running": True, "already_running": True},
                            status_code=202)
    try:
        with db.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM meals WHERE status = 'pending'")
            n = int(cur.fetchone()["n"])
        run_id = uuid.uuid4().hex[:12]
        _run_state.update(run_id=run_id, running=True, started_at=datetime.now(_dt.timezone.utc).isoformat(),
                          finished_at=None, pending=n, processed=0, estimated=0, failed=0,
                          last_error=None, skipped=None)
        threading.Thread(target=_run_analysis, args=(run_id,), daemon=True, name="meal-analysis").start()
    except Exception:
        _run_state["running"] = False
        _run_lock.release()
        raise
    return {"run_id": run_id, "running": True, "already_running": False, "pending": n}


@router.get("/meals/analyze-status")
def analyze_status():
    return {**_run_state, "deferred": not analyzer.cli_available()}


# ---- photos ----------------------------------------------------------------------------------

@router.get("/meals/photo/{photo_id}")
def get_photo(photo_id: int, size: Literal["thumb", "full"] = "thumb"):
    with db.cursor() as cur:
        cur.execute("SELECT path FROM meal_photos WHERE id = %s", (photo_id,))
        row = cur.fetchone()
    if not row:
        raise _nf("photo")
    path = images.thumb_path(row["path"]) if size == "thumb" else images.full_path(row["path"])
    if not path.exists():
        raise _nf("photo file")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})


# ---- meal edits ------------------------------------------------------------------------------

class MealPatch(BaseModel):
    eaten_at: Optional[datetime] = None
    meal_type: Optional[MealType] = None
    caption: Optional[str] = None


class ItemPatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1)
    grams: Optional[float] = Field(default=None, ge=0)
    kcal: Optional[float] = Field(default=None, ge=0)
    protein_g: Optional[float] = Field(default=None, ge=0)
    carbs_g: Optional[float] = Field(default=None, ge=0)
    fat_g: Optional[float] = Field(default=None, ge=0)
    fiber_g: Optional[float] = Field(default=None, ge=0)
    water_ml: Optional[float] = Field(default=None, ge=0)
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    notes: Optional[str] = None


class ItemCreate(ItemPatch):
    name: str = Field(min_length=1)


class Answer(BaseModel):
    answer: str = Field(min_length=1, max_length=2000)


@router.get("/meals/{meal_id}")
def get_meal(meal_id: int):
    with db.cursor() as cur:
        m = store.get_meal(cur, meal_id)
    if not m:
        raise _nf()
    return m


@router.patch("/meals/{meal_id}")
def patch_meal(meal_id: int, body: MealPatch):
    ch = {k: getattr(body, k) for k in body.model_fields_set}
    if ch.get("eaten_at") is None:
        ch.pop("eaten_at", None)
    else:
        ch["eaten_at"] = images.aware(ch["eaten_at"])
    with db.cursor() as cur:
        if ch:
            sets = ", ".join(f"{k} = %s" for k in ch)
            cur.execute(f"UPDATE meals SET {sets} WHERE id = %s", (*ch.values(), meal_id))
            if not cur.rowcount:
                raise _nf()
        m = store.get_meal(cur, meal_id)
    if not m:
        raise _nf()
    return m


@router.post("/meals/{meal_id}/confirm")
def confirm_meal(meal_id: int):
    with db.cursor() as cur:
        cur.execute("UPDATE meals SET status = 'confirmed' WHERE id = %s AND status IN ('estimated','confirmed')",
                    (meal_id,))
        if not cur.rowcount:
            raise HTTPException(409, "meal not found or not yet estimated")
        return store.get_meal(cur, meal_id)


@router.patch("/meals/{meal_id}/items/{item_id}")
def patch_item(meal_id: int, item_id: int, body: ItemPatch):
    ch = {k: getattr(body, k) for k in body.model_fields_set}
    if not ch:
        raise HTTPException(400, "no fields to change")
    with db.cursor() as cur:
        item = store.patch_item(cur, meal_id, item_id, ch)
    if item is None:
        raise _nf("item")
    return item


@router.post("/meals/{meal_id}/items", status_code=201)
def add_item(meal_id: int, body: ItemCreate):
    data = {k: getattr(body, k) for k in body.model_fields_set}
    with db.cursor() as cur:
        cur.execute("SELECT 1 FROM meals WHERE id = %s", (meal_id,))
        if not cur.fetchone():
            raise _nf()
        return store.add_item(cur, meal_id, data)


@router.delete("/meals/{meal_id}/items/{item_id}")
def delete_item(meal_id: int, item_id: int):
    with db.cursor() as cur:
        if not store.delete_item(cur, meal_id, item_id):
            raise _nf("item")
    return {"deleted": item_id}


@router.post("/meals/{meal_id}/answer")
def answer_meal(meal_id: int, body: Answer):
    with db.cursor() as cur:
        if not store.set_pending(cur, meal_id, body.answer.strip()):
            raise _nf()
        return store.get_meal(cur, meal_id)


@router.post("/meals/{meal_id}/reanalyze")
def reanalyze_meal(meal_id: int):
    with db.cursor() as cur:
        if not store.set_pending(cur, meal_id):
            raise _nf()
        return store.get_meal(cur, meal_id)


# ---- reads -----------------------------------------------------------------------------------

@router.get("/nutrition/day")
def nutrition_day(date: Optional[_dt.date] = None):
    with db.cursor() as cur:
        if date is None:
            cur.execute("SELECT CURRENT_DATE AS d")
            day = cur.fetchone()["d"]
        else:
            day = date
        return store.day_view(cur, day)


@router.get("/nutrition/summary")
def nutrition_summary(days: int = Query(default=14, ge=1, le=366)):
    with db.cursor() as cur:
        return store.summary(cur, days)


# ---- daily check-in --------------------------------------------------------------------------

class Checkin(BaseModel):
    date: Optional[_dt.date] = None
    sleep_hours: Optional[float] = Field(default=None, ge=0, le=24)
    sleep_quality: Optional[int] = Field(default=None, ge=1, le=5)
    water_ml: Optional[float] = Field(default=None, ge=0)
    waist_cm: Optional[float] = Field(default=None, ge=0)
    neck_cm: Optional[float] = Field(default=None, ge=0)
    notes: Optional[str] = None


_CHECKIN_FIELDS = ("sleep_hours", "sleep_quality", "water_ml", "waist_cm", "neck_cm", "notes")


@router.get("/checkin")
def get_checkin(date: Optional[_dt.date] = None):
    with db.cursor() as cur:
        cur.execute("SELECT * FROM daily_checkin WHERE date = COALESCE(%s, CURRENT_DATE)", (date,))
        row = cur.fetchone()
        if row:
            return store._row(row)
        cur.execute("SELECT COALESCE(%s, CURRENT_DATE) AS d", (date,))
        return {"date": store._iso(cur.fetchone()["d"]), **{f: None for f in _CHECKIN_FIELDS}}


@router.post("/checkin")
def save_checkin(body: Checkin):
    """Upsert; only the fields sent are changed."""
    given = {f: getattr(body, f) for f in _CHECKIN_FIELDS if f in body.model_fields_set}
    with db.cursor() as cur:
        cols = ", ".join(given)
        ph = ", ".join(["%s"] * len(given))
        upd = ", ".join(f"{f} = EXCLUDED.{f}" for f in given) or "date = daily_checkin.date"
        cur.execute(
            f"INSERT INTO daily_checkin (date{', ' + cols if cols else ''}) "
            f"VALUES (COALESCE(%s, CURRENT_DATE){', ' + ph if ph else ''}) "
            f"ON CONFLICT (date) DO UPDATE SET {upd} RETURNING *",
            (body.date, *given.values()),
        )
        return store._row(cur.fetchone())


# ---- profile ---------------------------------------------------------------------------------

class Profile(BaseModel):
    height_cm: Optional[float] = Field(default=None, gt=0, lt=300)
    age: Optional[int] = Field(default=None, ge=0, le=130)
    sex: Optional[str] = None
    start_weight_kg: Optional[float] = Field(default=None, gt=0)
    start_date: Optional[_dt.date] = None
    goal_weight_kg: Optional[float] = Field(default=None, gt=0)
    goal_date: Optional[_dt.date] = None
    protein_target_g: Optional[float] = Field(default=None, ge=0)
    kcal_target: Optional[float] = Field(default=None, ge=0)
    notes: Optional[str] = None


_PROFILE_FIELDS = tuple(Profile.model_fields)


@router.get("/profile")
def get_profile():
    with db.cursor() as cur:
        cur.execute("SELECT * FROM user_profile WHERE id = 1")
        row = cur.fetchone()
    return store._row({f: row[f] for f in _PROFILE_FIELDS}) if row else {f: None for f in _PROFILE_FIELDS}


@router.put("/profile")
def put_profile(body: Profile):
    """Replace the single profile row (omitted fields become null)."""
    vals = [getattr(body, f) for f in _PROFILE_FIELDS]
    with db.cursor() as cur:
        cur.execute(
            f"INSERT INTO user_profile (id, {', '.join(_PROFILE_FIELDS)}) VALUES (1, {', '.join(['%s'] * len(vals))}) "
            f"ON CONFLICT (id) DO UPDATE SET {', '.join(f'{f} = EXCLUDED.{f}' for f in _PROFILE_FIELDS)}, "
            f"updated_at = NOW() RETURNING *",
            vals,
        )
        row = cur.fetchone()
    return store._row({f: row[f] for f in _PROFILE_FIELDS})
