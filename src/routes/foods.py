"""The owner's food list and logging from it (no photo, no model)."""
from __future__ import annotations

import datetime as _dt
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from ..nutrition import db, foods, images, store
from .meals import MealType

router = APIRouter(prefix="/api/v1", tags=["nutrition"])


class Part(BaseModel):
    food_id: int
    qty: float = Field(gt=0, le=foods.MAX_QTY)


class FoodPatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    category: Optional[str] = Field(default=None, max_length=60)
    portion: Optional[str] = Field(default=None, max_length=80)
    grams: Optional[float] = Field(default=None, ge=0)
    kcal: Optional[float] = Field(default=None, ge=0)
    protein_g: Optional[float] = Field(default=None, ge=0)
    carbs_g: Optional[float] = Field(default=None, ge=0)
    fat_g: Optional[float] = Field(default=None, ge=0)
    fiber_g: Optional[float] = Field(default=None, ge=0)
    water_ml: Optional[float] = Field(default=None, ge=0)
    notes: Optional[str] = Field(default=None, max_length=1000)
    parts: Optional[List[Part]] = Field(default=None, max_length=30)

    @field_validator("name", "category", "portion", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class FoodIn(FoodPatch):
    name: str = Field(min_length=1, max_length=120)


class Pick(Part):
    qty: float = Field(default=1.0, gt=0, le=foods.MAX_QTY)


class QuickMeal(BaseModel):
    items: List[Pick] = Field(min_length=1, max_length=40)
    eaten_at: Optional[datetime] = None
    meal_type: Optional[MealType] = None
    meal_id: Optional[int] = None


def _bad(e: foods.FoodError) -> HTTPException:
    return HTTPException(409 if "already exists" in str(e) else 400, str(e))


@router.get("/foods")
def list_foods():
    with db.cursor() as cur:
        return {"foods": foods.list_foods(cur)}


@router.post("/foods", status_code=201)
def create_food(body: FoodIn):
    data = body.model_dump(exclude_unset=True)
    if body.parts is not None:
        data["parts"] = [p.model_dump() for p in body.parts]
    try:
        with db.cursor() as cur:
            return foods.create_food(cur, data)
    except foods.FoodError as e:
        raise _bad(e)


@router.patch("/foods/{food_id}")
def patch_food(food_id: int, body: FoodPatch):
    ch = body.model_dump(exclude_unset=True)
    if "parts" in ch:
        ch["parts"] = [p.model_dump() for p in body.parts or []]
    try:
        with db.cursor() as cur:
            f = foods.patch_food(cur, food_id, ch)
    except foods.FoodError as e:
        raise _bad(e)
    if f is None:
        raise HTTPException(404, "food not found")
    return f


@router.delete("/foods/{food_id}")
def delete_food(food_id: int):
    with db.cursor() as cur:
        if not foods.delete_food(cur, food_id):
            raise HTTPException(404, "food not found")
    return {"deleted": food_id}


@router.post("/meals/quick", status_code=201)
def quick_meal(body: QuickMeal):
    """Log foods from the list: a new confirmed meal (or more items on ``meal_id``). Naive ``eaten_at`` is local
    time; missing means now."""
    when = body.eaten_at or datetime.now(_dt.timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=images.local_tz())
    try:
        with db.cursor() as cur:
            if body.meal_id is not None:
                cur.execute("SELECT 1 FROM meals WHERE id = %s", (body.meal_id,))
                if not cur.fetchone():
                    raise HTTPException(404, "meal not found")
            mid = foods.log_foods(cur, [(p.food_id, p.qty) for p in body.items], when, body.meal_type, body.meal_id)
            return store.get_meal(cur, mid)
    except foods.FoodError as e:
        raise _bad(e)
