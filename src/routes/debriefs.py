"""Post-workout debriefs API: list/read, answer, skip, scan, recompute (see ``src/coach``)."""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from psycopg2.extras import Json
from pydantic import BaseModel, Field, model_validator

from ..coach import debriefs as svc
from ..nutrition import db

router = APIRouter(prefix="/api/v1", tags=["debriefs"])


class AnswerIn(BaseModel):
    feeling: int = Field(ge=1, le=5)
    rpe: int = Field(ge=1, le=10)
    enjoyment: int = Field(ge=1, le=5)
    pain_notes: Optional[str] = Field(default=None, max_length=2000)
    notes: Optional[str] = Field(default=None, max_length=4000)
    swim_strokes: Optional[Dict[str, float]] = None

    @model_validator(mode="after")
    def _strokes(self):
        s = self.swim_strokes
        if s is None:
            return self
        bad = [k for k in s if k not in svc.SWIM_STROKES]
        if bad:
            raise ValueError(f"unknown strokes: {bad}")
        if any(v < 0 or v > 100 for v in s.values()):
            raise ValueError("stroke percentages must be between 0 and 100")
        if abs(sum(s.values()) - 100) > 1:
            raise ValueError("swim_strokes must sum to 100 (+-1)")
        return self


def _get_or_404(cur, debrief_id: int) -> Dict[str, Any]:
    row = svc.fetch_debrief(cur, debrief_id)
    if not row:
        raise HTTPException(404, "debrief not found")
    return row


@router.get("/debriefs")
def list_debriefs(status: Literal["pending", "answered", "skipped", "all"] = "pending",
                  limit: int = Query(50, ge=1, le=500)):
    with db.cursor() as cur:
        rows = svc.list_debriefs(cur, status, limit)
    return {"debriefs": rows, "count": len(rows)}


@router.post("/debriefs/scan")
def scan_debriefs(days: int = Query(3, ge=1, le=60)):
    with db.cursor() as cur:
        return svc.scan(cur, days)


@router.get("/debriefs/{debrief_id}")
def get_debrief(debrief_id: int):
    with db.cursor() as cur:
        return _get_or_404(cur, debrief_id)


@router.post("/debriefs/{debrief_id}/answer")
def answer_debrief(debrief_id: int, body: AnswerIn):
    with db.cursor() as cur:
        row = _get_or_404(cur, debrief_id)
        if body.swim_strokes is not None and "swim" not in (row.get("activity_type") or "").lower():
            raise HTTPException(422, "swim_strokes only applies to swim activities")
        # a (re-)answer invalidates any earlier coach note, the agent writes a new one
        cur.execute(
            "UPDATE workout_debriefs SET status = 'answered', answered_at = NOW(), feeling = %s, rpe = %s, "
            "enjoyment = %s, pain_notes = %s, notes = %s, swim_strokes = %s, coach_note = NULL, "
            "coach_note_at = NULL, coach_note_model = NULL WHERE id = %s",
            (body.feeling, body.rpe, body.enjoyment, (body.pain_notes or "").strip() or None,
             (body.notes or "").strip() or None,
             Json(body.swim_strokes) if body.swim_strokes is not None else None, debrief_id))
        return svc.fetch_debrief(cur, debrief_id)


@router.post("/debriefs/{debrief_id}/skip")
def skip_debrief(debrief_id: int):
    with db.cursor() as cur:
        row = _get_or_404(cur, debrief_id)
        if row["status"] == "answered":
            raise HTTPException(409, "debrief already answered")
        cur.execute("UPDATE workout_debriefs SET status = 'skipped' WHERE id = %s", (debrief_id,))
        return svc.fetch_debrief(cur, debrief_id)


@router.post("/debriefs/{debrief_id}/recompute")
def recompute_debrief(debrief_id: int):
    with db.cursor() as cur:
        row = _get_or_404(cur, debrief_id)
        svc.recompute(cur, row["activity_id"])
        return svc.fetch_debrief(cur, debrief_id)
