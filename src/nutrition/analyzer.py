"""Dietitian-grade meal analysis.

``VisionBackend`` is a tiny interface; ``ClaudeCliBackend`` drives the Claude Code CLI in
headless mode (subscription login, no API key).  An Anthropic-SDK backend can implement the
same ``complete`` method later.  This module is DB-free; persistence lives in ``runner.py``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

log = logging.getLogger("nutrition.analyzer")

MEAL_TYPES = ("breakfast", "lunch", "dinner", "snack", "drink", "other")
DEFAULT_MODEL = "sonnet"


class AnalysisError(RuntimeError):
    pass


class BackendError(AnalysisError):
    pass


# ---- output schema -------------------------------------------------------------------------

class ItemOut(BaseModel):
    name: str = Field(min_length=1)
    grams: Optional[float] = Field(default=None, ge=0)
    kcal: float = Field(ge=0)
    protein_g: float = Field(default=0, ge=0)
    carbs_g: float = Field(default=0, ge=0)
    fat_g: float = Field(default=0, ge=0)
    fiber_g: float = Field(default=0, ge=0)
    water_ml: Optional[float] = Field(default=None, ge=0)
    confidence: float = Field(ge=0, le=1)
    source: Literal["estimate", "label", "recipe", "weighed"] = "estimate"
    locked: bool = False
    notes: Optional[str] = None

    @field_validator("protein_g", "carbs_g", "fat_g", "fiber_g", mode="before")
    @classmethod
    def _none_is_zero(cls, v):
        return 0 if v is None else v

    @model_validator(mode="after")
    def _exact_sources_locked(self):
        if self.source in ("label", "weighed"):
            self.locked = True
        return self


class MealAnalysis(BaseModel):
    meal_type: Literal["breakfast", "lunch", "dinner", "snack", "drink", "other"] = "other"
    items: List[ItemOut] = Field(default_factory=list)
    clarifying_question: Optional[str] = None
    notes: Optional[str] = None

    @field_validator("clarifying_question", mode="before")
    @classmethod
    def _blank_question(cls, v):
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v


def parse_analysis(text: str) -> MealAnalysis:
    """Extract the JSON object from model text (tolerates code fences / prose) and validate."""
    t = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found in output")
    try:
        data = json.loads(t[start:end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e
    try:
        return MealAnalysis.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"schema violation: {e.errors(include_url=False)[:5]}") from e


# ---- prompt ----------------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert registered dietitian doing precise food logging. The owner's captions decide what was "
    "eaten; the photos size portions and show nutrition labels. "
    "You only have the Read tool; use it to look at every photo path you are given. "
    "Never run commands. Reply with ONE JSON object and nothing else (no prose, no code fences)."
)

SYSTEM_PROMPT_TEXT = (
    "You are an expert registered dietitian doing precise food logging from the owner's written description "
    "of a meal (there are no photos). You have no tools; never run commands. "
    "Reply with ONE JSON object and nothing else (no prose, no code fences)."
)

SCHEMA_HELP = """{
  "meal_type": "breakfast|lunch|dinner|snack|drink|other",
  "items": [
    {"name": str, "grams": number|null, "kcal": number, "protein_g": number, "carbs_g": number,
     "fat_g": number, "fiber_g": number, "water_ml": number|null (drinks only; volume of water content),
     "confidence": number 0-1, "source": "estimate|label|recipe|weighed", "locked": bool,
     "notes": str|null}
  ],
  "clarifying_question": str|null,
  "notes": str|null
}"""


LABEL_RULE = (
    "Nutrition labels: a photo of a package or a nutrition table is the label of the captioned item it belongs "
    "to (e.g. a caption \"the juice's values\" -> the juice item). Read the table row by row: tie every number to "
    "its row name and to its column (per 100 g / per 100 ml / per unit or serving). Rows in mg (sodium, "
    "cholesterol, calcium) are not grams; never take a number from a neighbouring row. Use the label's values "
    "exactly, scaled to the amount eaten (the per-unit column when one unit was eaten), source \"label\", locked "
    "true, confidence 1, and quote the per-100 values you used in notes. If a number the owner wrote (e.g. "
    "\"20 g protein\") disagrees with your reading, re-read the label; if it still disagrees, use the owner's "
    "number and say so in notes. Never guess a digit you cannot read: say so in notes and lower the confidence. "
    "For a named product without a label photo, use typical values for that exact product.")


def _clean(s: Optional[str]) -> Optional[str]:
    s = (s or "").strip()
    return s or None


def build_prompt(photo_paths: List[str], caption: Optional[str] = None, answer: Optional[str] = None,
                 prior_question: Optional[str] = None, locked_items: Optional[List[dict]] = None,
                 eaten_at: Optional[str] = None, correction: Optional[str] = None,
                 known_foods: Optional[List[dict]] = None,
                 photo_captions: Optional[List[Optional[str]]] = None) -> str:
    """Caption-first prompt. ``photo_captions`` are the owner's captions per photo (same order as the photos);
    ``caption`` is the meal's caption (the photo captions joined, or text the owner wrote for the whole meal)."""
    text_only = not photo_paths
    caps = [_clean(c) for c in (photo_captions or [])][:len(photo_paths)]
    caps += [None] * (len(photo_paths) - len(caps))
    meal_caption = _clean(caption)
    if meal_caption and any(caps):
        # the meal caption is usually just the photo captions joined with "; " -> don't repeat it
        if all(part.strip() in caps for part in meal_caption.split(";") if part.strip()):
            meal_caption = None
    captioned = bool(meal_caption) or any(caps)

    if text_only:
        lines = [
            "Log this meal/snack/drink (one eating occasion). There are no photos: the owner's description "
            "below is the only source of information.",
            f'Owner\'s description: "{meal_caption}"' if meal_caption else "Owner's description: (none)",
        ]
    else:
        lines = ["Log this meal/snack/drink (one eating occasion) from the photos below."]
        if captioned:
            lines += [
                "THE OWNER'S CAPTIONS ARE THE ONLY SOURCE OF TRUTH FOR WHAT WAS EATEN. The owner writes a caption "
                "under each photo, usually a detailed one (products, brands, counts, how much of what is shown "
                "was eaten). The photos are only for sizing portions the captions leave out and for reading "
                "nutrition labels.",
            ]
        lines.append("Photos (Read every one), each with the owner's caption for that photo:")
        for i, (p, c) in enumerate(zip(photo_paths, caps), start=1):
            lines += [f"Photo {i}: {p}", f'  Caption: "{c}"' if c else "  Caption: (none)"]
        if meal_caption:
            lines.append(f'Owner\'s caption for the whole meal: "{meal_caption}"')
    if eaten_at:
        lines.append(f"Local time eaten: {eaten_at}")
    if prior_question and answer:
        lines.append(f'You previously asked: "{prior_question}"')
    if answer:
        lines.append(f'Owner\'s answer: "{answer}" (as true as the captions; do NOT ask another question)')

    common_tail = [
        "Per item give kcal, protein_g, carbs_g, fat_g, fiber_g; for drinks also water_ml. Macros must be "
        "consistent with kcal (4/4/9 kcal per g).",
        "confidence 0-1 per item. Be honest; use <0.5 when an amount is unclear. meal_type = best guess from "
        "the food and the time.",
        "clarifying_question: AT MOST ONE, only when the owner's text is ambiguous in a way that changes the "
        "calories a lot (e.g. which dish a fraction refers to when that is not clear). Never ask what a "
        "captioned food is. Otherwise null.",
        "notes, per item and for the meal: short, in Hebrew. Say which of the owner's words and which label "
        "values you used, and any assumption.",
    ]
    if captioned:
        method = [
            "Read every caption word by word FIRST and list every food, drink and product it names, with all its "
            "details (brand, product, kind, how it was made, counts, how much of it was eaten). Each one becomes "
            "an item named the way the caption names it (same language: Hebrew stays Hebrew). The caption is the "
            "SOURCE OF TRUTH: never drop, rename or reinterpret a captioned food because of how it looks; never "
            "replace a captioned food with what it looks like in the photo.",
            "Add nothing the owner did not write: no cooking oil, butter, dressing, sauce, sugar or side dish "
            "unless the text names it. When the text names a preparation that needs fat (e.g. \"fried in oil\") "
            "without an amount, estimate the amount and say so in notes."
            + ("" if text_only else " A photo with no caption: log only what is clearly visible in it, "
               "confidence at most 0.5."),
            "Amounts: counts, grams, ml and fractions the owner wrote are exact (source \"weighed\" and locked "
            "true when they give the weight or volume). Apply a fraction to the whole it refers to (e.g. \"half "
            "of a salad of 2 cucumbers\" = 1 cucumber). "
            + ("Only where no amount is written, use a typical serving and lower the confidence."
               if text_only else
               "Only where no amount is written, size the portion from the photo (plate, bowl, cutlery, "
               "packaging, hands) and name the reference in notes."),
            "For a home-made dish the owner names, estimate it from a typical recipe for that dish (source "
            "\"recipe\") and say which recipe assumptions you used in notes.",
        ]
        if not text_only:
            method.append(LABEL_RULE)
    else:
        method = [
            "There is no caption: identify every food and drink clearly visible (also condiments and drinks).",
            "Estimate grams per item from visual references (plate/bowl size, cutlery, packaging, hands, known "
            "product sizes) and name the reference in notes.",
            "Add cooking oil, dressing or sauce only when the food visibly has it (fried coating, oil sheen, "
            "dressing), as separate items, and say so in notes.",
            LABEL_RULE,
        ]
    method += common_tail
    method.append("If the owner's text is not about food or drink, return no items and explain in notes. Never "
                  "invent food." if text_only else
                  "A photo that is neither food, drink nor a label: ignore it and say so in notes. Never invent "
                  "food.")
    lines += ["", "Method:", *[f"{i}. {m}" for i, m in enumerate(method, start=1)]]
    if locked_items:
        lines += [
            "",
            "These items are already fixed by the user. Do NOT include them in your output "
            "and do not double count them:",
            json.dumps(locked_items, ensure_ascii=False),
        ]
    if known_foods:
        lines += [
            "",
            "Foods the owner corrected in earlier meals, values per 100 g (their own recipes and products). "
            "When this meal has one of them, use these values scaled to the grams eaten, source \"recipe\", "
            "and keep the owner's name for it:",
            json.dumps(known_foods, ensure_ascii=False),
        ]
    lines += ["", "Output schema:", SCHEMA_HELP]
    if correction:
        lines += ["", f"Your previous reply was rejected ({correction}). Return ONLY a valid JSON "
                      "object matching the schema."]
    return "\n".join(lines)


# ---- backends --------------------------------------------------------------------------------

class VisionBackend(Protocol):
    name: str

    def complete(self, prompt: str, system: str, photo_dir: Path) -> str:
        """Return the model's raw text answer. Raise BackendError on transport/CLI failure."""


def cli_available(binary: Optional[str] = None) -> bool:
    """True when the Claude Code CLI can run in this process. On the server only the analyst job containers have
    it; the api container does not, so on-demand analysis there is left to the meal-check job."""
    exe = binary or os.getenv("CLAUDE_BIN") or "claude"
    return Path(exe).is_file() or shutil.which(exe) is not None


@dataclass
class ClaudeCliBackend:
    """Claude Code CLI headless mode, Read-only, no permission bypass."""
    model: str = field(default_factory=lambda: os.getenv("MEAL_MODEL") or DEFAULT_MODEL)
    binary: Optional[str] = None
    timeout: int = int(os.getenv("MEAL_CLI_TIMEOUT", "420"))
    name: str = "claude-cli"
    last_meta: Dict[str, Any] = field(default_factory=dict)

    def command(self, system: str, photo_dir: Path) -> List[str]:
        exe = self.binary or os.getenv("CLAUDE_BIN") or shutil.which("claude") or "claude"
        return [
            exe, "-p", "--output-format", "json",
            "--model", self.model,
            "--tools", "Read",
            "--allowedTools", "Read",
            "--permission-mode", "dontAsk",
            "--add-dir", str(photo_dir),
            "--no-session-persistence",
            "--system-prompt", system,
        ]

    def complete(self, prompt: str, system: str, photo_dir: Path) -> str:
        cmd = self.command(system, photo_dir)
        try:  # prompt goes via stdin (variadic flags would swallow a positional prompt)
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                timeout=self.timeout, cwd=str(photo_dir),
            )
        except FileNotFoundError as e:
            raise BackendError("claude CLI not found (set CLAUDE_BIN)") from e
        except subprocess.TimeoutExpired as e:
            raise BackendError(f"claude CLI timed out after {self.timeout}s") from e
        out = (proc.stdout or "").strip()
        try:
            env = json.loads(out)
        except json.JSONDecodeError:
            raise BackendError(f"claude CLI exit {proc.returncode}: non-JSON output: "
                               f"{(proc.stderr or out)[:300]}")
        if proc.returncode != 0 or env.get("is_error"):
            raise BackendError(f"claude CLI error: {str(env.get('result') or proc.stderr)[:300]}")
        self.last_meta = {k: env.get(k) for k in ("total_cost_usd", "duration_ms", "num_turns")}
        return str(env.get("result") or "")


def default_backend() -> VisionBackend:
    return ClaudeCliBackend()


# ---- orchestration ---------------------------------------------------------------------------

def analyze_meal(backend: VisionBackend, photo_paths: List[Path], *, caption: Optional[str] = None,
                 answer: Optional[str] = None, prior_question: Optional[str] = None,
                 locked_items: Optional[List[dict]] = None, eaten_at: Optional[str] = None,
                 known_foods: Optional[List[dict]] = None,
                 photo_captions: Optional[List[Optional[str]]] = None) -> MealAnalysis:
    """Run the backend; one retry when the output is not valid JSON for the schema."""
    system = SYSTEM_PROMPT
    if photo_paths:
        photo_dir = Path(os.path.commonpath([str(p.parent) for p in photo_paths]))
    elif (caption or "").strip():
        import tempfile

        from .images import photos_root
        root = photos_root()
        photo_dir = root if root.is_dir() else Path(tempfile.gettempdir())
        system = SYSTEM_PROMPT_TEXT
    else:
        raise AnalysisError("meal has no photos and no description")
    paths = [str(p) for p in photo_paths]
    correction = None
    last_err = ""
    for attempt in range(2):
        prompt = build_prompt(paths, caption, answer, prior_question, locked_items, eaten_at, correction,
                              known_foods, photo_captions)
        text = backend.complete(prompt, system, photo_dir)
        try:
            result = parse_analysis(text)
            if answer:
                result.clarifying_question = None
            return result
        except ValueError as e:
            last_err = str(e)
            correction = last_err[:300]
            log.warning("invalid analysis output (attempt %d): %s", attempt + 1, last_err)
    raise AnalysisError(f"invalid model output after retry: {last_err}")
