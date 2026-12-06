"""Coach note for an answered debrief, written by the Claude Code CLI (text in, text out, no tools).

``write_coach_notes`` handles every answered debrief that has no note yet.
CLI: ``python -m src.coach.debrief_agent``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol


from ..nutrition.analyzer import BackendError

log = logging.getLogger("coach.debrief_agent")

DEFAULT_MODEL = "sonnet"
MAX_WORDS = 120

SYSTEM_PROMPT = (
    "You are a blunt, specific strength and endurance coach writing a short post-workout note to your "
    "athlete. Write in Hebrew, at most 120 words, plain text (no markdown, no headings, no lists). "
    "Be firm and concrete: use the real numbers you are given (kg, reps, pace, heart rate). For strength "
    "and swims compare to the previous session when the data has a vs_previous block. A run has no "
    "comparison with older runs: describe what it shows now, lap by lap (pace, cadence, power, climb), "
    "which lap was fastest or slowest, and any slowdowns listed. End with exactly one concrete focus for next time. "
    "Rules: no medical or injury advice, never suggest dropping an exercise because of a complaint, "
    "just acknowledge any pain note neutrally. Dumbbell weights are logged as the total of both "
    "dumbbells, so quote them as logged. Never invent numbers that are not in the data. "
    "You have no tools. Reply with the note text only."
)


class DebriefBackend(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, system: str) -> str:
        """Return the raw text answer. Raise BackendError on transport/CLI failure."""


@dataclass
class ClaudeCliTextBackend:
    """Claude Code CLI headless mode with all tools disabled and no permission bypass."""
    model: str = field(default_factory=lambda: os.getenv("DEBRIEF_MODEL") or DEFAULT_MODEL)
    binary: Optional[str] = None
    timeout: int = field(default_factory=lambda: int(os.getenv("DEBRIEF_CLI_TIMEOUT", "180")))
    name: str = "claude-cli"

    def command(self, system: str) -> List[str]:
        exe = self.binary or os.getenv("CLAUDE_BIN") or shutil.which("claude") or "claude"
        return [
            exe, "-p", "--output-format", "json",
            "--model", self.model,
            "--tools", "",
            "--permission-mode", "dontAsk",
            "--no-session-persistence",
            "--system-prompt", system,
        ]

    def complete(self, prompt: str, system: str) -> str:
        cmd = self.command(system)
        try:  # prompt via stdin; neutral cwd so no project files/instructions are picked up
            with tempfile.TemporaryDirectory() as cwd:
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                      timeout=self.timeout, cwd=cwd)
        except FileNotFoundError as e:
            raise BackendError("claude CLI not found (set CLAUDE_BIN)") from e
        except subprocess.TimeoutExpired as e:
            raise BackendError(f"claude CLI timed out after {self.timeout}s") from e
        out = (proc.stdout or "").strip()
        try:
            env = json.loads(out)
        except json.JSONDecodeError:
            raise BackendError(f"claude CLI exit {proc.returncode}: non-JSON output: {(proc.stderr or out)[:300]}")
        if proc.returncode != 0 or env.get("is_error"):
            raise BackendError(f"claude CLI error: {str(env.get('result') or proc.stderr)[:300]}")
        return str(env.get("result") or "")


def default_backend() -> DebriefBackend:
    return ClaudeCliTextBackend()


def build_prompt(row: Dict[str, Any]) -> str:
    bd = row.get("breakdown") or {}
    answers = {
        "feeling_1_to_5": row.get("feeling"), "rpe_1_to_10": row.get("rpe"),
        "enjoyment_1_to_5": row.get("enjoyment"), "pain_notes": row.get("pain_notes") or None,
        "notes": row.get("notes") or None, "swim_stroke_split_percent": row.get("swim_strokes") or None,
    }
    lines = [
        f"Workout: {bd.get('activity_name') or row.get('activity_type')} ({row.get('activity_type')}) "
        f"on {row.get('activity_date')}.",
        "",
        "Exact breakdown of the session (JSON):",
        json.dumps(bd, ensure_ascii=False, default=str),
        "",
        "The athlete's answers (JSON):",
        json.dumps(answers, ensure_ascii=False, default=str),
        "",
    ]
    if row.get("exact_sets_pending") or bd.get("exact_sets_pending"):
        lines += ["Caution: the strength numbers are still the watch's PRE-EDIT recording and may be wrong. "
                  "Say briefly that they are provisional.", ""]
    if (bd.get("kind") == "swim") and not row.get("swim_strokes"):
        lines += ["No stroke split was reported, do not guess strokes.", ""]
    if bd.get("kind") == "running":
        lines += ["This is a run: use the laps and slowdowns in the breakdown (the laps the athlete pressed on "
                  "the watch; tiny laps are button presses, ignore them). Do not compare with previous runs. "
                  "If there are no laps, say only what the averages show.", ""]
    lines.append("Write the coach note now (Hebrew, max 120 words).")
    return "\n".join(lines)


def clean_note(text: str) -> str:
    t = (text or "").strip()
    fence = re.search(r"```(?:\w+)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    return t


def write_coach_notes(backend: Optional[DebriefBackend] = None, limit: int = 20) -> Dict[str, int]:
    """Write a note for answered debriefs without one.  One failure does not stop the rest."""
    from ..nutrition import db

    backend = backend or default_backend()
    with db.cursor() as cur:
        cur.execute("SELECT * FROM workout_debriefs WHERE status = 'answered' AND coach_note IS NULL "
                    "ORDER BY activity_date, id LIMIT %s", (int(limit),))
        rows = list(cur.fetchall())
    written = failed = 0
    for row in rows:
        try:
            note = clean_note(backend.complete(build_prompt(row), SYSTEM_PROMPT))
            if not note:
                raise BackendError("empty coach note")
            with db.cursor() as cur:  # only if still unanswered-by-agent (re-answer/refresh may have raced)
                cur.execute("UPDATE workout_debriefs SET coach_note = %s, coach_note_at = NOW(), "
                            "coach_note_model = %s WHERE id = %s AND coach_note IS NULL AND status = 'answered'",
                            (note, getattr(backend, "model", None), row["id"]))
                written += cur.rowcount
        except Exception as e:  # noqa: BLE001
            failed += 1
            log.warning("coach note for debrief %s failed: %s", row["id"], e)
    return {"found": len(rows), "written": written, "failed": failed}


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    from ..nutrition import db
    from .debrief_schema import ensure_debrief_schema

    with db.cursor() as cur:
        ensure_debrief_schema(cur)
    res = write_coach_notes()
    print(f"coach notes: found={res['found']} written={res['written']} failed={res['failed']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
