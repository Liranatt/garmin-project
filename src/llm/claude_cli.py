"""Run the Claude Code CLI headless (`claude -p`) and return its parsed JSON envelope.

Standard library only, so it can move to a shared kit unchanged. Auth is whatever login the CLI already has
(subscription); the prompt goes through stdin because variadic flags would swallow a positional prompt.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

log = logging.getLogger("llm.claude_cli")


class ClaudeCliError(RuntimeError):
    """CLI missing, timed out, exited non-zero or returned unparsable output."""


def binary_path(binary: Optional[str] = None) -> str:
    return binary or os.getenv("CLAUDE_BIN") or shutil.which("claude") or "claude"


def build_command(system_prompt: str, model: str, tools: str = "", add_dirs: Sequence = (),
                  binary: Optional[str] = None) -> List[str]:
    """`tools` is the CLI tool list ("" = no tools, "Read" = read-only). Never bypasses permissions."""
    cmd = [binary_path(binary), "-p", "--output-format", "json", "--model", model, "--tools", tools]
    if tools:
        cmd += ["--allowedTools", tools]
    cmd += ["--permission-mode", "dontAsk"]
    for d in add_dirs:
        cmd += ["--add-dir", str(d)]
    cmd += ["--no-session-persistence", "--system-prompt", system_prompt]
    return cmd


def run(prompt: str, system_prompt: str, model: str, tools: str = "", add_dirs: Sequence = (),
        timeout: int = 180, cwd: Optional[Path] = None, binary: Optional[str] = None) -> Dict[str, Any]:
    """Run one headless turn and return the CLI's JSON envelope (`result`, `total_cost_usd`, `num_turns`, ...).

    `cwd=None` runs in an empty temp dir so no project files or instructions are picked up.
    Raises ClaudeCliError on any failure.
    """
    cmd = build_command(system_prompt, model, tools, add_dirs, binary)

    def _go(workdir: str) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              timeout=timeout, cwd=workdir)

    try:
        if cwd is not None:
            proc = _go(str(cwd))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                proc = _go(tmp)
    except FileNotFoundError as e:
        raise ClaudeCliError("claude CLI not found (set CLAUDE_BIN)") from e
    except subprocess.TimeoutExpired as e:
        raise ClaudeCliError(f"claude CLI timed out after {timeout}s") from e
    out = (proc.stdout or "").strip()
    try:
        env = json.loads(out)
    except json.JSONDecodeError:
        raise ClaudeCliError(f"claude CLI exit {proc.returncode}: non-JSON output: {(proc.stderr or out)[:300]}")
    if proc.returncode != 0 or env.get("is_error"):
        raise ClaudeCliError(f"claude CLI error: {str(env.get('result') or proc.stderr)[:300]}")
    log.info("claude cli model=%s cost_usd=%s turns=%s", model, env.get("total_cost_usd"), env.get("num_turns"))
    return env
