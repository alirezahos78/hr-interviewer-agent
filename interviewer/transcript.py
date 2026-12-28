"""Persist interview transcripts so sessions survive process exit.

Every interview/demo run gets a timestamped folder under ``sessions/``
holding ``transcript.md`` (human-readable, for quoting in reports),
``transcript.json`` (full message array plus coverage-board state), and
``report.md`` (the wrap-up report). Files are rewritten after every turn,
so quitting, EOF, Ctrl-C, or a crash still leaves the conversation on
disk. Only the model name and API base URL are recorded as metadata;
the API key is never written anywhere.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .settings import PROJECT_ROOT

DEFAULT_SESSIONS_DIR = PROJECT_ROOT / "sessions"

# Internal instructions injected mid-turn (validation corrections,
# forced final reply) travel as user-role messages with this prefix:
# some providers reject requests whose history ends with a model
# (assistant) turn, and a trailing system message after an assistant
# reply still leaves the model turn last once system text is lifted
# out. The prefix keeps transcripts from attributing the note to the
# candidate.
SYSTEM_NOTE_PREFIX = "[System note to the interviewer, not from the candidate] "


def _citations_in_tool_result(content: str) -> list[str]:
    """Pull citation strings out of a lookup_knowledge tool result."""
    try:
        hits = json.loads(content).get("hits", [])
    except (ValueError, AttributeError):
        return []
    return [h["citation"] for h in hits if isinstance(h, dict) and h.get("citation")]


def render_transcript_markdown(metadata: dict, messages: list[dict]) -> str:
    """Render the message array as a readable, quotable transcript."""
    lines = [f"# Interview transcript: {metadata.get('candidate_name', '?')} "
             f"for {metadata.get('role_title', '?')}", ""]
    for label, key in [("Role", "role"), ("Candidate", "candidate"),
                       ("Mode", "mode"), ("Model", "model"),
                       ("API base URL", "base_url"), ("Started", "started_at"),
                       ("Scenario", "scenario_id"), ("Result", "result"),
                       ("Retriever", "retriever")]:
        if metadata.get(key):
            lines.append(f"- {label}: {metadata[key]}")
    lines += ["", "## Conversation", ""]
    first_system = True
    for message in messages:
        role = message.get("role")
        content = (message.get("content") or "").strip()
        if role == "system":
            if first_system:
                first_system = False
                lines += ["> System prompt and session context omitted "
                          "(see transcript.json).", ""]
            elif content:
                lines += ["> Planner directive:", ">",
                          *[f"> {line}" for line in content.splitlines()], ""]
        elif role == "user" and content.startswith(SYSTEM_NOTE_PREFIX):
            note = content[len(SYSTEM_NOTE_PREFIX):]
            lines += ["> System note:", ">",
                      *[f"> {line}" for line in note.splitlines()], ""]
        elif role == "user":
            lines += [f"**Candidate:** {content}", ""]
        elif role == "assistant":
            if content:
                lines += [f"**Interviewer:** {content}", ""]
            for call in message.get("tool_calls") or []:
                fn = call.get("function", {})
                lines += [f"> Tool call: `{fn.get('name')}` "
                          f"arguments: `{fn.get('arguments')}`", ""]
        elif role == "tool":
            citations = _citations_in_tool_result(content)
            note = (f"retrieved: {', '.join(citations)}" if citations
                    else content[:200])
            lines += [f"> Tool result: {note}", ""]
    return "\n".join(lines).rstrip() + "\n"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class SessionRecorder:
    """Owns one session folder and rewrites its files on every save."""

    def __init__(self, session, out_dir: str | Path | None = None,
                 model: str = "", base_url: str = "", kind: str = "interview",
                 now: datetime | None = None):
        self.session = session
        started = now or datetime.now().astimezone()
        stamp = started.strftime("%Y-%m-%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-",
                      f"{stamp}_{session.role.slug}_{session.candidate.slug}")
        root = Path(out_dir) if out_dir else DEFAULT_SESSIONS_DIR
        folder = root / slug
        suffix = 2
        while folder.exists():
            folder = root / f"{slug}-{suffix}"
            suffix += 1
        folder.mkdir(parents=True)
        self.folder = folder
        self.metadata = {
            "kind": kind,
            "role": session.role.slug,
            "role_title": session.role.title,
            "candidate": session.candidate.slug,
            "candidate_name": session.candidate.name,
            "mode": session.mode,
            "model": model,
            "base_url": base_url,
            "started_at": started.isoformat(timespec="seconds"),
            "retriever": session.index.retriever,
        }

    @property
    def transcript_md(self) -> Path:
        return self.folder / "transcript.md"

    @property
    def transcript_json(self) -> Path:
        return self.folder / "transcript.json"

    @property
    def report_md(self) -> Path:
        return self.folder / "report.md"

    def paths(self) -> list[Path]:
        return [self.transcript_md, self.transcript_json, self.report_md]

    def save(self) -> list[Path]:
        session = self.session
        _write_atomic(self.transcript_md, render_transcript_markdown(
            self.metadata, session.messages))
        payload = {
            "metadata": self.metadata,
            "messages": session.messages,
            "coverage_board": session.board.snapshot(),
            "tool_trace": list(session.tool_trace),
            "validation_trace": list(
                getattr(session, "validation_trace", [])),
        }
        _write_atomic(self.transcript_json,
                      json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        _write_atomic(self.report_md, session.report_markdown())
        return self.paths()
