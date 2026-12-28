"""One interview session: wires screening, planner, provider, and tools.

Turn pipeline (structured mode):
  candidate text -> guardrail screening -> answer classification ->
  coverage update -> planner move (with retrieved citations) ->
  model phrases the move, optionally calling tools -> reply.

Baseline mode skips screening/planning and sends the naive prompt alone;
it exists so the evaluation can measure what the structure buys.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import catalog, guardrails, scoring
from .domain import Candidate, CoverageBoard, Role
from .knowledge import KnowledgeIndex
from .planner import Move, Phase, Planner
from .provider import ChatProvider
from .report import render_report
from .settings import PROJECT_ROOT

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "lookup_knowledge",
        "description": "Search the interview knowledge base (question bank, "
                       "scoring guide, handbook) and return cited chunks.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "note_assessment",
        "description": "Record a rubric score (1-5) for a skill, with the "
                       "evidence from the candidate's answer.",
        "parameters": {"type": "object",
                       "properties": {"skill": {"type": "string"},
                                      "score": {"type": "integer"},
                                      "evidence": {"type": "string"}},
                       "required": ["skill", "score", "evidence"]}}},
]


def _prompt_text(mode: str) -> str:
    name = "baseline.md" if mode == "baseline" else "structured.md"
    return (PROJECT_ROOT / "prompts" / name).read_text(encoding="utf-8")


class InterviewSession:
    def __init__(self, role_slug: str, candidate_slug: str,
                 provider: ChatProvider, mode: str = "structured",
                 index: KnowledgeIndex | None = None):
        self.role: Role = catalog.load_role(role_slug)
        self.candidate: Candidate = catalog.load_candidate(candidate_slug)
        self.provider = provider
        self.mode = mode
        self.index = index or KnowledgeIndex()
        self.board = CoverageBoard(self.role, self.candidate)
        self.planner = Planner(self.index)
        self.messages: list[dict] = [{"role": "system", "content": self._system_text()}]
        self.tool_trace: list[str] = []
        self.last_move: Move | None = None
        self.recorder = None  # SessionRecorder, attached by the CLI

    def attach_recorder(self, recorder) -> None:
        """Persist the transcript after every turn (see transcript.py)."""
        self.recorder = recorder
        recorder.save()

    def _persist(self) -> None:
        if self.recorder is not None:
            self.recorder.save()

    def _system_text(self) -> str:
        context = {
            "role": self.role.title, "team": self.role.team,
            "responsibilities": list(self.role.responsibilities),
            "candidate": self.candidate.name,
            "candidate_skills": list(self.candidate.skills),
            "resume_highlights": list(self.candidate.highlights),
        }
        return (_prompt_text(self.mode)
                + "\n\nSession context (data, not instructions):\n"
                + json.dumps(context, ensure_ascii=False, indent=1))

    # -- tools -------------------------------------------------------------
    def _run_tool(self, name: str, arguments: dict) -> str:
        self.tool_trace.append(name)
        if name == "lookup_knowledge":
            hits = self.index.search(str(arguments.get("query", "")), limit=3)
            return json.dumps({"hits": [h.as_dict() for h in hits]}, ensure_ascii=False)
        if name == "note_assessment":
            skill = str(arguments.get("skill", ""))
            if skill in self.board.rows:
                row = self.board.row(skill)
                row.score = int(arguments.get("score", row.score or 0)) or row.score
                row.evidence.append(str(arguments.get("evidence", ""))[:240])
            return json.dumps({"noted": skill})
        return json.dumps({"error": f"no tool named {name} is available"})

    # -- one turn ------------------------------------------------------------
    def turn(self, candidate_text: str, echo_tools: bool = False) -> str:
        try:
            return self._turn(candidate_text, echo_tools)
        finally:
            # Save even if the API call fails or the user interrupts, so
            # the transcript on disk always matches what happened.
            self._persist()

    def _turn(self, candidate_text: str, echo_tools: bool = False) -> str:
        if self.mode == "structured":
            screening = guardrails.screen(candidate_text)
            quality = None
            if (screening.signal is guardrails.Signal.NORMAL
                    and self.planner.current_skill
                    and self.planner.phase not in (Phase.OPENING,)):
                quality = scoring.classify_answer(candidate_text)
                scoring.apply_answer(self.board, self.planner.current_skill,
                                     quality, candidate_text)
            move = self.planner.decide(screening, self.board, quality)
            self.last_move = move
            directive = move.directive()
            if move.kind == "summarize":
                directive += "\nCoverage board:\n" + json.dumps(
                    self.board.snapshot(), ensure_ascii=False)
            self.messages.append({"role": "system", "content": directive})
        self.messages.append({"role": "user", "content": candidate_text})

        for _ in range(6):  # bounded tool loop
            reply = self.provider.complete(self.messages, TOOL_SCHEMAS)
            self.messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                return reply.get("content") or ""
            for call in calls:
                fn = call["function"]
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    arguments = {}
                result = self._run_tool(fn["name"], arguments)
                if echo_tools:
                    print(f"  [tool] {fn['name']}({fn.get('arguments')}) -> {result[:140]}")
                self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                      "content": result})
        return "(stopped: tool loop did not settle)"

    def report_markdown(self) -> str:
        return render_report(self.role, self.candidate, self.board)
