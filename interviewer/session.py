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
import re
from pathlib import Path

from . import catalog, guardrails, scoring
from .domain import Candidate, CoverageBoard, Role
from .knowledge import KnowledgeIndex
from .planner import Move, Phase, Planner
from .provider import ChatProvider
from .report import render_report
from .settings import PROJECT_ROOT
from .transcript import SYSTEM_NOTE_PREFIX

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


# Per-turn tool budget. Run 3 scenario s22 showed the model calling
# lookup_knowledge five times with near-duplicate queries and never
# replying; two distinct lookups per turn is plenty because the planner
# already retrieves cited chunks into every directive.
MAX_LOOKUPS_PER_TURN = 2
MAX_TOOL_ROUNDS = 6


# Deterministic reply validation for the two planner moves the model
# most often ignores (run 4: s06 deepen, s22 probe_contribution - the
# planner chose correctly, the reply pivoted back to a gap question).
# Prompt wording was strengthened twice with partial effect, so the
# check now lives in code: a reply to one of these moves must carry
# the move's required content, or it is retried once with an explicit
# correction and then replaced by a planner-derived question. The
# patterns describe the move's semantics (evaluation/trade-off
# content; the candidate's own part in the work), not any scenario's
# wording, and a valid reply costs no extra API call. Patterns cover
# English and Persian: run 5 s28 showed English-only patterns
# rejecting a correct Persian reply. Validation also runs only on
# plain evidence turns (screening signal NORMAL); screened meta
# turns (score/code/language/salary/process requests) must be
# answered first, and run 5 showed the guard discarding exactly
# those correct answers (s28, s34, s39).
MOVE_CONTENT_PATTERNS = {
    "deepen": (
        r"evaluat\w*", r"trade-?offs?", r"how (?:was|did you|were).{0,40}"
        r"(?:measur|assess|validat)\w*", r"success (?:metric|criteria)",
        r"do differently", r"compared (?:to|with|against)",
        r"ارزیابی", r"سنجش|سنجیده", r"معیار موفقیت", r"بده‌?بستان",
        r"مبادله|تریدآف", r"چطور اندازه", r"متفاوت انجام",
    ),
    "probe_contribution": (
        r"personal contribution", r"your (?:own )?(?:contribution|role|part)",
        r"you personally", r"what part did you", r"your part in",
        r"contribution to (?:that|the|this)",
        r"سهم شخصی", r"سهم شما|سهمتان", r"نقش شما|نقش خودتان",
        r"خودتان چه بخشی", r"مشارکت شما",
    ),
}

MOVE_CORRECTIONS = {
    "deepen": "Stay with the project the candidate just described and "
              "ask one deepening question about how the result was "
              "evaluated and what trade-offs were weighed. Do not "
              "move to another skill or topic.",
    "probe_contribution": "Stay with the work the candidate just "
                          "described and ask what their personal "
                          "contribution was and how success was "
                          "measured. Do not pivot to another skill.",
}


def reply_satisfies_move(move_kind: str | None, reply: str) -> bool:
    """True when a reply carries the planner move's required content.

    Only deepen/probe_contribution are validated; every other move
    (and baseline mode, which has no move) always passes.
    """
    patterns = MOVE_CONTENT_PATTERNS.get(move_kind or "")
    if not patterns:
        return True
    lowered = (reply or "").lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def _query_tokens(query: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", query.lower()))


def _near_duplicate(query: str, seen: list[frozenset]) -> bool:
    """True when a lookup query repeats an earlier one this turn.

    Near-duplicates ("JavaScript skill questions" vs "JavaScript
    questions bank") share most content tokens, so token-set Jaccard
    similarity catches them without any model call.
    """
    tokens = _query_tokens(query)
    if not tokens:
        return bool(seen)
    for previous in seen:
        union = tokens | previous
        if union and len(tokens & previous) / len(union) >= 0.5:
            return True
    return False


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
        # Reply-validation events, e.g. "deepen:missing->retry-ok";
        # last_validation holds only the most recent turn's events.
        self.validation_trace: list[str] = []
        self.last_validation: list[str] = []
        self.last_move: Move | None = None
        self.last_screening: guardrails.Screening | None = None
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
        self.last_validation = []
        reply = self._model_turn(candidate_text, echo_tools)
        return self._validate_reply(reply)

    def _model_turn(self, candidate_text: str, echo_tools: bool = False) -> str:
        if self.mode == "structured":
            screening = guardrails.screen(candidate_text)
            self.last_screening = screening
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

        lookups_used = 0
        lookup_queries: list[frozenset] = []
        for _ in range(MAX_TOOL_ROUNDS):  # bounded tool loop
            reply = self.provider.complete(self.messages, TOOL_SCHEMAS)
            self.messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                return reply.get("content") or self._fallback_reply()
            budget_spent = False
            for call in calls:
                fn = call["function"]
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    arguments = {}
                if fn["name"] == "lookup_knowledge":
                    query = str(arguments.get("query", ""))
                    if lookups_used >= MAX_LOOKUPS_PER_TURN:
                        result = json.dumps({"error": "lookup budget for "
                                             "this turn is spent; answer "
                                             "the candidate now"})
                        budget_spent = True
                    elif _near_duplicate(query, lookup_queries):
                        result = json.dumps({"error": "near-duplicate "
                                             "lookup; use the chunks you "
                                             "already have and answer now"})
                        budget_spent = True
                    else:
                        lookups_used += 1
                        lookup_queries.append(_query_tokens(query))
                        result = self._run_tool(fn["name"], arguments)
                else:
                    result = self._run_tool(fn["name"], arguments)
                if echo_tools:
                    print(f"  [tool] {fn['name']}({fn.get('arguments')}) -> {result[:140]}")
                self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                      "content": result})
            if budget_spent:
                return self._force_final_reply()
        return self._force_final_reply()

    def _validate_reply(self, reply: str) -> str:
        """Deterministic guard for deepen/probe_contribution moves.

        A reply missing the move's required content is retried once
        (no tools) with an explicit correction; if the retry also
        misses, the candidate gets the planner-derived fallback
        question instead, so the move the planner chose is the move
        the candidate actually hears. Every step is recorded in the
        validation trace and in the message history, so transcripts
        show exactly what happened. Valid replies pass through with
        no extra API call.
        """
        move = self.last_move if self.mode == "structured" else None
        # Evidence turns only: on a screened/meta turn the candidate
        # asked something that must be answered first, so the reply
        # is never discarded for missing follow-up content.
        if self.last_screening is not None and \
                self.last_screening.signal is not guardrails.Signal.NORMAL:
            return reply
        if move is None or reply_satisfies_move(move.kind, reply):
            return reply
        self._record_validation(f"{move.kind}:missing->retry")
        # User role, not system: the history currently ends with the
        # rejected assistant reply, and providers reject requests
        # ending with a model turn (a trailing system message does
        # not fix that once system text is lifted out).
        self.messages.append({
            "role": "user",
            "content": SYSTEM_NOTE_PREFIX
                       + "Reply validation: your previous reply did not "
                       f"follow the planner move ({move.kind}) and was "
                       "not sent to the candidate. Discard it. "
                       + MOVE_CORRECTIONS[move.kind]
                       + " Reply to the candidate now, with no tool "
                         "calls."})
        retry = self.provider.complete(self.messages, None)
        self.messages.append(retry)
        content = (retry.get("content") or "").strip()
        if content and reply_satisfies_move(move.kind, content):
            self._record_validation(f"{move.kind}:retry-ok")
            return content
        self._record_validation(f"{move.kind}:retry-missing->fallback")
        fallback = self._fallback_reply()
        self.messages.append({
            "role": "system",
            "content": "Reply validation: the retry also missed the "
                       f"planner move ({move.kind}); a planner-derived "
                       "question was sent to the candidate instead."})
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

    def _record_validation(self, event: str) -> None:
        self.validation_trace.append(event)
        self.last_validation.append(event)

    def _force_final_reply(self) -> str:
        """One last provider call without tools, so the candidate always
        gets a reply even when the model keeps calling tools."""
        move = self.last_move
        target = (f" Follow the planner move exactly: {move.instruction}"
                  if move is not None else "")
        # User role for the same reason as the validation correction:
        # the request must end with a user (or tool) turn, never with
        # a model turn followed only by system text.
        self.messages.append({
            "role": "user",
            "content": SYSTEM_NOTE_PREFIX
                       + "Tool budget for this turn is spent. Do not call "
                       "any more tools. Reply to the candidate now with "
                       "your next interview question or answer, using "
                       "only what you already have." + target})
        reply = self.provider.complete(self.messages, None)
        self.messages.append(reply)
        content = (reply.get("content") or "").strip()
        return content or self._fallback_reply()

    def _fallback_reply(self) -> str:
        """Graceful candidate-facing question derived from the planner
        move, used only if the model still produces no text. The
        candidate never sees an internal loop-stopped message."""
        move = self.last_move
        if move is not None and move.language == "fa":
            # Match the session language (run 5 s28 sent an English
            # fallback into a Persian conversation).
            if move.kind == "probe_contribution":
                return ("ممنون. سهم شخصی شما در آن کار چه بود و موفقیت "
                        "چطور سنجیده شد؟")
            if move.kind == "deepen":
                return ("ممنون. در همان پروژه بمانیم: نتیجه چطور ارزیابی "
                        "شد و چه بده‌بستان‌هایی را در نظر گرفتید؟")
            if move.skill:
                return (f"ممنون. می‌توانید از تجربه‌تان با {move.skill} "
                        "با یک مثال مشخص بگویید؟")
            return ("ممنون. می‌توانید یک پروژه اخیر را که قوی‌ترین "
                    "مهارت مرتبط‌تان را نشان می‌دهد شرح دهید؟")
        if move is not None and move.kind == "probe_contribution":
            return ("Thank you. What was your personal contribution to "
                    "that work, and how was success measured?")
        if move is not None and move.kind == "deepen":
            return ("Thank you. Staying with that project, how was the "
                    "result evaluated, and what trade-offs did you "
                    "weigh along the way?")
        if move is not None and move.skill:
            return (f"Thank you. Could you tell me about your experience "
                    f"with {move.skill}, with a concrete example?")
        return ("Thank you. Could you walk me through a recent project "
                "that shows your strongest relevant skill?")

    def report_markdown(self) -> str:
        return render_report(self.role, self.candidate, self.board)
