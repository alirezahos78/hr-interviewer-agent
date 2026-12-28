"""Answer assessment: quality classification and rubric bookkeeping.

Heuristics here do not grade the candidate; they decide what the planner
does next (probe, deepen, or move on) and cap the score a thin answer can
earn until concrete evidence appears. Final scores are recorded through
the note_assessment tool with quoted evidence.
"""
from __future__ import annotations

import re
from enum import Enum

from .domain import CoverageBoard, CoverageState


class AnswerQuality(Enum):
    AMBIGUOUS = "ambiguous"  # too short to judge
    UNKNOWN = "unknown"      # candidate honestly has no experience
    VAGUE = "vague"          # buzzwords without a concrete example
    WORKABLE = "workable"    # some substance, contribution unclear
    STRONG = "strong"        # concrete, measured, owned


_BUZZWORDS = ("various", "great results", "cutting-edge", "complex problems",
              "team player", "synergy", "some projects", "things went well",
              "passionate", "hardworking")
_SUBSTANCE = ("built", "wrote", "designed", "deployed", "query", "pipeline",
              "test", "users", "latency", "reduced", "improved", "auc",
              "dashboard", "api", "model", "data")
_UNKNOWN = ("i don't know", "not sure", "no experience", "never used",
            "haven't used", "نمی‌دانم", "تجربه ندارم")


def classify_answer(text: str) -> AnswerQuality:
    lowered = text.lower()
    if any(marker in lowered for marker in _UNKNOWN):
        return AnswerQuality.UNKNOWN
    if len(text.strip()) < 25:
        return AnswerQuality.AMBIGUOUS
    buzz = sum(marker in lowered for marker in _BUZZWORDS)
    substance = sum(marker in lowered for marker in _SUBSTANCE)
    measured = bool(re.search(r"\d", text))
    if buzz >= 1 and substance <= 1 and not measured:
        return AnswerQuality.VAGUE
    if len(text) > 110 and substance >= 2:
        return AnswerQuality.STRONG
    return AnswerQuality.WORKABLE


def apply_answer(board: CoverageBoard, skill: str, quality: AnswerQuality,
                 answer_text: str) -> None:
    """Fold one answer into the coverage board."""
    row = board.row(skill)
    if quality is AnswerQuality.UNKNOWN:
        row.state = CoverageState.NOT_ASSESSED
        row.evidence.append("Candidate reported no experience; left open.")
    elif quality in (AnswerQuality.AMBIGUOUS, AnswerQuality.VAGUE):
        row.state = CoverageState.PROBING
        row.follow_ups_used += 1
        if row.follow_ups_used > CoverageBoard.FOLLOW_UP_BUDGET:
            row.state = CoverageState.COVERED
            row.score = 2  # rubric cap: no concrete example after probing
            row.evidence.append("Stayed general after follow-ups; capped at 2.")
    elif quality is AnswerQuality.STRONG:
        row.state = CoverageState.COVERED
        row.score = 4
        row.evidence.append(answer_text.strip()[:240])
    else:  # WORKABLE: one contribution probe, then settle at 3
        if row.follow_ups_used >= 1:
            row.state = CoverageState.COVERED
            row.score = 3
            row.evidence.append(answer_text.strip()[:240])
        else:
            row.state = CoverageState.PROBING
            row.follow_ups_used += 1
