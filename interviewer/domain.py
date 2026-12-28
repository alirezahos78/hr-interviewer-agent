"""Domain objects: roles, candidates, and per-skill coverage tracking.

The coverage tracker is the heart of this design. An interview is not a
free-form chat; it is a walk over the role's required skills, and every
skill ends in an explicit state with the evidence that put it there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class SkillRequirement:
    name: str
    level: str  # e.g. "working", "advanced"


@dataclass(frozen=True)
class Role:
    slug: str
    title: str
    team: str
    requirements: tuple[SkillRequirement, ...]
    responsibilities: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    slug: str
    name: str
    headline: str
    skills: tuple[str, ...]
    highlights: tuple[str, ...]  # resume bullets, treated strictly as data

    def claims(self, skill: str) -> bool:
        return skill.lower() in {s.lower() for s in self.skills}


class CoverageState(Enum):
    UNTOUCHED = "untouched"
    ASKED = "asked"                # question posed, awaiting a usable answer
    PROBING = "probing"            # answer was thin; follow-up budget being spent
    COVERED = "covered"            # concrete evidence collected and scored
    NOT_ASSESSED = "not assessed"  # candidate had no experience; left open honestly


@dataclass
class SkillCoverage:
    requirement: SkillRequirement
    on_resume: bool
    state: CoverageState = CoverageState.UNTOUCHED
    score: int | None = None       # 1-5 rubric, only once evidence exists
    evidence: list[str] = field(default_factory=list)
    follow_ups_used: int = 0

    @property
    def settled(self) -> bool:
        return self.state in (CoverageState.COVERED, CoverageState.NOT_ASSESSED)


class CoverageBoard:
    """One row per required skill; the planner reads it, scoring writes it."""

    FOLLOW_UP_BUDGET = 2  # probes per skill before moving on

    def __init__(self, role: Role, candidate: Candidate):
        self.rows: dict[str, SkillCoverage] = {
            req.name: SkillCoverage(req, candidate.claims(req.name))
            for req in role.requirements
        }

    def row(self, skill: str) -> SkillCoverage:
        return self.rows[skill]

    def gaps(self) -> list[str]:
        """Required skills the resume does not mention (ask, never assume)."""
        return [name for name, r in self.rows.items() if not r.on_resume]

    def evidenced(self) -> list[str]:
        return [name for name, r in self.rows.items() if r.on_resume]

    def next_open_skill(self) -> SkillCoverage | None:
        """Resume gaps first (they carry the most information), then the rest."""
        open_rows = [r for r in self.rows.values() if not r.settled]
        if not open_rows:
            return None
        open_rows.sort(key=lambda r: (r.on_resume, list(self.rows).index(r.requirement.name)))
        return open_rows[0]

    def snapshot(self) -> list[dict]:
        return [{"skill": r.requirement.name, "level": r.requirement.level,
                 "on_resume": r.on_resume, "state": r.state.value,
                 "score": r.score, "follow_ups_used": r.follow_ups_used,
                 "evidence": list(r.evidence)} for r in self.rows.values()]
