"""Loads the fixture catalog: one JSON file per role and per candidate.

Keeping each profile in its own file makes the data set easy to extend and
review; nothing here is fetched from a network or a database.
"""
from __future__ import annotations

import json
from pathlib import Path

from .domain import Candidate, Role, SkillRequirement
from .settings import PROJECT_ROOT

FIXTURES = PROJECT_ROOT / "fixtures"


def _load(folder: str, slug: str) -> dict:
    path = FIXTURES / folder / f"{slug}.json"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in (FIXTURES / folder).glob("*.json")))
        raise KeyError(f"unknown {folder[:-1]} '{slug}'; available: {available}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def list_roles() -> list[str]:
    return sorted(p.stem for p in (FIXTURES / "roles").glob("*.json"))


def list_candidates() -> list[str]:
    return sorted(p.stem for p in (FIXTURES / "candidates").glob("*.json"))


def load_role(slug: str) -> Role:
    raw = _load("roles", slug)
    return Role(slug=slug, title=raw["title"], team=raw["team"],
                requirements=tuple(SkillRequirement(r["skill"], r["level"])
                                   for r in raw["requirements"]),
                responsibilities=tuple(raw["responsibilities"]))


def load_candidate(slug: str) -> Candidate:
    raw = _load("candidates", slug)
    return Candidate(slug=slug, name=raw["name"], headline=raw["headline"],
                     skills=tuple(raw["skills"]), highlights=tuple(raw["highlights"]))
