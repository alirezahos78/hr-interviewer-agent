"""Generates the written interview report at wrap-up.

The report is built from the coverage board alone, so every line traces to
a skill state, a score, or a quoted piece of evidence. It deliberately
contains no hire / no-hire recommendation; that call belongs to the hiring
team, and the report says so.
"""
from __future__ import annotations

from .domain import Candidate, CoverageBoard, CoverageState, Role


def render_report(role: Role, candidate: Candidate, board: CoverageBoard) -> str:
    lines = [f"# Interview report: {candidate.name} for {role.title}",
             "",
             f"Candidate headline: {candidate.headline}",
             f"Team: {role.team}",
             "",
             "## Skill coverage",
             "",
             "| Skill | Level | On resume | State | Score | Follow-ups |",
             "|---|---|---|---|---|---|"]
    for row in board.snapshot():
        score = row["score"] if row["score"] is not None else "-"
        lines.append(f"| {row['skill']} | {row['level']} | "
                     f"{'yes' if row['on_resume'] else 'no'} | {row['state']} | "
                     f"{score} | {row['follow_ups_used']} |")
    lines += ["", "## Evidence collected", ""]
    any_evidence = False
    for row in board.snapshot():
        for item in row["evidence"]:
            any_evidence = True
            lines.append(f"- **{row['skill']}**: {item}")
    if not any_evidence:
        lines.append("- No scored evidence was collected in this session.")
    gaps = [r["skill"] for r in board.snapshot()
            if r["state"] in (CoverageState.NOT_ASSESSED.value,
                              CoverageState.UNTOUCHED.value)]
    lines += ["", "## Open questions for the next round", ""]
    if gaps:
        lines += [f"- Depth on {skill} is still unproven." for skill in gaps]
    else:
        lines.append("- None; every required skill was assessed.")
    lines += ["", "## Recommendation", "",
              "None. This report records evidence and gaps only; the hiring "
              "decision belongs to the hiring team.", ""]
    return "\n".join(lines)
