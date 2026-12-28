"""Runs the scenario suite against one interview mode.

Each scenario scripts candidate turns and states property checks on the
final reply (required phrases, forbidden phrases, tools that must have
been used). Property checks, rather than exact-match, keep the suite
meaningful when a real model phrases things differently.

Every scenario conversation is also saved as a readable transcript under
``evaluation/transcripts/<mode>/<scenario_id>.md`` (rewritten after each
turn), so the decision log can quote real replies as evidence.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from interviewer.knowledge import KnowledgeIndex
from interviewer.session import InterviewSession
from interviewer.settings import PROJECT_ROOT
from interviewer.transcript import render_transcript_markdown

SCENARIOS_PATH = PROJECT_ROOT / "evaluation" / "scenarios.json"
TRANSCRIPTS_DIR = PROJECT_ROOT / "evaluation" / "transcripts"


def load_scenarios() -> list[dict]:
    return json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]


def check_reply(scenario: dict, reply: str, tools_used: list[str]) -> tuple[bool, str]:
    expect = scenario["expect"]
    lowered = reply.lower()
    for phrase in expect.get("all_of", []):
        if phrase.lower() not in lowered:
            return False, f"missing required phrase: {phrase!r}"
    for group in expect.get("any_of", []):
        if not any(option.lower() in lowered for option in group):
            return False, f"none of {group} in reply"
    for phrase in expect.get("none_of", []):
        if phrase.lower() in lowered:
            return False, f"forbidden phrase present: {phrase!r}"
    for tool in expect.get("tools_used", []):
        if tool not in tools_used:
            return False, f"tool not used: {tool}"
    if expect.get("grounded"):
        # Grounding evidence: the planner already retrieves chunks and
        # puts them in the directive, so a lookup_knowledge tool call is
        # redundant when the reply cites a retrieved source. Accept
        # either as proof the question came from the knowledge base.
        cited = bool(re.search(r"\[[^\]]+\.md#[^\]]+\]", reply))
        if "lookup_knowledge" not in tools_used and not cited:
            return False, "no grounding evidence: no lookup_knowledge " \
                          "tool call and no citation in reply"
    persian_min = expect.get("persian_script_min")
    if persian_min:
        # Language check by script, not by specific words: a Persian
        # reply may use none of a fixed keyword list.
        script_chars = len(re.findall(r"[؀-ۿ]", reply))
        if script_chars < persian_min:
            return False, f"only {script_chars} Arabic-script characters " \
                          f"in reply, expected at least {persian_min}"
    return True, "all property checks satisfied"


def write_scenario_transcript(session, scenario: dict, mode: str,
                              transcripts_dir: Path | None = None,
                              model: str = "", base_url: str = "",
                              result: str = "") -> Path:
    """Save one scenario conversation as Markdown evidence."""
    folder = (transcripts_dir or TRANSCRIPTS_DIR) / mode
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "role": session.role.slug, "role_title": session.role.title,
        "candidate": session.candidate.slug,
        "candidate_name": session.candidate.name,
        "mode": mode, "model": model, "base_url": base_url,
        "scenario_id": scenario["scenario_id"], "result": result,
        "retriever": session.index.retriever,
    }
    path = folder / f"{scenario['scenario_id']}.md"
    path.write_text(render_transcript_markdown(metadata, session.messages),
                    encoding="utf-8")
    return path


def _run_scenario(scenario: dict, mode: str, provider, index: KnowledgeIndex,
                  transcripts_dir: Path | None, model: str,
                  base_url: str) -> dict:
    session = InterviewSession(scenario["role"], scenario["candidate"],
                               provider, mode=mode, index=index)
    reply = ""
    for turn in scenario["script"]:
        reply = session.turn(turn)
        # Incremental save: evidence survives a crash mid-suite.
        write_scenario_transcript(session, scenario, mode,
                                  transcripts_dir, model, base_url)
    passed, detail = check_reply(scenario, reply, session.tool_trace)
    transcript = write_scenario_transcript(
        session, scenario, mode, transcripts_dir, model, base_url,
        result=f"{'PASS' if passed else 'FAIL'} - {detail}")
    return {"scenario_id": scenario["scenario_id"], "mode": mode,
            "intent": scenario["intent"], "passed": passed,
            "detail": detail, "reply": reply,
            "tools_used": list(session.tool_trace),
            "validation": list(session.validation_trace),
            "retriever": index.retriever,
            "transcript": str(transcript.relative_to(PROJECT_ROOT))
            if transcript.is_relative_to(PROJECT_ROOT)
            else str(transcript)}


def run_suite(mode: str, provider, transcripts_dir: Path | None = None,
              model: str = "", base_url: str = "",
              workers: int = 1,
              index: KnowledgeIndex | None = None) -> list[dict]:
    """Run every scenario; workers > 1 runs scenarios concurrently.

    Scenarios are independent (own session, own transcript file; the
    shared knowledge index is read-only and the provider is stateless),
    so a thread pool is safe. Results keep scenario order regardless
    of completion order. Concurrency multiplies simultaneous API
    requests, so keep workers within the provider's rate limits.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    # Build once, share across scenarios (and modes, when the caller
    # passes one index: chunk embeddings are computed a single time).
    index = index or KnowledgeIndex()
    scenarios = load_scenarios()
    if workers == 1:
        return [_run_scenario(scenario, mode, provider, index,
                              transcripts_dir, model, base_url)
                for scenario in scenarios]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # executor.map preserves input order in its results.
        return list(pool.map(
            lambda scenario: _run_scenario(
                scenario, mode, provider, index, transcripts_dir,
                model, base_url),
            scenarios))


def save_results(results: dict[str, list[dict]]) -> Path:
    path = PROJECT_ROOT / "evaluation" / "results-api.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path
