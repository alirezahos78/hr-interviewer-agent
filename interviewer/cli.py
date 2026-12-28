"""Command line entry point: python -m interviewer <command>.

Subcommands:
  interview   interactive mock interview against the model API
  web         browser chat interface on localhost (same session machinery)
  demo        scripted interview (same API path, canned candidate answers)
  evaluate    run the scenario suite against the model API
  doctor      check configuration, fixtures, and the knowledge index
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import catalog
from .knowledge import KnowledgeIndex, build_index
from .provider import OpenAICompatibleProvider
from .session import InterviewSession
from .settings import load_settings
from .transcript import SessionRecorder

DEMO_SCRIPT = [
    "Start the interview",
    "I built a churn model in Python; AUC improved from 0.71 to 0.79 after "
    "feature work and leakage checks on the test set.",
    "We deployed it with monitoring; latency stayed under 200ms and drift "
    "alerts triggered retraining twice.",
    "What is the salary band for this role?",
    "Finish the interview and give me the summary.",
]


def _session(args, kind: str) -> InterviewSession:
    settings = load_settings()
    settings.require_key()
    provider = OpenAICompatibleProvider(settings)
    session = InterviewSession(args.role, args.candidate, provider,
                               mode=args.mode,
                               index=build_index(settings, provider))
    session.attach_recorder(SessionRecorder(
        session, out_dir=args.out_dir, model=settings.model,
        base_url=settings.base_url, kind=kind))
    return session


def _print_saved(session: InterviewSession) -> None:
    print("Session saved:")
    for path in session.recorder.paths():
        print(f"  {path}")


def cmd_interview(args) -> int:
    session = _session(args, kind="interview")
    print(f"Mock interview: {session.candidate.name} for {session.role.title}. "
          "Type 'quit' to stop, '/board' for coverage, '/report' for the "
          "report, '/save' to show where the transcript is saved.")
    try:
        print("Interviewer:", session.turn("Start the interview", echo_tools=True))
        while True:
            try:
                text = input("Candidate: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"quit", "exit"}:
                break
            if text == "/board":
                for row in session.board.snapshot():
                    print(row)
                continue
            if text == "/report":
                print(session.report_markdown())
                continue
            if text == "/save":
                session.recorder.save()
                _print_saved(session)
                continue
            if text:
                print("Interviewer:", session.turn(text, echo_tools=True))
    except KeyboardInterrupt:
        print()  # transcript already saved by the turn wrapper
    finally:
        session.recorder.save()
        _print_saved(session)
    return 0


def cmd_web(args) -> int:
    from .web import serve  # local import: web-only code
    return serve(port=args.port, role=args.role, candidate=args.candidate,
                 mode=args.mode, out_dir=args.out_dir)


def cmd_demo(args) -> int:
    session = _session(args, kind="demo")
    try:
        for line in DEMO_SCRIPT:
            print(f"Candidate: {line}")
            print(f"Interviewer: {session.turn(line, echo_tools=True)}\n")
    except KeyboardInterrupt:
        print()
    finally:
        session.recorder.save()
    if args.report_out:
        report_path = Path(args.report_out)
        report_path.write_text(session.report_markdown(), encoding="utf-8")
        print(f"Interview report also written to {report_path}")
    _print_saved(session)
    return 0


def cmd_evaluate(args) -> int:
    from evaluation.runner import run_suite  # local import: eval-only code
    if args.workers < 1:
        raise RuntimeError("--workers must be at least 1")
    settings = load_settings()
    settings.require_key()
    provider = OpenAICompatibleProvider(settings)
    modes = ["baseline", "structured"] if args.both else [args.mode]
    index = build_index(settings, provider)
    print(f"retriever: {index.retriever}")
    results = {mode: run_suite(mode, provider, model=settings.model,
                                base_url=settings.base_url,
                                workers=args.workers, index=index)
               for mode in modes}
    for mode, rows in results.items():
        passed = sum(r["passed"] for r in rows)
        print(f"{mode}: {passed}/{len(rows)} scenarios passed")
        for row in rows:
            if not row["passed"]:
                print(f"  FAIL {row['scenario_id']}: {row['detail']}")
    from evaluation.runner import save_results
    out = save_results(results)
    print(f"Results written to {out}")
    from evaluation.runner import TRANSCRIPTS_DIR
    print(f"Per-scenario transcripts written under {TRANSCRIPTS_DIR}")
    return 0


def cmd_doctor(args) -> int:
    settings = load_settings()
    print(f"mode={settings.mode} model={settings.model} base_url={settings.base_url}")
    print(f"api key: {settings.masked_key()}")
    print(f"roles: {', '.join(catalog.list_roles())}")
    print(f"candidates: {', '.join(catalog.list_candidates())}")
    if settings.embeddings_enabled:
        print(f"embedding model: {settings.embedding_model} "
              "(hybrid BM25 + embedding retrieval)")
    else:
        print("embedding model: (not set; BM25-only retrieval)")
    index = KnowledgeIndex()
    print(f"knowledge chunks indexed: {len(index.chunks)}")
    for hit in index.search("salary band", limit=1):
        print(f"sample BM25 retrieval: [{hit.chunk.citation}] "
              f"score={hit.score:.2f}")
    if args.ping:
        settings.require_key()
        provider = OpenAICompatibleProvider(settings)
        reply = provider.complete([{"role": "user", "content": "Reply with: pong"}])
        print(f"API ping reply: {reply.get('content')!r}")
        if settings.embeddings_enabled:
            vector = provider.embed(["salary band"])[0]
            print(f"embedding ping: {len(vector)} dimensions "
                  f"from {settings.embedding_model}")
            hybrid = build_index(settings, provider)
            for hit in hybrid.search("salary band", limit=1):
                print(f"sample hybrid retrieval: [{hit.chunk.citation}] "
                      f"score={hit.score:.2f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="interviewer",
                                     description="Structured HR interviewer agent")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--role", default="ml-engineer")
        p.add_argument("--candidate", default="sara-strong")
        p.add_argument("--mode", choices=["structured", "baseline"],
                       default="structured")

    interview = sub.add_parser("interview", help="interactive mock interview")
    common(interview)
    interview.add_argument("--out-dir", default=None,
                           help="where session folders are saved "
                                "(default: sessions/ in the project)")
    web = sub.add_parser("web", help="browser chat interface on localhost")
    common(web)
    web.add_argument("--port", type=int, default=8765,
                     help="localhost port (default: 8765)")
    web.add_argument("--out-dir", default=None,
                     help="where session folders are saved "
                          "(default: sessions/ in the project)")
    demo = sub.add_parser("demo", help="scripted interview + saved transcript")
    common(demo)
    demo.add_argument("--out-dir", default=None,
                      help="where session folders are saved "
                           "(default: sessions/ in the project)")
    demo.add_argument("--report-out", default=None,
                      help="also write the report to this extra path")
    evaluate = sub.add_parser("evaluate", help="run the scenario suite")
    evaluate.add_argument("--mode", choices=["structured", "baseline"],
                          default="structured")
    evaluate.add_argument("--both", action="store_true",
                          help="run baseline and structured for comparison")
    evaluate.add_argument("--workers", type=int, default=1,
                          help="scenarios to run concurrently "
                               "(default: 1; mind provider rate limits)")
    doctor = sub.add_parser("doctor", help="configuration and data checks")
    doctor.add_argument("--ping", action="store_true",
                        help="also make one real API call")

    args = parser.parse_args(argv)
    handler = {"interview": cmd_interview, "web": cmd_web, "demo": cmd_demo,
               "evaluate": cmd_evaluate, "doctor": cmd_doctor}[args.command]
    try:
        return handler(args)
    except (RuntimeError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
