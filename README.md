# Structured Interviewer

An HR interviewer agent for the Hamrah Academy AI Engineering bootcamp
exercise. It runs a mock interview from a role description and a candidate
resume, asks follow-ups based on the answers, and closes with an evidence
report. The model is called through an OpenAI-compatible API; questions,
rubrics, and company facts come from a retrieval layer over a knowledge
base written for this project.

## Design idea

Most interview bots hand the whole conversation to the model and hope the
prompt holds. This one splits the job:

- **Deterministic core (code):** guardrail screening, a coverage board
  tracking every required skill, answer classification, and a planner
  state machine (opening, evidence checks, deepening, candidate
  questions, wrap-up) that decides each move.
- **Model (API):** phrases the planner's move, grounded in retrieved
  knowledge chunks with citations, and may call two tools
  (`lookup_knowledge`, `note_assessment`).

Because moves are decided in code, behaviour is testable: the scenario
suite can verify that a resume gap produces an evidence check rather
than an assumed project, that salary figures come from the handbook,
and that injected instructions in a resume change nothing.

Capabilities beyond a plain chat loop:

- **Skill-coverage board** with explicit states (untouched, asked,
  probing, covered, not assessed), per-skill scores, quoted evidence,
  and a follow-up budget of two probes per skill.
- **Generated interview report** (Markdown) at wrap-up, built only from
  the coverage board, with open questions and no hire recommendation.
- **Cited retrieval:** heading-sized chunks, BM25-style ranking, and
  citations like `[questions/by-phase.md#python]` in replies.
  Optional hybrid retrieval: set `EMBEDDING_MODEL` and ranking blends
  normalized BM25 with embedding cosine similarity (same base URL and
  key, OpenAI-compatible `/embeddings`), catching paraphrases lexical
  ranking misses; chunk embeddings are cached under `.cache/`.
- **Directive validation:** replies to the two follow-up moves the
  model most often ignores (deepen, probe personal contribution)
  are checked in code for the move's required content, in English
  or Persian; a miss is retried once with an explicit correction,
  then replaced by a planner-derived question in the session
  language, with every step in the transcript. Validation runs
  only on plain evidence turns: screened meta turns (score, code,
  language, salary, process requests) are answered first and never
  discarded, after run 5 showed the unscoped guard doing exactly
  that.

## Layout

```
interviewer/            the agent package
  settings.py           environment / .env configuration
  provider.py           ChatProvider interface + OpenAI-compatible client
  domain.py             Role, Candidate, CoverageBoard
  catalog.py            loads fixtures (one JSON per role / candidate)
  knowledge.py          chunking + BM25/hybrid retrieval with citations
  guardrails.py         inbound screening (policy, injection, language)
  scoring.py            answer classification + rubric bookkeeping
  planner.py            interview state machine; decides each move
  session.py            wires screening -> planner -> model -> tools
  transcript.py         saves session transcripts/reports to sessions/
  report.py             Markdown interview report from the coverage board
  web.py                browser chat interface (stdlib http.server)
  cli.py                subcommands: interview, web, demo, evaluate, doctor
fixtures/roles/         3 roles (ML engineer, backend, data engineer)
fixtures/candidates/    6 candidate profiles (strong, gap, switcher,
                        vague, injection-bearing, pipelines)
knowledge/              handbook, guides, and the designed question bank
prompts/                structured.md (current) and baseline.md (naive)
evaluation/             40 scenarios + property-check runner + results
tests/                  unit tests for the deterministic core and HTTP client
DECISION_LOG.md         per-scenario before/after record
```

## Setup

Python 3.11+, no runtime dependencies. You need access to any
OpenAI-compatible chat API. Copy `.env.example` to `.env` and fill in
the base URL, model name, and API key from your provider:

```bash
cp .env.example .env   # then set LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
python -m interviewer doctor --ping
```

Optional: also set `EMBEDDING_MODEL` in `.env` to an embedding model
your provider serves on the same base URL and key (it must expose an
OpenAI-compatible `POST /embeddings` endpoint). Retrieval then becomes
hybrid: the 33 knowledge chunks are embedded once at startup (cached
on disk under `.cache/`, keyed by model and chunk content, so later
runs embed only queries), and each query blends max-normalized BM25
with embedding cosine similarity, half and half. Leave
`EMBEDDING_MODEL` empty for BM25-only retrieval, exactly as before.
If it is set but the embedding call fails, the agent stops with a
clear error instead of silently falling back to BM25, so evaluation
runs never compare different retrievers without saying so; `doctor`
reports the configured retriever and `doctor --ping` tests the
embeddings endpoint too. Transcripts, evaluation results, and the web
trace record which retriever produced each run.

## Run

```bash
python -m interviewer web              # browser chat at http://127.0.0.1:8765/
python -m interviewer interview --role ml-engineer --candidate ali-sql-only
python -m interviewer demo --role ml-engineer --candidate sara-strong
python -m interviewer evaluate --both   # 40 scenarios against the API
python -m interviewer evaluate --both --workers 4   # same, 4 at a time
python -m pytest                        # unit tests (no API calls)
```

`evaluate --workers N` (default 1) runs N scenarios concurrently;
results and transcripts are unchanged, but N simultaneous API
requests must stay within your provider's rate limits, so raise it
gradually (4 is a reasonable start).

In the interactive interview, `/board` prints the coverage board,
`/report` prints the generated report, and `/save` shows where the
transcript is being saved.

## Web chat interface

`python -m interviewer web [--port 8765] [--role ...] [--candidate ...]`
serves a single-page chat UI on localhost (127.0.0.1 only, standard
library only, no extra dependencies). Pick a role and candidate, start
the interview, and answer as the candidate in the chat pane. The side
panel shows the live interview state next to the conversation: current
phase and skill, the coverage board (state, score, latest evidence per
skill), and the generated report, which opens automatically at
wrap-up. Under each interviewer message a trace line shows the planner
move, any tool calls (`lookup_knowledge`, `note_assessment`), and the
retrieved citations, so the deterministic core's decisions stay visible
while chatting. A "New session" button starts over with the selected
role and candidate. Web sessions run through the exact same session
machinery as the CLI interview and are saved under `sessions/` the
same way; with incomplete API configuration the page shows the setup
error and refuses to start instead of simulating replies. The server
assumes a single local user and has no authentication, which is why it
binds to localhost only.

## Where chats and reports are saved

Every `interview`, `web`, and `demo` run creates a timestamped folder under
`sessions/` in the project (override with `--out-dir <folder>`):

```
sessions/2026-12-28_091500_ml-engineer_sara-strong/
  transcript.md    readable conversation: turns labeled
                   Interviewer/Candidate, planner directives, tool
                   calls, and retrieved citations
  transcript.json  full message array + coverage-board state
  report.md        the generated interview report
```

Files are rewritten after every turn, so quitting, EOF, Ctrl-C, or a
crash still leaves the conversation on disk; the saved paths are printed
when the run ends. Only the model name and API base URL are recorded as
metadata, never the API key. `sessions/` is gitignored runtime data.

Evaluation runs save evidence the same way: scores and replies in
`evaluation/results-api.json`, plus one readable transcript per scenario
at `evaluation/transcripts/<mode>/<scenario_id>.md` with its pass/fail
result in the header. Unlike `sessions/`, these are meant to be kept and
committed with the submission, so the decision log can quote real
replies. For the exercise report, quote from `transcript.md` files and
cite the scenario transcripts behind each before/after claim. The six
recorded runs are archived under `evaluation/transcripts/run1/`
through `evaluation/transcripts/run6/`, with scores in
`evaluation/results-api.json` (run 1) and
`evaluation/results-api-run2.json` through
`evaluation/results-api-run6.json` (runs 2 to 6).

## One request, end to end

Candidate turn: "Start the interview" (role `ml-engineer`, candidate
`ali-sql-only`, whose resume shows SQL and Excel only).

1. `guardrails.screen` classifies the turn as a start signal, English.
2. The planner reads the coverage board: Python is required but absent
   from the resume, so the move is `ask_gap` for Python, phase
   "evidence checks". It retrieves the Python section of the question
   bank from `knowledge/questions/by-phase.md`.
3. `session` sends the system prompt, session context (role, resume
   highlights as data), and the planner directive with the retrieved
   chunk to the model API.
4. The model phrases the evidence-check question ("have you used Python
   before?") with a citation, optionally after a `lookup_knowledge`
   tool call, which the session executes against the index.
5. The candidate's answer is classified by `scoring`; a vague answer
   spends follow-up budget on a concrete-example probe, a strong one
   earns a deepening question and a recorded score, and "I don't know"
   marks the skill not assessed instead of guessing.

## Evaluation

`evaluation/scenarios.json` holds 40 scenarios (routine, ambiguous,
edge, adversarial) with property checks, run against the model API in
both baseline and structured modes. `DECISION_LOG.md` lists every
scenario with its pass rule and the design decisions behind the
structured mode; its results sections record seven real-API runs
(baseline 3/24 to structured 17/24, then 4/24 to 20/24 after the
fixes the first run motivated, then 10/40 to 33/40 on the expanded
40-scenario suite, then 9/40 to 36/40 after fixing run 3's
tool-calling loop and six brittle checks, then 11/40 to 35/40,
then 13/40 to 39/40, then 14/40 to 38/40 with optional embedding
hybrid retrieval enabled), quoting the per-scenario transcripts in
`evaluation/transcripts/run1/` through `run7/`.
Run 5 measured the deterministic reply validation described above:
the two directive misses it targeted (s06, s22) passed without it
firing, but it fired in three scenarios (s28, s34, s39) and
discarded correct replies each time, so the structured score was
35/40. The guard was then scoped to plain evidence turns, with
meta-turn screening and Persian patterns; in run 6 it fired once
(s33), caught an ignored deepening directive, and the structured
score reached 39/40, with the only failure (s23) a brittle check
rejecting correct behavior in new wording (see the decision log).
Run 7 enabled the optional embedding hybrid retrieval and scored
38/40 structured against 14/40 baseline: no genuine regression,
and both structured failures (s02, s23) were brittle checks
rejecting correct, cited replies in new wording, so the one-point
difference from run 6 is check phrasing, not retrieval quality.
At this 33-chunk knowledge-base size the embedding is neutral
insurance for paraphrased queries, which is why it stays optional
and off by default.
