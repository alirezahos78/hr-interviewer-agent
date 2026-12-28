# Run 6 evaluation transcripts

Transcripts from the sixth and final real-API evaluation run, after
the validation guard was scoped to plain evidence turns (screened
meta turns for score, code, and language-switch requests answer
first and are never discarded; Persian validation patterns added):
40 scenarios in baseline and structured modes (80 files), run with
`--workers 4`. Each transcript shows the full conversation, with the
model, API base URL, scenario, and pass/fail result in the header;
the one validation retry (s33) appears as a system note. Scores and
final replies are in `evaluation/results-api-run6.json`; the
analysis is in `DECISION_LOG.md`.
