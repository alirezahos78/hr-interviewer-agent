# Run 5 evaluation transcripts

Transcripts from the fifth and final real-API evaluation run, after
the final fix cycle (deterministic reply validation for the deepen
and probe-contribution planner moves, two brittle checks broadened,
parallel evaluation): 40 scenarios in baseline and structured modes
(80 files), run with `--workers 4`. Each transcript shows the full
conversation, with the model, API base URL, scenario, and pass/fail
result in the header; validation retries and fallbacks appear as
system notes where they fired. Scores and final replies are in
`evaluation/results-api-run5.json`; the analysis is in
`DECISION_LOG.md`.
