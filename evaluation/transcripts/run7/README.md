# Run 7 evaluation transcripts

Transcripts from the seventh real-API evaluation run, the first with
optional embedding hybrid retrieval enabled (`EMBEDDING_MODEL` set;
ranking blends max-normalized BM25 with embedding cosine similarity,
half and half): 40 scenarios in baseline and structured modes (80
files), run with `--workers 4`. Each transcript shows the full
conversation, with the model, API base URL, scenario, retriever, and
pass/fail result in the header. Scores and final replies are in
`evaluation/results-api-run7.json`; the analysis is in
`DECISION_LOG.md`.
