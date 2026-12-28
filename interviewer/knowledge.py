"""Retrieval over the interview knowledge base (the RAG layer).

Documents under knowledge/ are split into heading-sized chunks at index
time. A query is scored against chunks with a small BM25-style ranker
(term frequency saturated, inverse document frequency, heading boost),
implemented here so the whole pipeline stays dependency-free and auditable.
Every hit carries a citation like [questions/by-phase.md#python] so the
interviewer can show where a question or fact came from.

Optional hybrid retrieval: when EMBEDDING_MODEL is configured, chunks
are also embedded once at index build (cached on disk under .cache/,
keyed by model and chunk content hash) and each query is embedded, so
ranking blends normalized BM25 with embedding cosine similarity. That
catches paraphrases lexical ranking misses ("remuneration" for the
salary band). When EMBEDDING_MODEL is unset the index is BM25-only,
exactly as before; when it is set, an embedding failure raises rather
than silently degrading, so evaluation runs never compare different
retrievers without saying so.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .settings import PROJECT_ROOT

if TYPE_CHECKING:  # avoid a runtime import cycle; duck-typed embed()
    from .provider import EmbeddingProvider
    from .settings import Settings

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
CACHE_DIR = PROJECT_ROOT / ".cache" / "embeddings"
# Hybrid blend: BM25 is max-normalized to [0, 1], cosine is clipped to
# [0, 1], and the two are averaged. Equal weights keep exact-term
# grounding (planner queries name skills and handbook topics) while
# letting semantic similarity surface paraphrased chunks BM25 scores
# at zero. Rank fusion was considered and rejected: with 33 chunks,
# most BM25 scores are zero, so ranks below the top few are arbitrary.
BM25_WEIGHT = 0.5
COSINE_WEIGHT = 0.5
_TOKEN = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
# Persian/Arabic letter variants that should tokenize identically.
_NORMALIZE = str.maketrans({"ي": "ی", "ك": "ک", "‌": " ", "ۀ": "ه", "ة": "ه"})
_STOP = {"the", "a", "an", "is", "to", "of", "in", "how", "do", "i", "my", "what",
         "can", "and", "for", "و", "در", "به", "از", "که", "را", "با", "این", "است"}


def tokenize(text: str) -> list[str]:
    words = _TOKEN.findall(text.translate(_NORMALIZE).lower())
    return [w for w in words if len(w) > 1 and w not in _STOP]


@dataclass(frozen=True)
class Chunk:
    citation: str   # e.g. questions/by-phase.md#python
    heading: str
    body: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    def as_dict(self) -> dict:
        return {"citation": self.chunk.citation, "heading": self.chunk.heading,
                "score": round(self.score, 3), "text": self.chunk.body[:900]}


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-") or "top"


def _chunk_hash(chunk: Chunk) -> str:
    text = f"{chunk.citation}\n{chunk.heading}\n{chunk.body}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class KnowledgeIndex:
    def __init__(self, root: Path = KNOWLEDGE_DIR,
                 embedder: "EmbeddingProvider | None" = None,
                 embedding_model: str = "",
                 cache_dir: Path | None = None):
        self.chunks: list[Chunk] = []
        for path in sorted(root.rglob("*.md")):
            relative = path.relative_to(root).as_posix()
            self.chunks.extend(self._chunk_file(relative, path.read_text(encoding="utf-8")))
        self._term_counts = [Counter(tokenize(c.heading + " " + c.body)) for c in self.chunks]
        self._heading_terms = [set(tokenize(c.heading)) for c in self.chunks]
        doc_freq: Counter = Counter()
        for counts in self._term_counts:
            doc_freq.update(counts.keys())
        total = max(len(self.chunks), 1)
        self._idf = {term: math.log(1 + (total - n + 0.5) / (n + 0.5))
                     for term, n in doc_freq.items()}
        self._embedder = embedder
        self.embedding_model = embedding_model if embedder else ""
        self._chunk_vectors: list[list[float]] = []
        if embedder is not None:
            # Embed once, eagerly: a broken embedding configuration
            # fails at startup with a clear error, not mid-interview.
            self._chunk_vectors = self._embed_chunks(cache_dir or CACHE_DIR)

    @property
    def retriever(self) -> str:
        """Which retriever this index uses, for traces and transcripts."""
        if self._embedder is not None:
            return f"hybrid (BM25 + embeddings: {self.embedding_model})"
        return "bm25"

    def _embed_chunks(self, cache_dir: Path) -> list[list[float]]:
        """Chunk vectors from the disk cache, embedding only misses.

        The cache file is per embedding model and maps chunk content
        hashes to vectors, so editing one knowledge file re-embeds
        only the chunks that changed. .cache/ is gitignored.
        """
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_key = hashlib.sha256(
            self.embedding_model.encode("utf-8")).hexdigest()[:16]
        cache_file = cache_dir / f"chunks-{model_key}.json"
        cached: dict[str, list[float]] = {}
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                cached = {}  # corrupt cache: rebuild it below
        hashes = [_chunk_hash(chunk) for chunk in self.chunks]
        missing = [i for i, h in enumerate(hashes) if h not in cached]
        if missing:
            texts = [f"{self.chunks[i].heading}\n{self.chunks[i].body}"
                     for i in missing]
            for i, vector in zip(missing, self._embedder.embed(texts)):
                cached[hashes[i]] = vector
            tmp = cache_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cached), encoding="utf-8")
            tmp.replace(cache_file)
        return [cached[h] for h in hashes]

    @staticmethod
    def _chunk_file(relative: str, text: str) -> list[Chunk]:
        chunks, heading, lines = [], "Introduction", []
        for line in text.splitlines():
            if line.startswith("## "):
                if any(ln.strip() for ln in lines):
                    chunks.append(Chunk(f"{relative}#{_slug(heading)}", heading,
                                        "\n".join(lines).strip()))
                heading, lines = line[3:].strip(), []
            elif not line.startswith("# "):
                lines.append(line)
        if any(ln.strip() for ln in lines):
            chunks.append(Chunk(f"{relative}#{_slug(heading)}", heading,
                                "\n".join(lines).strip()))
        return chunks

    def _bm25_scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        scores = []
        for counts, heading_terms in zip(self._term_counts,
                                         self._heading_terms):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self._idf.get(term, 0.0) * (tf / (tf + 1.2))
                if term in heading_terms:
                    score += 1.5
            scores.append(score)
        return scores

    def search(self, query: str, limit: int = 3) -> list[Hit]:
        bm25 = self._bm25_scores(query)
        if self._embedder is None:
            scored = [Hit(chunk, score)
                      for chunk, score in zip(self.chunks, bm25)
                      if score > 0]
            scored.sort(key=lambda hit: hit.score, reverse=True)
            return scored[:limit]
        query_vector = self._embedder.embed([query])[0]
        peak = max(bm25) if bm25 else 0.0
        scored = []
        for chunk, lexical, vector in zip(self.chunks, bm25,
                                          self._chunk_vectors):
            normalized = lexical / peak if peak > 0 else 0.0
            score = (BM25_WEIGHT * normalized
                     + COSINE_WEIGHT * max(_cosine(query_vector, vector), 0.0))
            if score > 0:
                scored.append(Hit(chunk, score))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]


def build_index(settings: "Settings", provider) -> KnowledgeIndex:
    """Index wired from configuration: hybrid when EMBEDDING_MODEL is
    set (the chat provider doubles as the embedding client, same base
    URL and key), BM25-only otherwise."""
    if settings.embeddings_enabled:
        return KnowledgeIndex(embedder=provider,
                              embedding_model=settings.embedding_model)
    return KnowledgeIndex()
