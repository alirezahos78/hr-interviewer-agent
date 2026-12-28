"""Retrieval over the interview knowledge base (the RAG layer).

Documents under knowledge/ are split into heading-sized chunks at index
time. A query is scored against chunks with a small BM25-style ranker
(term frequency saturated, inverse document frequency, heading boost),
implemented here so the whole pipeline stays dependency-free and auditable.
Every hit carries a citation like [questions/by-phase.md#python] so the
interviewer can show where a question or fact came from.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .settings import PROJECT_ROOT

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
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


class KnowledgeIndex:
    def __init__(self, root: Path = KNOWLEDGE_DIR):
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

    def search(self, query: str, limit: int = 3) -> list[Hit]:
        terms = set(tokenize(query))
        scored: list[Hit] = []
        for chunk, counts, heading_terms in zip(self.chunks, self._term_counts,
                                                self._heading_terms):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self._idf.get(term, 0.0) * (tf / (tf + 1.2))
                if term in heading_terms:
                    score += 1.5
            if score > 0:
                scored.append(Hit(chunk, score))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]
