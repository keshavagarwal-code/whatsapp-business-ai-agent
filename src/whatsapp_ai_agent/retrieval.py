"""Local TF-IDF retrieval over Markdown knowledge-base files.

No external vector DB, no embeddings, no API calls — the index is built
from ``data/knowledge_base/*.md`` at startup and is fully deterministic,
which makes evals reproducible. The interface (``Retriever.search``)
is deliberately small so an embedding retriever can swap in later
without touching the agent.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "it",
    "my",
    "your",
    "our",
    "their",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "and",
    "or",
    "but",
    "what",
    "when",
    "where",
    "how",
    "can",
    "could",
    "would",
    "should",
    "please",
    "me",
    "am",
    "be",
    "have",
    "has",
    "had",
    "this",
    "that",
    "these",
    "those",
    "at",
    "by",
    "from",
    "as",
    "if",
    "so",
    "up",
    "about",
    "into",
    "over",
    "after",
    "before",
    "between",
    "there",
    "here",
    "your",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str
    tokens: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, kb_dir: Path):
        self.kb_dir = Path(kb_dir)
        self.chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted(self.kb_dir.glob("*.md")):
            doc_id = path.stem
            raw = path.read_text(encoding="utf-8")
            title = next(
                (line.lstrip("# ").strip() for line in raw.splitlines() if line.startswith("# ")),
                doc_id.replace("-", " ").title(),
            )
            # Chunk on blank-line-separated paragraphs; keep headings with the text.
            paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
            for para in paras:
                # Drop heading lines: they are metadata, not answer text.
                # (Leaving them in made replies read "Return window You can return…".)
                clean = re.sub(r"^#+\s.*$", "", para, flags=re.MULTILINE).replace("\n", " ").strip()
                clean = re.sub(r"\s+", " ", clean)
                if len(clean) < 20:
                    continue
                self.chunks.append(
                    Chunk(doc_id=doc_id, title=title, text=clean, tokens=tokenize(clean))
                )
        n = max(1, len(self.chunks))
        df: dict[str, int] = {}
        for chunk in self.chunks:
            for tok in set(chunk.tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {tok: math.log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()}

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        for tok in tokens:
            vec[tok] = vec.get(tok, 0.0) + 1.0
        for tok in vec:
            vec[tok] *= self._idf.get(tok, math.log(len(self.chunks) + 1) + 1.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {tok: v / norm for tok, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        qvec = self._vector(query_tokens)
        scored: list[RetrievalResult] = []
        for chunk in self.chunks:
            cvec = self._vector(chunk.tokens)
            score = sum(qvec.get(tok, 0.0) * cvec.get(tok, 0.0) for tok in qvec)
            # Small bonus for an exact phrase / product-name overlap in the title.
            if score > 0:
                scored.append(RetrievalResult(chunk=chunk, score=round(score, 4)))
        scored.sort(key=lambda r: r.score, reverse=True)
        # Return the top-k chunks, even if several come from the same doc:
        # a question about refund timing needs the refund paragraph, not just
        # the best paragraph of the returns doc. Callers dedupe citations.
        return scored[:top_k]
