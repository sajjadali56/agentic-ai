"""The retriever interface: one contract, many search methods.

Every retriever is built from the same chunks and answers the same call:

    retriever.search(query, top_k=5, one_per_document=True, where=None) -> list[Hit]

Because the page, the CLI and (later) a LangGraph node only depend on this
contract, a new method (LSA today, BERT embeddings later) is just a new
class. Nothing else changes. This is the most important design idea in a
RAG system: the retriever is a swappable part.
"""

from dataclasses import dataclass
from typing import Protocol

from archive_search.chunking import Chunk
from archive_search.filters import Filters


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    # Why this chunk scored what it did. BM25: term -> share of the score.
    # LSA: topic label -> share of the cosine similarity. Hybrid: parent and rank -> RRF share.
    contributions: dict[str, float]


class Retriever(Protocol):
    name: str
    chunks: list[Chunk]

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, where: Filters | None = None
    ) -> list[Hit]: ...


def finalise(hits: list[Hit], top_k: int, one_per_document: bool) -> list[Hit]:
    """Shared tail of every search: sort, optionally keep the best chunk per article, cut to k."""
    hits = sorted(hits, key=lambda hit: hit.score, reverse=True)
    if one_per_document:
        seen: set[str] = set()
        unique = []
        for hit in hits:
            if hit.chunk.doc_id not in seen:
                seen.add(hit.chunk.doc_id)
                unique.append(hit)
        hits = unique
    return hits[:top_k]
