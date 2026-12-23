"""Step 4 of RAG (keyword flavour): an Okapi BM25 index, written by hand.

For a query Q and a chunk D, BM25 adds up one contribution per query term t:

    idf(t)  = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    part(t) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(D) / avg_len))

N      number of chunks            n_t  chunks containing t
tf     times t appears in D        k1   how fast repeated terms saturate (≈1.2–2)
b      how much long chunks are penalised (0 = never, 1 = fully)

Intuition: rare words matter more (idf), repeating a word helps but with
diminishing returns (k1), and a match in a short chunk beats the same
match buried in a long one (b).
"""

import math
from collections import Counter
from dataclasses import dataclass

from archive_search.chunking import Chunk
from archive_search.text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    contributions: dict[str, float]   # term -> its share of the score (explainability)


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_freqs: list[Counter] = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

        # Document frequency: in how many chunks does each term appear?
        self.doc_freq: Counter = Counter()
        for tf in self.term_freqs:
            self.doc_freq.update(tf.keys())

        # Inverted index: term -> chunk positions. Lets us skip chunks that
        # share no word with the query instead of scoring every chunk.
        self.postings: dict[str, list[int]] = {}
        for position, tf in enumerate(self.term_freqs):
            for term in tf:
                self.postings.setdefault(term, []).append(position)

    @property
    def vocabulary_size(self) -> int:
        return len(self.doc_freq)

    def idf(self, term: str) -> float:
        n_t = self.doc_freq.get(term, 0)
        total = len(self.chunks)
        return math.log(1 + (total - n_t + 0.5) / (n_t + 0.5))

    def _term_score(self, term: str, position: int) -> float:
        tf = self.term_freqs[position][term]
        length_norm = 1 - self.b + self.b * self.lengths[position] / (self.avg_length or 1)
        return self.idf(term) * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)

    def search(self, query: str, top_k: int = 5, one_per_document: bool = True) -> list[Hit]:
        terms = list(dict.fromkeys(tokenize(query)))      # unique, order kept
        candidates = {p for term in terms for p in self.postings.get(term, [])}

        hits = []
        for position in candidates:
            contributions = {
                term: self._term_score(term, position)
                for term in terms
                if self.term_freqs[position][term]
            }
            hits.append(Hit(self.chunks[position], sum(contributions.values()), contributions))
        hits.sort(key=lambda hit: hit.score, reverse=True)

        if one_per_document:
            seen, unique = set(), []
            for hit in hits:
                if hit.chunk.doc_id not in seen:
                    seen.add(hit.chunk.doc_id)
                    unique.append(hit)
            hits = unique
        return hits[:top_k]
