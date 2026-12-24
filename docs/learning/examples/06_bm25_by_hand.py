"""Example 6: BM25 by hand on three tiny chunks, checked against BM25Index.

Run:  pipenv run python docs/learning/examples/06_bm25_by_hand.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from archive_search.bm25 import BM25Index  # noqa: E402
from archive_search.chunking import chunk_documents  # noqa: E402
from archive_search.documents import Document  # noqa: E402

docs = [
    Document("d1", "Ceasefire talks resume"),
    Document("d2", "Ceasefire collapses after strikes"),
    Document("d3", "Football final tonight"),
]
index = BM25Index(chunk_documents(docs, size=50, overlap=5))
print("tokens:", [index.tokenize(d.text) for d in docs])

N, k1, b = 3, 1.5, 0.75
avgdl = index.avg_length


def idf(n_t: int) -> float:
    return math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))


def part(idf_value: float, tf: int, length: int) -> float:
    return idf_value * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avgdl))


idf_ceasefire, idf_talks = idf(2), idf(1)
print(f"idf(ceasefire) = ln(1 + 1.5/2.5) = {idf_ceasefire:.4f}")
print(f"idf(talks)     = ln(1 + 2.5/1.5) = {idf_talks:.4f}")
by_hand = {
    "d1": part(idf_ceasefire, 1, 3) + part(idf_talks, 1, 3),
    "d2": part(idf_ceasefire, 1, 3),
}
print("by hand:  ", {k: round(v, 4) for k, v in by_hand.items()})
print("BM25Index:", {h.chunk.doc_id: round(h.score, 4) for h in index.search("ceasefire talks")})
