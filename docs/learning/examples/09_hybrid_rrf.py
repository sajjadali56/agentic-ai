"""Example 9: hybrid search with Reciprocal Rank Fusion (BM25 + Sentence-BERT).

RRF ignores raw scores (they live on different scales) and only uses ranks:
    rrf(d) = sum over retrievers of 1 / (k + rank(d)),  k = 60 by convention

Run:  pipenv run python docs/learning/examples/09_hybrid_rrf.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from archive_search.catalog import BY_KEY  # noqa: E402
from archive_search.chunking import chunk_documents  # noqa: E402
from archive_search.documents import load_news_documents  # noqa: E402
from news_briefing.nodes import DATABASE_PATH  # noqa: E402

K = 60
QUERY = "peace negotiations"

chunks = chunk_documents(load_news_documents(DATABASE_PATH))
rankings = {}
for key in ("bm25", "sbert"):
    spec = BY_KEY[key]
    retriever = spec.build(chunks, stemmer="snowball")
    hits = retriever.search(QUERY, top_k=8, min_score=spec.min_score) if spec.min_score else retriever.search(QUERY, top_k=8)
    rankings[spec.name] = [h.chunk.doc_id for h in hits]

titles = {c.doc_id: c.metadata["title"].encode("ascii", "ignore").decode()[:58] for c in chunks}
fused: dict[str, float] = {}
for name, ranked in rankings.items():
    for rank, doc_id in enumerate(ranked, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (K + rank)

print(f"query: {QUERY!r}\n")
for doc_id, score in sorted(fused.items(), key=lambda kv: -kv[1])[:5]:
    ranks = ", ".join(f"{n} #{r.index(doc_id) + 1}" for n, r in rankings.items() if doc_id in r)
    print(f"{score:.4f}  {titles[doc_id]}  ({ranks})")
