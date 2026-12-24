"""Combining retrievers: rank fusion, and a slower, more careful second look.

    HybridRetriever   merges several ranked lists with Reciprocal Rank Fusion
    Reranker          re-scores another retriever's top candidates with a cross-encoder

Both satisfy the ``Retriever`` protocol, so they plug in like any single model.
"""

from functools import lru_cache

from archive_search.filters import Filters
from archive_search.retriever import Hit, Retriever, finalise

RRF_K = 60          # the conventional constant (Cormack et al. 2009); not tuned here
CANDIDATES = 20     # how deep each parent list is read
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetriever:
    """score(d) = sum over parents of 1 / (RRF_K + rank of d in that parent)

    Ranks are comparable between models; raw scores (BM25 0-20, cosine 0-1) are not.
    """

    name = "Hybrid"

    def __init__(self, parents: list[Retriever]):
        self.parents = parents
        self.chunks = parents[0].chunks

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, where: Filters | None = None
    ) -> list[Hit]:
        best: dict[str, Hit] = {}
        shares: dict[str, dict[str, float]] = {}
        for parent in self.parents:
            ranked = parent.search(query, top_k=max(top_k, CANDIDATES), one_per_document=one_per_document, where=where)
            for rank, hit in enumerate(ranked, start=1):
                # Parents may pick different chunks of one article; fuse them as the same result.
                key = hit.chunk.doc_id if one_per_document else hit.chunk.chunk_id
                best.setdefault(key, hit)
                shares.setdefault(key, {})[f"{parent.name} #{rank}"] = 1 / (RRF_K + rank)
        hits = [Hit(best[key].chunk, sum(parts.values()), parts) for key, parts in shares.items()]
        return finalise(hits, top_k, one_per_document)


@lru_cache(maxsize=1)
def load_cross_encoder(model_name: str = CROSS_ENCODER):
    from archive_search.embeddings import quiet_hugging_face

    quiet_hugging_face()
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device="cpu")


class Reranker:
    """Retrieve ``CANDIDATES`` results cheaply, then let a cross-encoder reorder them.

    An embedding model reads the query and the chunk *separately*. A cross-encoder
    reads them *together*, so it can judge the match itself. It is far too slow
    for a whole archive, and it can only reorder what the base retriever found.
    """

    name = "Reranker"

    def __init__(self, base: Retriever):
        self.base = base
        self.chunks = base.chunks
        self.model = load_cross_encoder()

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, where: Filters | None = None
    ) -> list[Hit]:
        from torch.nn import Sigmoid

        candidates = self.base.search(
            query, top_k=max(top_k, CANDIDATES), one_per_document=one_per_document, where=where
        )
        if not candidates:
            return []
        scores = self.model.predict(
            [(query, hit.chunk.text) for hit in candidates], activation_fn=Sigmoid(), show_progress_bar=False
        )
        hits = [Hit(hit.chunk, float(score), {}) for hit, score in zip(candidates, scores)]
        return finalise(hits, top_k, one_per_document)
