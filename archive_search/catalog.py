"""Catalog of retrievers: what each one is, and how to build it.

The page, the CLI and the tests read this list. To add another retriever
(e5, bge, ...) write a class with ``.search()`` and add one entry.

``uses`` lists which shared settings affect the index, so the UI rebuilds
an index only when one of *its* settings changes (changing the stemmer
must not re-embed the archive with BERT).
"""

from collections.abc import Callable
from dataclasses import dataclass

from archive_search.bm25 import BM25Index
from archive_search.chunking import Chunk
from archive_search.lsa import LSAIndex
from archive_search.retriever import Retriever


@dataclass(frozen=True)
class RetrieverSpec:
    key: str
    name: str
    family: str                       # sparse / dense, and where the "knowledge" comes from
    kind: str                         # pill colour class in the UI
    description: str                  # 2-3 lines for the info card
    strength: str
    weakness: str
    footprint: str                    # what it costs to run
    uses: tuple[str, ...]             # settings that change the index
    build: Callable[..., Retriever]
    min_score: float | None = None    # default cosine threshold (dense only)
    score_label: str = "cosine similarity"


def _bert(chunks: list[Chunk], **_) -> Retriever:
    from archive_search.embeddings import EmbeddingIndex   # lazy: PyTorch only when used

    return EmbeddingIndex(chunks, "bert-base-uncased", "BERT")


SBERT_MIN_SCORE = 0.3      # model-specific; checked with archive_search/evaluate.py


def _sbert(chunks: list[Chunk], **_) -> Retriever:
    from archive_search.embeddings import EmbeddingIndex

    return EmbeddingIndex(
        chunks, "sentence-transformers/all-MiniLM-L6-v2", "Sentence-BERT", min_score=SBERT_MIN_SCORE
    )


def _hybrid(chunks: list[Chunk], stemmer: str, **_) -> Retriever:
    from archive_search.hybrid import HybridRetriever

    return HybridRetriever([BM25Index(chunks, stemmer=stemmer), _sbert(chunks)])


def _rerank(chunks: list[Chunk], stemmer: str, **_) -> Retriever:
    from archive_search.hybrid import Reranker

    return Reranker(_hybrid(chunks, stemmer))


RETRIEVERS: list[RetrieverSpec] = [
    RetrieverSpec(
        key="bm25",
        name="BM25",
        family="Sparse · formula",
        kind="",
        description=(
            "Counts shared words, weighting rare words more and damping long chunks. "
            "No training at all: a 1990s formula that is still a strong baseline in search engines."
        ),
        strength="Exact names, numbers and rare terms; every score is explainable.",
        weakness="Blind to synonyms: 'car' never matches 'vehicle'.",
        footprint="Pure Python · instant",
        uses=("stemmer",),
        build=lambda chunks, stemmer, **_: BM25Index(chunks, stemmer=stemmer),
        score_label="BM25 score",
    ),
    RetrieverSpec(
        key="lsa",
        name="LSA",
        family="Dense · classic ML",
        kind="planned",
        description=(
            "TF-IDF vectors compressed by SVD into k topics learned from this archive. "
            "Words that co-occur share a topic, so related words can match."
        ),
        strength="Finds related words with no pre-trained model; topics are inspectable.",
        weakness="Only as smart as this small archive; ignores word order.",
        footprint="scikit-learn · ~1 s to fit",
        uses=("stemmer", "n_topics"),
        build=lambda chunks, stemmer, n_topics, **_: LSAIndex(chunks, n_topics=n_topics, stemmer=stemmer),
        min_score=0.1,
    ),
    RetrieverSpec(
        key="bert",
        name="BERT",
        family="Dense · pre-trained, not tuned",
        kind="beta",
        description=(
            "bert-base-uncased (110M parameters), its token vectors averaged into one. "
            "It understands language, but was never trained to make similar sentences close."
        ),
        strength="Context-aware: sees word order and sub-words (WordPiece).",
        weakness="All chunks look alike to it; nonsense can outscore a real question.",
        footprint="PyTorch · 440 MB download",
        uses=(),
        build=_bert,
        min_score=0.0,
    ),
    RetrieverSpec(
        key="sbert",
        name="Sentence-BERT",
        family="Dense · fine-tuned for similarity",
        kind="live",
        description=(
            "all-MiniLM-L6-v2: a small BERT fine-tuned on ~1B sentence pairs to put matching "
            "texts close together. The same architecture as plain BERT; training makes the difference."
        ),
        strength="Real semantic search: paraphrases and synonyms, fast on CPU.",
        weakness="Opaque scores; can miss exact rare names that BM25 nails.",
        footprint="PyTorch · 90 MB download",
        uses=(),
        build=_sbert,
        min_score=SBERT_MIN_SCORE,
    ),
    RetrieverSpec(
        key="hybrid",
        name="Hybrid",
        family="Sparse + dense · rank fusion",
        kind="planned",
        description=(
            "Runs BM25 and Sentence-BERT, then merges their rankings with Reciprocal Rank Fusion. "
            "Articles that both models rank well rise to the top."
        ),
        strength="Exact names from BM25 and meaning from Sentence-BERT in one list.",
        weakness="Inherits BM25's noise: it almost always returns something, even for nonsense.",
        footprint="Same models as its parents",
        uses=("stemmer",),
        build=_hybrid,
        score_label="RRF score",
    ),
    RetrieverSpec(
        key="rerank",
        name="Reranker",
        family="Cross-encoder · second stage",
        kind="live",
        description=(
            "Takes Hybrid's top 20 and lets ms-marco-MiniLM read the question and each chunk together, "
            "then sorts by its relevance judgement."
        ),
        strength="Best recall@5 on the labelled queries; judges the match, not just the topic.",
        weakness="Slowest per search; can only reorder what Hybrid found.",
        footprint="PyTorch · 90 MB download",
        uses=("stemmer",),
        build=_rerank,
        score_label="relevance (0 to 1)",
    ),
]

BY_KEY = {spec.key: spec for spec in RETRIEVERS}
