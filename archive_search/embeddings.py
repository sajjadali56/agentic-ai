"""Neural embeddings: BERT-family models turn text into meaning vectors.

One class, two very different results:

    EmbeddingIndex(chunks, "bert-base-uncased")                       plain BERT
    EmbeddingIndex(chunks, "sentence-transformers/all-MiniLM-L6-v2")  Sentence-BERT

Both are transformer encoders. The code path is *identical*:
    text -> WordPiece tokens -> transformer -> one vector per token
         -> mean pooling (average the token vectors) -> unit-length vector

The difference is training:
* bert-base-uncased learned to fill in masked words. Nobody ever asked it to
  put similar *sentences* close together, so its averaged vectors all point
  in roughly the same direction. Measured on the news archive: two random
  chunks have an average cosine of 0.70 (Sentence-BERT: 0.11), and the
  nonsense query "purple giraffe" scores *higher* (max 0.58) than the real
  query "peace negotiations" (max 0.38).
* all-MiniLM-L6-v2 is a small BERT fine-tuned on ~1 billion sentence pairs
  with a *contrastive* objective: pull matching pairs together, push the
  rest apart. Same architecture, now the geometry means something.

Vectors live in the SQLite store (``store.py``): each chunk is embedded once,
a new article costs only its own chunks, and a search embeds only the query.
"""

import os
from functools import cached_property, lru_cache

import numpy as np

from archive_search.chunking import Chunk
from archive_search.filters import Filters
from archive_search.retriever import Hit, finalise
from archive_search.store import VectorStore


def quiet_hugging_face() -> None:
    """Silence Windows symlink notices, progress bars, and BERT's "unexpected keys"
    report (its pre-training heads aren't needed). Call before loading a model."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    from huggingface_hub.utils import logging as hub_logging
    from transformers.utils import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


@lru_cache(maxsize=4)
def load_model(model_name: str):
    """Download (first time only, into ~/.cache/huggingface) and load a model.

    For a plain transformer checkpoint like bert-base-uncased,
    sentence-transformers automatically adds a mean-pooling layer.
    """
    quiet_hugging_face()
    from sentence_transformers import SentenceTransformer   # heavy import (PyTorch): only when needed

    return SentenceTransformer(model_name, device="cpu")


class EmbeddingIndex:
    """Dense neural retriever. Implements the ``Retriever`` protocol."""

    def __init__(
        self, chunks: list[Chunk], model_name: str, name: str, min_score: float = 0.0, store: VectorStore | None = None
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.name = name
        self.min_score = min_score
        self.model = load_model(model_name)
        self.store = store or VectorStore()
        self.chunking = chunks[0].chunking if chunks else ""
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.last_sync = self.store.sync(model_name, self.chunking, chunks, self._embed_texts)

    # ------------------------------------------------------------ facts

    @cached_property
    def vectors(self) -> np.ndarray:
        """Every stored vector as one matrix. Only the Inspect tab needs it; search asks the store."""
        return self.store.load(self.model_name, self.chunking)[1]

    @property
    def dimensions(self) -> int:
        return int(self.vectors.shape[1])

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length)

    # ------------------------------------------------------------ embedding

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings gives unit length: dot product == cosine
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def embed(self, text: str) -> np.ndarray:
        return self._embed_texts([text])[0]

    def wordpieces(self, text: str) -> list[str]:
        """How the model's own tokenizer splits text, e.g. 'ceasefire' -> ['cease', '##fire']."""
        return self.model.tokenizer.tokenize(text)

    # ------------------------------------------------------------ search

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, min_score: float | None = None,
        where: Filters | None = None,
    ) -> list[Hit]:
        if not query.strip():
            return []
        threshold = self.min_score if min_score is None else min_score
        found = self.store.search(
            self.model_name, self.chunking, self.embed(query),
            limit=top_k * 10,                             # enough candidates even after de-duplication
            where=where, min_score=threshold,
        )
        # Neural vectors have no human-readable axes, so there is no per-word or
        # per-topic breakdown, only the overall cosine. An id we don't know was
        # synced by another process after this index was built: skip it.
        hits = [Hit(self.by_id[chunk_id], score, {}) for chunk_id, score in found if chunk_id in self.by_id]
        return finalise(hits, top_k, one_per_document)
